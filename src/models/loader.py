"""
Model loader and PEFT / Quantization configuration.
Supports Qwen2.5-VL and Qwen2-VL vision-language architectures with 4-bit QLoRA.
"""

from typing import Any, Dict, Optional, Tuple
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLCausalLMOutputWithPast
try:
    from transformers import Qwen3VLForConditionalGeneration, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5CausalLMOutputWithPast
    SUPPORTED_QWEN_CLASSES = (
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
        Qwen3_5ForConditionalGeneration,
    )
except ImportError:
    Qwen3VLForConditionalGeneration = None
    Qwen3_5ForConditionalGeneration = None
    Qwen3VLCausalLMOutputWithPast = None
    Qwen3_5CausalLMOutputWithPast = None
    SUPPORTED_QWEN_CLASSES = (
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
    )
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

from ..utils.logging import setup_logger

logger = setup_logger(__name__)

# --- Compatibility Patches for Transformers v5 & Remote Code Architectures (e.g. TeleOCR) ---
try:
    from transformers.conversion_mapping import USER_REGISTERED_MAPPINGS
    USER_REGISTERED_MAPPINGS.add("Qwen2_5_VLForConditionalGeneration")
    USER_REGISTERED_MAPPINGS.add("qwen2_5_vl")
except Exception:
    pass


def _apply_teleocr_compatibility_patches():
    """Apply monkey-patches strictly needed for TeleOCR remote code on Transformers v5."""
    try:
        import transformers.modeling_rope_utils as _mru
        if "default" not in _mru.ROPE_INIT_FUNCTIONS:
            def _compute_default_rope_parameters(config, device=None, **kwargs):
                rope_theta = getattr(config, "rope_theta", None)
                if rope_theta is None and hasattr(config, "rope_parameters") and config.rope_parameters:
                    rope_theta = config.rope_parameters.get("rope_theta")
                if rope_theta is None:
                    rope_theta = 10000.0
                head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
                partial_rotary_factor = 1.0
                if hasattr(config, "rope_parameters") and config.rope_parameters:
                    partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
                elif hasattr(config, "partial_rotary_factor"):
                    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
                dim = int(head_dim * partial_rotary_factor)
                inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
                if device is not None:
                    inv_freq = inv_freq.to(device)
                return inv_freq, 1.0

            _mru.ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters
    except Exception:
        pass

    try:
        from transformers.modeling_utils import PreTrainedModel
        if not getattr(PreTrainedModel, "_teleocr_tied_patched", False):
            _orig_get_expanded_tied_weights_keys = PreTrainedModel.get_expanded_tied_weights_keys

            def _patched_get_expanded_tied_weights_keys(self, all_submodels: bool = False) -> dict:
                # Strictly isolate this patch to TeleOCR
                if "teleocr" in self.__class__.__name__.lower():
                    tied_keys = getattr(self, "_tied_weights_keys", None)
                    if isinstance(tied_keys, (list, tuple, set)):
                        emb_name = "model.language_model.embed_tokens.weight"
                        try:
                            input_emb = self.get_input_embeddings()
                            for name, param in self.named_parameters():
                                if param is input_emb.weight:
                                    emb_name = name
                                    break
                        except Exception:
                            pass
                        return {k: emb_name for k in tied_keys}
                return _orig_get_expanded_tied_weights_keys(self, all_submodels=all_submodels)

            PreTrainedModel.get_expanded_tied_weights_keys = _patched_get_expanded_tied_weights_keys
            PreTrainedModel._teleocr_tied_patched = True
    except Exception:
        pass

    try:
        import transformers.masking_utils as _tmu
        if not getattr(_tmu, "_teleocr_mask_patched", False):
            _orig_create_causal_mask = _tmu.create_causal_mask

            def _patched_create_causal_mask(*args, **kwargs):
                if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
                    kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                kwargs.pop("cache_position", None)
                return _orig_create_causal_mask(*args, **kwargs)

            _tmu.create_causal_mask = _patched_create_causal_mask

            if hasattr(_tmu, "create_sliding_window_causal_mask"):
                _orig_sw = _tmu.create_sliding_window_causal_mask

                def _patched_sw(*args, **kwargs):
                    if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
                        kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                    kwargs.pop("cache_position", None)
                    return _orig_sw(*args, **kwargs)

                _tmu.create_sliding_window_causal_mask = _patched_sw
            _tmu._teleocr_mask_patched = True
    except Exception:
        pass


def _patch_teleocr_generation(model: Any) -> None:
    """Patches prepare_inputs_for_generation for TeleOCR remote code on Transformers v5."""
    model_cls = type(model)
    if getattr(model_cls, "_teleocr_patched", False):
        return

    def teleocr_prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        model_inputs = super(model_cls, self).prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            use_cache=use_cache,
            **kwargs,
        )
        if cache_position is None:
            cache_position = model_inputs.get("cache_position")
        if cache_position is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            seq_len = input_ids.shape[1] if input_ids is not None else 1
            dev = input_ids.device if input_ids is not None else "cpu"
            cache_position = torch.arange(past_seen, past_seen + seq_len, device=dev)

        if position_ids is None:
            in_ids = model_inputs.get("input_ids", input_ids)
            bs, slen = in_ids.shape[:2]
            dev = in_ids.device
            if cache_position[0] == 0 or getattr(self.model, "rope_deltas", None) is None:
                vision_positions, rope_deltas = self.model.get_rope_index(
                    in_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                    attention_mask=attention_mask,
                )
                self.model.rope_deltas = rope_deltas
                if attention_mask is not None:
                    text_pos = attention_mask.long().cumsum(-1) - 1
                    text_pos.masked_fill_(attention_mask == 0, 1)
                else:
                    text_pos = torch.arange(slen, device=dev).unsqueeze(0).expand(bs, -1)
            else:
                pos = torch.arange(slen, device=dev).view(1, 1, -1).expand(3, bs, -1)
                delta = (cache_position[0] + self.model.rope_deltas).repeat_interleave(
                    bs // self.model.rope_deltas.shape[0], dim=0
                )
                vision_positions = pos + delta.expand_as(pos)
                text_pos = (torch.arange(slen, device=dev) + cache_position[0]).unsqueeze(0).expand(bs, -1)

            text_positions = text_pos[None, ...]
            model_inputs["position_ids"] = torch.cat([text_positions, vision_positions], dim=0)

        if cache_position[0] != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        return model_inputs

    model_cls.prepare_inputs_for_generation = teleocr_prepare_inputs_for_generation
    model_cls._teleocr_patched = True


def build_quantization_config(cfg: Dict[str, Any]) -> Optional[BitsAndBytesConfig]:
    """Constructs BitsAndBytesConfig for 4-bit / 8-bit QLoRA."""
    q_cfg = cfg.get("quantization", {})
    if not q_cfg.get("load_in_4bit", False):
        return None

    compute_dtype = torch.bfloat16 if q_cfg.get("bnb_4bit_compute_dtype") == "bfloat16" else torch.float16

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=q_cfg.get("bnb_4bit_use_double_quant", True),
    )


def build_peft_config(cfg: Dict[str, Any]) -> LoraConfig:
    """Constructs LoRA configuration."""
    p_cfg = cfg.get("peft", {})
    return LoraConfig(
        r=p_cfg.get("r", 16),
        lora_alpha=p_cfg.get("lora_alpha", 32),
        lora_dropout=p_cfg.get("lora_dropout", 0.05),
        bias=p_cfg.get("bias", "none"),
        task_type=p_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=p_cfg.get("target_modules", ["q_proj", "v_proj"]),
    )


def load_model_and_processor(
    cfg: Dict[str, Any],
    is_training: bool = True,
    adapter_path: Optional[str] = None
) -> Tuple[Any, Any]:
    """Loads model and processor with optional LoRA / QLoRA wrapping."""
    model_cfg = cfg.get("model", {})
    model_name = model_cfg.get("name_or_path", "Qwen/Qwen2.5-VL-3B-Instruct")
    model_type = model_cfg.get("model_type", "qwen2_5_vl")
    trust_remote_code = model_cfg.get("trust_remote_code", True)

    logger.info(f"Loading processor for: {model_name}")
    processor_kwargs = {"trust_remote_code": trust_remote_code}
    data_cfg = cfg.get("data", {})
    min_pixels = data_cfg.get("min_pixels")
    max_pixels = data_cfg.get("max_pixels")
    try:
        p_kwargs = dict(processor_kwargs)
        if min_pixels is not None:
            p_kwargs["min_pixels"] = min_pixels
        if max_pixels is not None:
            p_kwargs["max_pixels"] = max_pixels
        processor = AutoProcessor.from_pretrained(model_name, **p_kwargs)
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_name, **processor_kwargs)

    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        if min_pixels is not None and hasattr(processor.image_processor.size, "__setitem__"):
            processor.image_processor.size["shortest_edge"] = min_pixels
        if max_pixels is not None and hasattr(processor.image_processor.size, "__setitem__"):
            processor.image_processor.size["longest_edge"] = max_pixels

    load_4bit = cfg.get("quantization", {}).get("load_in_4bit", False) or (is_training and cfg.get("training", {}).get("method") == "qlora")
    bnb_config = build_quantization_config(cfg) if load_4bit else None
    torch_dtype = torch.bfloat16 if model_cfg.get("torch_dtype") == "bfloat16" else torch.float16

    attn_impl = model_cfg.get("attn_implementation")
    if attn_impl == "flash_attention_2" and not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8):
        logger.info("FlashAttention-2 requires compute capability >= 8.0. Falling back to 'sdpa'.")
        attn_impl = "sdpa"

    logger.info(f"Loading base model: {model_name} (dtype={torch_dtype}, 4bit={bnb_config is not None}, attn={attn_impl})")

    kwargs = {
        "quantization_config": bnb_config,
        "torch_dtype": torch_dtype,
        "device_map": "auto",
        "trust_remote_code": trust_remote_code,
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    if "teleocr" in model_name.lower() or "teleocr" in model_type.lower():
        _apply_teleocr_compatibility_patches()
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
        _patch_teleocr_generation(model)
    elif "qwen3_5" in model_type or "LightOnOCR" in model_name or "lighton" in model_name.lower():
        if Qwen3_5ForConditionalGeneration is not None:
            model = Qwen3_5ForConditionalGeneration.from_pretrained(model_name, **kwargs)
        else:
            model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
    elif "qwen3" in model_type or "qwen3_vl" in model_type or "Qwen3" in model_name:
        if Qwen3VLForConditionalGeneration is not None:
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
        else:
            model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
    elif "qwen2_5" in model_type or "qwen2.5" in model_type or "Qwen2.5" in model_name:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    elif "qwen2" in model_type or "qwen" in model_type or "Qwen2" in model_name:
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    else:
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)

    if adapter_path:
        if is_training and bnb_config is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=cfg.get("training", {}).get("gradient_checkpointing", True),
            )
        logger.info(f"Loading trained LoRA adapter from: {adapter_path} (is_trainable={is_training})")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=is_training)
        if is_training:
            model.print_trainable_parameters()
    elif is_training and cfg.get("training", {}).get("method") in ["qlora", "lora"]:
        if bnb_config is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=cfg.get("training", {}).get("gradient_checkpointing", True)
            )
        peft_config = build_peft_config(cfg)
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # Ensure lm_head matches torch_dtype (float16/bfloat16) to avoid 1.16GB float32 weights
    # and prevent PyTorch autocast from creating dynamic 594MB temporary copies during forward chunks
    if hasattr(model, "lm_head"):
        model.lm_head = model.lm_head.to(torch_dtype)
    base_m = getattr(model, "base_model", None)
    if base_m is not None and hasattr(base_m, "model") and hasattr(base_m.model, "lm_head"):
        base_m.model.lm_head = base_m.model.lm_head.to(torch_dtype)

    # Apply selective memory-efficient forward pass to prevent OOM on large vocabulary logits
    if is_training:
        target_base = getattr(model, "base_model", None)
        if target_base is not None and hasattr(target_base, "model"):
            base_inner = target_base.model
            if isinstance(base_inner, SUPPORTED_QWEN_CLASSES):
                base_inner.forward = _memory_efficient_qwen2_vl_forward.__get__(base_inner, type(base_inner))
                logger.info("Applied selective memory-efficient forward pass to base model.")
        elif isinstance(model, SUPPORTED_QWEN_CLASSES):
            model.forward = _memory_efficient_qwen2_vl_forward.__get__(model, type(model))
            logger.info("Applied selective memory-efficient forward pass to model.")

        if cfg.get("training", {}).get("gradient_checkpointing", True) and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    return model, processor


def _memory_efficient_qwen2_vl_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    mm_token_type_ids=None,
    logits_to_keep=0,
    **kwargs,
):
    """Memory-efficient forward pass that only computes lm_head and cross-entropy on non-masked tokens."""
    import torch.nn as nn

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state

    loss = None
    logits = None

    if labels is not None:
        shift_labels = nn.functional.pad(labels, (0, 1), value=-100)
        shift_labels = shift_labels[..., 1:].contiguous()

        shift_labels_flat = shift_labels.view(-1)
        valid_mask = shift_labels_flat != -100

        if valid_mask.any():
            shift_hidden = hidden_states.view(-1, hidden_states.shape[-1])
            valid_hidden = shift_hidden[valid_mask]
            valid_labels = shift_labels_flat[valid_mask].to(valid_hidden.device)

            token_weights = kwargs.get("token_weights", getattr(self, "token_weights", None))
            if token_weights is not None:
                token_weights = token_weights.to(valid_hidden.device)
                cfg_obj = getattr(self, "config", None)
                vocab_size = getattr(cfg_obj, "vocab_size", None) or getattr(getattr(cfg_obj, "text_config", None), "vocab_size", None) or 152064
                if token_weights.shape[0] < vocab_size:
                    token_weights = nn.functional.pad(
                        token_weights,
                        (0, vocab_size - token_weights.shape[0]),
                        value=1.0,
                    )
                elif token_weights.shape[0] > vocab_size:
                    token_weights = token_weights[:vocab_size]

            sample_weights = token_weights[valid_labels] if token_weights is not None else torch.ones_like(valid_labels, dtype=torch.float32)

            focal_gamma = kwargs.get("focal_gamma", getattr(self, "focal_gamma", 0.0))
            weighted_loss_module = kwargs.get("weighted_loss_module", getattr(self, "weighted_loss_module", None))
            num_items_in_batch = kwargs.get("num_items_in_batch", None)
            reduction = "sum" if num_items_in_batch is not None else "mean"

            chunk_size = 8
            ce_chunks = []
            pred_id_chunks = []
            digit_logit_chunks = []
            digit_ids = getattr(weighted_loss_module, "digit_ids", None) if weighted_loss_module is not None else None
            lm_dtype = next(self.lm_head.parameters()).dtype if hasattr(self.lm_head, "parameters") else hidden_states.dtype

            for chunk_h, chunk_y in zip(valid_hidden.split(chunk_size), valid_labels.split(chunk_size)):
                chunk_logits = self.lm_head(chunk_h.to(lm_dtype)).float()
                with torch.no_grad():
                    pred_id_chunks.append(chunk_logits.argmax(dim=-1))
                ce_chunk = nn.functional.cross_entropy(chunk_logits, chunk_y, reduction="none")
                if focal_gamma > 0.0:
                    pt = torch.exp(-ce_chunk.detach())
                    ce_chunk = ((1.0 - pt) ** focal_gamma) * ce_chunk
                ce_chunks.append(ce_chunk)
                if digit_ids is not None and digit_ids.max().item() < chunk_logits.shape[-1]:
                    digit_logit_chunks.append(chunk_logits[:, digit_ids.to(chunk_logits.device)])
                del chunk_logits

            all_ce = torch.cat(ce_chunks, dim=0)
            all_pred_ids = torch.cat(pred_id_chunks, dim=0)

            card_mult = 1.0
            if weighted_loss_module is not None:
                with torch.no_grad():
                    dynamic_weights, card_mult, _ = weighted_loss_module.compute_dynamic_float_and_cardinality_weights(
                        pred_token_ids=all_pred_ids,
                        valid_labels=valid_labels,
                        base_weights=sample_weights.float(),
                    )
                dynamic_weights = dynamic_weights.to(all_ce.device)
            else:
                dynamic_weights = sample_weights.to(all_ce.device).float()

            weighted_ce = all_ce * dynamic_weights

            # Optional differentiable soft-digit expected value term on compact 10-column digit logits
            soft_digit_term = torch.tensor(0.0, device=all_ce.device)
            if (
                weighted_loss_module is not None
                and digit_logit_chunks
                and getattr(weighted_loss_module, "soft_digit_weight", 0.0) > 0.0
            ):
                all_digit_logits = torch.cat(digit_logit_chunks, dim=0)
                lbl_clamped = valid_labels.clamp(0, weighted_loss_module.vocab_size - 1)
                target_digit_vals = weighted_loss_module.digit_value_map.to(valid_labels.device)[lbl_clamped]
                is_digit_pos = target_digit_vals >= 0.0
                if is_digit_pos.any():
                    d_probs = nn.functional.softmax(all_digit_logits[is_digit_pos], dim=-1)
                    d_vals = weighted_loss_module.digit_vals.to(d_probs.device).unsqueeze(0)
                    expected_d = torch.sum(d_probs * d_vals, dim=-1)
                    d_diff = torch.abs(expected_d - target_digit_vals[is_digit_pos]) / 9.0
                    soft_digit_term = (
                        weighted_loss_module.soft_digit_weight
                        * (d_diff * dynamic_weights[is_digit_pos]).mean()
                    )

            total_loss = weighted_ce.sum()
            if reduction == "mean":
                loss = (total_loss / valid_hidden.shape[0] + soft_digit_term) * card_mult
            else:
                if torch.is_tensor(num_items_in_batch):
                    num_items_in_batch = num_items_in_batch.to(total_loss.device)
                denom = num_items_in_batch if num_items_in_batch is not None else valid_hidden.shape[0]
                loss = (total_loss / denom + soft_digit_term) * card_mult
        else:
            loss = torch.tensor(0.0, device=hidden_states.device, requires_grad=True)
    else:
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

    cls_name = type(self).__name__
    if "Qwen3VL" in cls_name and Qwen3VLCausalLMOutputWithPast is not None:
        out_cls = Qwen3VLCausalLMOutputWithPast
    elif "Qwen3_5" in cls_name and Qwen3_5CausalLMOutputWithPast is not None:
        out_cls = Qwen3_5CausalLMOutputWithPast
    else:
        out_cls = Qwen2VLCausalLMOutputWithPast

    return out_cls(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=getattr(outputs, "rope_deltas", None),
    )

