"""
Inference and Generation wrapper for Qwen2.5-VL models.
"""

from typing import Any, Dict, List, Optional
from PIL import Image
import torch
from qwen_vl_utils import process_vision_info

from ..data.preprocessor import format_qwen_vl_conversation, DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT


class QwenVLTableExtractor:
    """Wrapper for running inference on scientific figures with Qwen2.5-VL."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,

        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
    ):
        self.model = model
        self.processor = processor
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        caption: Optional[str] = None,
        context: Optional[str] = None,
        user_prompt: Optional[str] = None,
    ) -> str:
        """Extracts markdown table from a single PIL image."""
        messages = format_qwen_vl_conversation(
            image=image,
            target_table=None,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt or DEFAULT_USER_PROMPT,
            caption=caption,
            context=context,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        # TeleOCR does not accept mm_token_type_ids in forward/generate, while Qwen3/3.5 requires it
        is_teleocr = "teleocr" in type(self.model).__name__.lower()
        if is_teleocr:
            inputs.pop("mm_token_type_ids", None)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        generated_ids = self.model.generate(**inputs, **gen_kwargs)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return output_text.strip()


# Generic alias for multi-VLM architectures
VLMTableExtractor = QwenVLTableExtractor

