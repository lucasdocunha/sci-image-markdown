"""
Hugging Face Trainer for MoE-LoRA: adds the router load-balancing loss and saves only the adapter.
"""

from typing import Any, Dict, Optional

import torch
from transformers import Trainer

from ..models.moe_lora import moe_layers_of, save_moe_adapter


class MoETrainer(Trainer):
    def __init__(self, *args, moe_cfg: Dict[str, Any], **kwargs):
        super().__init__(*args, **kwargs)
        self.moe_cfg = moe_cfg
        self.moe_layers = moe_layers_of(self.model)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )

        if model.training:
            aux_loss = torch.stack([m.aux_loss.to(loss.device) for m in self.moe_layers]).mean()
            loss = loss + self.moe_cfg["aux_loss_weight"] * aux_loss
            if self.state.global_step % self.args.logging_steps == 0:
                self.log({"aux_loss": aux_loss.item()})

        return (loss, outputs) if return_outputs else loss

    def _save(self, output_dir: Optional[str] = None, state_dict=None) -> None:
        save_moe_adapter(self.model, output_dir or self.args.output_dir, self.moe_cfg)
