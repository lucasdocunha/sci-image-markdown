"""
Mixture-of-Experts LoRA: each target linear layer gets several LoRA experts and a token-level router.
"""

import json
import math
import os
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

ADAPTER_WEIGHTS = "moe_adapter.pt"
ADAPTER_CONFIG = "moe_config.json"


class MoELoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        num_experts: int,
        top_k: int,
        r: int,
        lora_alpha: float,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.base = base
        self.num_experts = num_experts
        self.top_k = top_k
        self.scaling = lora_alpha / r
        self.dropout = nn.Dropout(lora_dropout)

        self.router = nn.Linear(base.in_features, num_experts, bias=False)
        self.lora_A = nn.Parameter(torch.empty(num_experts, r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(num_experts, base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.aux_loss = torch.tensor(0.0)

    def route(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.router(x), dim=-1)
        top_probs, top_idx = probs.topk(self.top_k, dim=-1)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
        gates = torch.zeros_like(probs).scatter(-1, top_idx, top_probs)

        routed_fraction = (gates > 0).float().flatten(0, -2).mean(dim=0)
        mean_prob = probs.flatten(0, -2).mean(dim=0)
        self.aux_loss = self.num_experts * (routed_fraction * mean_prob).sum()
        return gates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x = x.to(self.lora_A.dtype)

        gates = self.route(x)
        hidden = torch.einsum("...i,eri->...er", self.dropout(x), self.lora_A)
        expert_outs = torch.einsum("...er,eor->...eo", hidden, self.lora_B)
        delta = torch.einsum("...e,...eo->...o", gates, expert_outs)

        return base_out + (self.scaling * delta).to(base_out.dtype)


def add_moe_lora(model: nn.Module, moe_cfg: Dict[str, Any]) -> List[MoELoRALinear]:
    for param in model.parameters():
        param.requires_grad = False

    targets = tuple(moe_cfg["target_modules"])
    names = [name for name, _ in model.named_modules() if name.endswith(targets)]

    moe_layers = []
    for name in names:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        base = getattr(parent, child_name)
        layer = MoELoRALinear(
            base,
            num_experts=moe_cfg["num_experts"],
            top_k=moe_cfg["top_k"],
            r=moe_cfg["r"],
            lora_alpha=moe_cfg["lora_alpha"],
            lora_dropout=moe_cfg.get("lora_dropout", 0.0),
        ).to(base.weight.device)
        setattr(parent, child_name, layer)
        moe_layers.append(layer)

    # Tells HF Trainer this quantized model has trainable adapters attached.
    model._hf_peft_config_loaded = True
    return moe_layers


def moe_layers_of(model: nn.Module) -> List[MoELoRALinear]:
    return [m for m in model.modules() if isinstance(m, MoELoRALinear)]


def save_moe_adapter(model: nn.Module, out_dir: str, moe_cfg: Dict[str, Any]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    weights = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    torch.save(weights, os.path.join(out_dir, ADAPTER_WEIGHTS))
    with open(os.path.join(out_dir, ADAPTER_CONFIG), "w", encoding="utf-8") as f:
        json.dump(moe_cfg, f, indent=2)


def load_moe_adapter(model: nn.Module, adapter_dir: str) -> Dict[str, Any]:
    with open(os.path.join(adapter_dir, ADAPTER_CONFIG), encoding="utf-8") as f:
        moe_cfg = json.load(f)
    add_moe_lora(model, moe_cfg)

    weights = torch.load(os.path.join(adapter_dir, ADAPTER_WEIGHTS), map_location="cpu")
    params = dict(model.named_parameters())
    missing = [name for name in weights if name not in params]
    if missing:
        raise KeyError(f"Adapter weights do not match the model: {missing[:3]}")

    with torch.no_grad():
        for name, tensor in weights.items():
            params[name].copy_(tensor)
    return moe_cfg
