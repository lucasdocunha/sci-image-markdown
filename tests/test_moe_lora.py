import copy

import torch
import torch.nn as nn

from src.models.moe_lora import MoELoRALinear, add_moe_lora, load_moe_adapter, save_moe_adapter

MOE_CFG = {
    "num_experts": 4,
    "top_k": 2,
    "r": 4,
    "lora_alpha": 8,
    "target_modules": ["q_proj", "v_proj"],
}


class ToyAttention(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.v_proj(x))


def make_layer() -> MoELoRALinear:
    return MoELoRALinear(nn.Linear(16, 8), num_experts=4, top_k=2, r=4, lora_alpha=8)


def test_starts_equal_to_base_layer():
    layer = make_layer()
    x = torch.randn(2, 5, 16)
    assert torch.allclose(layer(x), layer.base(x))


def test_each_token_uses_top_k_experts_with_normalized_gates():
    layer = make_layer()
    gates = layer.route(torch.randn(2, 5, 16))
    assert ((gates > 0).sum(dim=-1) == 2).all()
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 5))


def test_gradients_reach_router_and_experts():
    layer = make_layer()
    nn.init.normal_(layer.lora_B)
    out = layer(torch.randn(2, 5, 16))
    (out.sum() + layer.aux_loss).backward()
    assert torch.isfinite(layer.aux_loss)
    for param in (layer.router.weight, layer.lora_A, layer.lora_B):
        assert param.grad is not None and param.grad.abs().sum() > 0


def test_only_target_modules_are_replaced_and_trainable():
    model = ToyAttention()
    moe_layers = add_moe_lora(model, MOE_CFG)
    assert len(moe_layers) == 2
    assert isinstance(model.q_proj, MoELoRALinear)
    assert isinstance(model.v_proj, MoELoRALinear)
    assert isinstance(model.o_proj, nn.Linear)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert all("router" in name or "lora_" in name for name in trainable)


def test_save_and_load_round_trip(tmp_path):
    trained = ToyAttention()
    fresh = copy.deepcopy(trained)

    add_moe_lora(trained, MOE_CFG)
    for layer in (trained.q_proj, trained.v_proj):
        nn.init.normal_(layer.lora_B)
    save_moe_adapter(trained, str(tmp_path), MOE_CFG)
    load_moe_adapter(fresh, str(tmp_path))

    x = torch.randn(3, 16)
    assert torch.allclose(fresh(x), trained(x))
