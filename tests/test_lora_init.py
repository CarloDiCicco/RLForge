"""load_lora_start: a run can start from saved LoRA weights, bit for bit."""
import pytest
import torch
from peft import LoraConfig, get_peft_model

from rlforge.train.lora_init import load_lora_start


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(16, 16, bias=False)
        self.down_proj = torch.nn.Linear(16, 8, bias=False)

    def forward(self, x):
        return self.down_proj(self.q_proj(x))


def _peft(seed, r=4):
    torch.manual_seed(123)  # same base weights
    base = _Tiny()
    torch.manual_seed(seed)  # LoRA draws
    return get_peft_model(base, LoraConfig(r=r, lora_alpha=8, target_modules=["q_proj", "down_proj"]))


def _lora(m):
    return {n: p.detach().clone() for n, p in m.named_parameters() if "lora_" in n}


def test_loads_bit_identical(tmp_path):
    src = _peft(seed=1)
    src.save_pretrained(tmp_path)
    dst = _peft(seed=2)
    assert not all(torch.equal(a, b) for a, b in zip(_lora(src).values(), _lora(dst).values()))
    n = load_lora_start(dst, tmp_path)
    assert n == 4  # 2 modules x (A, B)
    for (na, a), (nb, b) in zip(_lora(src).items(), _lora(dst).items()):
        assert na == nb and torch.equal(a, b)
    assert all(torch.count_nonzero(b) == 0 for n, b in _lora(dst).items() if "lora_B" in n)


def test_rejects_other_shapes(tmp_path):
    _peft(seed=1, r=4).save_pretrained(tmp_path)
    with pytest.raises(ValueError):
        load_lora_start(_peft(seed=2, r=8), tmp_path)
