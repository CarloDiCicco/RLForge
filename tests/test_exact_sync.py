"""exact_lora_sync (train/exact_sync.py): same weights to vLLM, base never changed."""

from __future__ import annotations

import contextlib
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402
from trl.generation.vllm_generation import VLLMGeneration  # noqa: E402

from rlforge.train.exact_sync import use_exact_lora_sync  # noqa: E402
from rlforge.train.grpo_config import load_grpo_config  # noqa: E402

_CFG = Path(__file__).resolve().parents[1] / "configs"


def _engine():
    torch.manual_seed(0)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2)).to(torch.bfloat16)
    model = get_peft_model(base, LoraConfig(
        r=4, lora_alpha=8, target_modules=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"))
    vg = object.__new__(VLLMGeneration)  # skip __init__ (it would start vLLM)
    vg.model = model
    vg._dist = types.SimpleNamespace(is_fsdp=False, gather_params=lambda p: contextlib.nullcontext())
    return vg


def _set_lora(vg, seed):
    g = torch.Generator().manual_seed(seed)
    for n, p in vg.model.named_parameters():
        if "lora_" in n:
            p.data = (0.01 * torch.randn(p.shape, generator=g)).to(p.dtype)


def _base(vg):
    return {n: p.data.clone() for n, p in vg.model.named_parameters() if "lora_" not in n}


def test_vllm_receives_the_same_weights_as_from_trl():
    old, new = _engine(), _engine()
    use_exact_lora_sync(new)
    for vg in (old, new):
        _set_lora(vg, 1)
    a = [(n, w.clone()) for n, w in old._iter_named_params()]
    b = [(n, w.clone()) for n, w in new._iter_named_params()]
    assert [n for n, _ in a] == [n for n, _ in b]
    clean = _base(new)
    assert any(not torch.equal(w, clean["base_model.model." + n.replace("_proj.", "_proj.base_layer.")])
               for n, w in b if "_proj." in n)  # the LoRA really is in there
    for (n, x), (_, y) in zip(a, b, strict=True):
        assert x.dtype == y.dtype and torch.equal(x, y), n


def test_base_stays_bit_identical_only_with_the_fix():
    changed = []
    for fixed in (False, True):
        vg = _engine()
        if fixed:
            use_exact_lora_sync(vg)
        before = _base(vg)
        for step in range(5):
            _set_lora(vg, step)
            for _ in vg._iter_named_params():
                pass
        after = _base(vg)
        changed.append(sum((before[n] != after[n]).sum().item() for n in before))
    assert changed[0] > 0 and changed[1] == 0


@pytest.mark.parametrize("old,new", [
    ("grpo-fixed-denominator-minicpm5", "grpo-fixed-denominator-minicpm5-cleansync"),
    ("grpo-fixed-denominator-topp-fix-minicpm5", "grpo-fixed-denominator-topp-fix-minicpm5-cleansync"),
])
def test_cleansync_configs_differ_in_one_setting(old, new):
    a, b = (load_grpo_config(str(_CFG / f"{x}.yaml")).model_dump() for x in (old, new))
    assert (a.pop("experiment_id"), b.pop("experiment_id")) == (old, new)
    assert (a["grpo"].pop("exact_lora_sync"), b["grpo"].pop("exact_lora_sync")) == (False, True)
    assert a == b
