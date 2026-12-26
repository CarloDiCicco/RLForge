"""Start a run from given LoRA weights instead of fresh random ones.

Used to give an ablation exactly the same starting adapter as its baseline
(MiniCPM run 2 starts from MiniCPM run 1's start, recovered bit for bit by
scripts/recover_run_init.py). The values are copied into the existing
parameters, so nothing else about the model or the optimizer changes, and the
copy is checked to be bit-identical to the file.
"""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open


def _lora_params(model) -> dict[str, torch.nn.Parameter]:
    # PEFT names live parameters "...lora_A.default.weight"; a saved adapter
    # file drops the adapter name: "...lora_A.weight".
    return {
        n.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B."): p
        for n, p in model.named_parameters()
        if ".lora_A." in n or ".lora_B." in n
    }


def load_lora_start(model, adapter_dir: str | Path) -> int:
    """Copy every lora_A / lora_B tensor of `adapter_dir` into `model`. Raises unless
    the names, shapes and dtypes match one to one and the result is bit-identical."""
    path = Path(adapter_dir) / "adapter_model.safetensors"
    params = _lora_params(model)
    with safe_open(str(path), "pt") as f:
        keys = list(f.keys())
        if set(keys) != set(params):
            missing, extra = set(params) - set(keys), set(keys) - set(params)
            raise ValueError(f"LoRA start {path}: tensors do not match the model "
                             f"(missing {sorted(missing)[:3]}, extra {sorted(extra)[:3]})")
        with torch.no_grad():
            for k in keys:
                t, p = f.get_tensor(k), params[k]
                if t.shape != p.shape or t.dtype != p.dtype:
                    raise ValueError(f"LoRA start {k}: file {t.dtype} {tuple(t.shape)}, "
                                     f"model {p.dtype} {tuple(p.shape)}")
                p.copy_(t.to(p.device))
        for k in keys:
            if not torch.equal(params[k].detach().cpu(), f.get_tensor(k)):
                raise ValueError(f"LoRA start {k}: not bit-identical after loading")
    return len(keys)
