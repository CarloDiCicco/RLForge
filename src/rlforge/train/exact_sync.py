"""
train/exact_sync.py
───────────────────
Copy the LoRA-merged weights to vLLM without changing the frozen base weights.

TRL 1.13.0 adds the LoRA into the base weights before every copy to vLLM and
subtracts it again afterwards. The base is bf16, so the subtraction does not give
back the original number, and the error stays and grows with every step (TRL issue
#7423, fixed in TRL by PR #8269, merged 2026-11-24, after our version). MiniCPM runs
1 and 2 ran with this. A checkpoint holds only the LoRA, so tests made from
checkpoints use the clean base.

`use_exact_lora_sync` applies the idea of that PR to the installed version: each
merged weight is a new tensor and the training model is only read. On a clean base
vLLM receives bit for bit what TRL 1.13.0 would send. One process, plain LoRA only.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from peft.tuners.lora import LoraLayer


@torch.no_grad()
def iter_merged_params(model) -> Iterator[tuple[str, torch.Tensor]]:
    """(vLLM name, weight) for every parameter, LoRA added out of place."""
    lora = {f"{name}.base_layer.weight": module for name, module in model.named_modules()
            if isinstance(module, LoraLayer)}
    for name, param in model.named_parameters():
        if model.prefix in name:  # the LoRA matrices themselves
            continue
        weight = param.data
        if name in lora:
            layer = lora[name]
            for adapter in layer.active_adapters:
                weight = weight + layer.get_delta_weight(adapter)
            weight = weight.to(param.dtype)
        yield name.removeprefix("base_model.model.").replace(".base_layer", ""), weight


def use_exact_lora_sync(vllm_generation) -> None:
    """Replace TRL's merge / copy / unmerge on this engine by the read-only version."""
    model = vllm_generation.model
    for config in model.peft_config.values():
        if config.lora_bias or config.use_dora or config.modules_to_save:
            raise ValueError("exact_lora_sync supports plain LoRA only")
    vllm_generation._iter_named_params = lambda: iter_merged_params(model)
