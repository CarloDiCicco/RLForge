"""Check which layers LoRA actually wraps, before any training step.

Why this exists: `target_modules` is a name pattern. If a model names its layers
differently from what the pattern expects (Gemma's "model.language_model.layers",
Qwen's linear-attention blocks, MiniCPM5's plain Llama names), PEFT does not fail:
it simply wraps fewer layers. The run would then train a part of the network
while we believe it trains all of it, and the total trainable count alone does
not show which part is missing.

So after the trainer has built the LoRA model, `lora_coverage` lists every
linear layer, splits them into "has LoRA" and "plain", and `check_lora_coverage`
stops the run if:
  - any linear layer inside a text decoder block is left without LoRA, or
  - any parameter other than the LoRA matrices is trainable (e.g. embeddings
    unfrozen by mistake), or
  - a LoRA matrix is frozen.
The report (counts per layer type, the plain layers, trainable counts) is saved
in the run folder as lora_coverage.json.
"""

from __future__ import annotations

import re
from collections import Counter

import torch.nn as nn

# A text decoder block: "...layers.<i>." (Llama/MiniCPM5/Qwen: model.layers.<i>,
# Gemma 4: model.language_model.layers.<i>). The vision and audio towers of a
# multimodal checkpoint also have "layers.<i>" and stay frozen on purpose.
_DECODER_BLOCK = re.compile(r"(^|\.)layers\.\d+\.")
_NOT_TEXT = ("vision", "audio", "visual")


def _is_lora_layer(module: nn.Module) -> bool:
    # PEFT's LoRA wrapper keeps the frozen original as `base_layer` and the
    # adapter matrices in `lora_A` / `lora_B` (ModuleDicts keyed by adapter name).
    return hasattr(module, "lora_A") and hasattr(module, "base_layer")


def lora_coverage(model: nn.Module) -> dict:
    """Which linear layers have LoRA, which do not, and what is trainable."""
    wrapped, plain = [], []
    for name, module in model.named_modules():
        if _is_lora_layer(module):
            wrapped.append(name)
        elif isinstance(module, nn.Linear):
            # Skip the pieces inside a LoRA wrapper: its frozen original
            # (".base_layer") and the adapter matrices themselves.
            if name.endswith(".base_layer") or ".lora_A." in name or ".lora_B." in name:
                continue
            plain.append(name)

    def kind(name: str) -> str:
        # Layer type with the block number removed, e.g. "self_attn.q_proj".
        m = _DECODER_BLOCK.search(name)
        return name[m.end():] if m else name

    in_text_block = [n for n in plain
                     if _DECODER_BLOCK.search(n) and not any(t in n for t in _NOT_TEXT)]
    trainable_lora, trainable_other, frozen_lora = 0, [], []
    for name, p in model.named_parameters():
        is_lora = ".lora_A." in name or ".lora_B." in name
        if p.requires_grad and is_lora:
            trainable_lora += p.numel()
        elif p.requires_grad:
            trainable_other.append(name)
        elif is_lora:
            frozen_lora.append(name)
    blocks = {m.group(0) for n in wrapped if (m := _DECODER_BLOCK.search(n))}
    return {
        "lora_layers": len(wrapped),
        "lora_layers_per_type": dict(sorted(Counter(kind(n) for n in wrapped).items())),
        "decoder_blocks_with_lora": len(blocks),
        "plain_linear_layers": plain,
        "plain_linear_in_text_blocks": in_text_block,
        "trainable_lora_params": trainable_lora,
        "trainable_non_lora_params": trainable_other,
        "frozen_lora_params": frozen_lora,
    }


def check_lora_coverage(report: dict) -> None:
    """Stop the run if LoRA misses a text-block linear layer or trains anything else."""
    problems = []
    if report["lora_layers"] == 0:
        problems.append("no layer has LoRA: target_modules matched nothing")
    if report["plain_linear_in_text_blocks"]:
        problems.append(f"{len(report['plain_linear_in_text_blocks'])} linear layer(s) inside "
                        f"decoder blocks have no LoRA, e.g. "
                        f"{report['plain_linear_in_text_blocks'][:5]}")
    if report["trainable_non_lora_params"]:
        problems.append(f"non-LoRA parameters are trainable, e.g. "
                        f"{report['trainable_non_lora_params'][:5]}")
    if report["frozen_lora_params"]:
        problems.append(f"LoRA matrices are frozen, e.g. {report['frozen_lora_params'][:5]}")
    if problems:
        raise ValueError("LoRA coverage check failed: " + "; ".join(problems))
