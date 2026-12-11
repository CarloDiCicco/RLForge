"""LoRA coverage check (train/lora_coverage.py) on a tiny Llama model.

MiniCPM5 is a plain LlamaForCausalLM, so a 2-block random Llama with the same
layer names is enough to check: the run3/MiniCPM pattern wraps all 7 linear
layers of every block, a pattern that misses a layer type is caught, and an
unfrozen embedding is caught.
"""

from __future__ import annotations

import pytest
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from rlforge.train.lora_coverage import check_lora_coverage, lora_coverage

ALL_7 = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def _tiny_llama():
    # Same shape family as MiniCPM5-2B (grouped KV heads, untied lm_head), tiny sizes.
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, tie_word_embeddings=False)
    return LlamaForCausalLM(cfg)


def _peft(target_modules):
    return get_peft_model(_tiny_llama(), LoraConfig(r=4, lora_alpha=8,
                                                    target_modules=target_modules,
                                                    task_type="CAUSAL_LM"))


def test_all_seven_types_in_every_block():
    rep = lora_coverage(_peft(ALL_7))
    assert rep["lora_layers"] == 2 * 7
    assert rep["decoder_blocks_with_lora"] == 2
    assert set(rep["lora_layers_per_type"]) == {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
    # Only lm_head stays a plain linear layer (outside the blocks, frozen on purpose).
    assert [n.split(".")[-1] for n in rep["plain_linear_layers"]] == ["lm_head"]
    # r * (in + out) per wrapped layer: q,o 32->32; k,v 32->16; gate,up 32->64; down 64->32.
    per_block = 4 * ((32 + 32) * 2 + (32 + 16) * 2 + (32 + 64) * 3)
    assert rep["trainable_lora_params"] == 2 * per_block
    check_lora_coverage(rep)  # passes


def test_missing_mlp_is_caught():
    attn_only = r"model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj"
    rep = lora_coverage(_peft(attn_only))
    assert len(rep["plain_linear_in_text_blocks"]) == 2 * 3
    with pytest.raises(ValueError, match="have no LoRA"):
        check_lora_coverage(rep)


def test_unfrozen_embedding_is_caught():
    model = _peft(ALL_7)
    for name, p in model.named_parameters():
        if "embed_tokens" in name:
            p.requires_grad_(True)
    with pytest.raises(ValueError, match="non-LoRA parameters are trainable"):
        check_lora_coverage(lora_coverage(model))
