"""The fixed-denominator ablation (loss_type dr_grpo) through our real training loss.

run 1 (grpo) divides each answer's summed token loss by that answer's own length;
the ablation divides by one constant C = max_completion_length. So for a single
answer of length L, loss and gradient must be exactly L / C times those of grpo:
same direction, only the weight per token differs. Checked on CPU with a tiny
model, TRL's _compute_loss and our sliced, padding-trimmed log-probs.
"""

from __future__ import annotations

import collections

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402
from trl import GRPOTrainer  # noqa: E402

from rlforge.train.chunked_logps import ChunkedLogpsGRPOTrainer  # noqa: E402

_P, _C = 6, 24  # prompt width, max_completion_length


class _Acc:  # single-process stand-in for accelerate
    is_main_process = True
    unwrap_model = staticmethod(lambda m: m)
    gather = staticmethod(lambda x: x)
    reduce = staticmethod(lambda x, reduction="sum": x)


def _grads(model, loss_type: str, lengths: list[int], advantages: list[float]):
    t = object.__new__(ChunkedLogpsGRPOTrainer)  # skip __init__ (needs data, rewards)
    t.logits_chunk_size, t.trim_trailing_padding, t.temperature = 7, True, 1.0
    t.accelerator, t.model_kwarg_keys, t._is_vlm = _Acc(), set(), False
    t._entropy_bonus_enabled = t.aux_loss_enabled = False
    t.top_entropy_quantile, t.off_policy_mask_threshold = 1.0, None
    t.importance_sampling_level, t.beta = "token", 0.0
    t.epsilon_low = t.epsilon_high = 0.2
    t.use_vllm = t.vllm_importance_sampling_correction = True  # as in the run
    t.args = type("A", (), {"delta": None})()
    t.model, t.loss_type, t.max_completion_length = model, loss_type, _C
    t.current_gradient_accumulation_steps = 1
    t._metrics = {"train": collections.defaultdict(list)}

    g = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 97, (3, _P + _C), generator=g)[: len(lengths)]
    mask = torch.zeros(len(lengths), _C, dtype=torch.long)
    for i, n in enumerate(lengths):
        mask[i, :n] = 1
    inputs = {"prompt_ids": ids[:, :_P], "prompt_mask": torch.ones_like(ids[:, :_P]),
              "completion_ids": ids[:, _P:], "completion_mask": mask,
              "advantages": torch.tensor(advantages, dtype=torch.float64),
              "importance_sampling_ratio": torch.ones(len(lengths), _C, dtype=torch.float64)}
    model.zero_grad()
    loss = GRPOTrainer._compute_loss(t, model, inputs)
    loss.backward()
    return loss.item(), torch.cat([p.grad.flatten().clone() for p in model.parameters()])


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2)).double().train()


@pytest.mark.parametrize("length", [3, 11, _C])
def test_one_answer_is_grpo_times_length_over_constant(model, length):
    l_g, g_g = _grads(model, "grpo", [length], [-0.7])
    l_d, g_d = _grads(model, "dr_grpo", [length], [-0.7])
    assert g_g.abs().max() > 0
    assert l_d == pytest.approx(l_g * length / _C, rel=1e-9)
    # relative to the whole gradient: part of the log-prob path runs in float32
    assert (g_d - g_g * length / _C).norm() < 1e-6 * g_d.norm()


def test_padding_does_not_change_the_weight(model):
    # micro-batches are one answer each; the constant is C, not the padded width
    whole = _grads(model, "dr_grpo", [3, 11], [0.5, -0.5])[1]
    parts = [_grads(model, "dr_grpo", [3, 11], a)[1] for a in ([0.5, 0.0], [0.0, -0.5])]
    assert (whole - sum(parts)).norm() < 1e-6 * whole.norm()
