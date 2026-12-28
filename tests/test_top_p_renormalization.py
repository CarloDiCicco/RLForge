"""Top-p renormalization (train/chunked_logps.py, `renormalize_top_p`): MiniCPM run 3.

The update must use the distribution vLLM samples from: the smallest set of most
likely tokens holding top_p of the probability, rescaled to sum to 1. Checked on CPU
against a token-by-token reference, vLLM's own function, and the property that makes
the fix work (the average push of a constant reward is zero).
"""

from __future__ import annotations

import collections
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from rlforge.train.chunked_logps import ChunkedLogpsGRPOTrainer, top_p_support  # noqa: E402
from rlforge.train.grpo_config import load_grpo_config  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_RUN2 = _ROOT / "configs/grpo-fixed-denominator-minicpm5.yaml"
_RUN3 = _ROOT / "configs/grpo-fixed-denominator-topp-fix-minicpm5.yaml"


class _Acc:
    is_main_process = True
    unwrap_model = staticmethod(lambda m: m)


def _trainer(top_p, chunk=7):
    t = object.__new__(ChunkedLogpsGRPOTrainer)  # skip __init__ (needs data, rewards)
    t.logits_chunk_size, t.trim_trailing_padding, t.temperature = chunk, True, 1.0
    t.accelerator, t.model_kwarg_keys, t._is_vlm = _Acc(), set(), False
    t._entropy_bonus_enabled, t.renormalize_top_p = False, top_p
    t._metrics = {"train": collections.defaultdict(list)}
    return t


def _reference_set(row, y, p):
    """The rule written out one token at a time."""
    probs, kept, mass = row.double().softmax(-1), set(), 0.0
    for i in sorted(range(len(row)), key=lambda i: (-row[i].item(), i != y)):
        if mass >= p:
            break
        kept.add(i)
        mass += probs[i].item()
    return kept | {y}, y not in kept


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2)).train()
    with torch.no_grad():
        model.lm_head.weight.mul_(12)  # peaked enough for top-p to drop many tokens
    ids = torch.randint(1, 97, (3, 30))
    mask = torch.ones_like(ids)
    mask[1, 20:] = 0
    return model, ids, mask


@pytest.mark.parametrize("p", [0.3, 0.8, 0.95])
@pytest.mark.parametrize("ties", [False, True])
def test_set_matches_the_written_out_rule(p, ties):
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(300, 41, generator=g) * 2.5
    if ties:
        logits = (logits * 2).round() / 2  # many equal values, as in bf16
    ids = torch.randint(0, 41, (300,), generator=g)
    keep, outside = top_p_support(logits, ids, p, rows=64)
    for r in range(300):
        want, out = _reference_set(logits[r], ids[r].item(), p)
        got = set(keep[r].nonzero().flatten().tolist())
        assert len(got) == len(want) and ids[r].item() in got
        assert outside[r].item() == out
        assert sorted(logits[r][list(got)].tolist()) == sorted(logits[r][list(want)].tolist())


def test_set_matches_vllm():
    sampler = pytest.importorskip("vllm.v1.sample.ops.topk_topp_sampler")
    # The PyTorch version of vLLM's rule (on the GPU it runs a Triton kernel instead).
    logits = torch.randn(400, 500, generator=torch.Generator().manual_seed(5)) * 3
    cut = sampler.apply_top_k_top_p_pytorch(logits.clone(), None, torch.full((400,), 0.95))
    keep, _ = top_p_support(logits, logits.argmax(-1), 0.95)
    assert torch.equal(keep, torch.isfinite(cut))


def test_logps_and_gradients_match_reference(setup):
    model, ids, mask = setup
    t, n = _trainer(0.8), 24
    logits = model(input_ids=ids, attention_mask=mask).logits[:, -n - 1:-1]
    y = ids[:, -n:]
    keep = torch.zeros_like(logits, dtype=torch.bool)
    for b in range(3):
        for c in range(n):
            keep[b, c, list(_reference_set(logits[b, c], y[b, c].item(), 0.8)[0])] = True
    want = logits.masked_fill(~keep, -1e30).log_softmax(-1).gather(-1, y[..., None])[..., 0]
    got = t._get_per_token_logps_and_entropies(model, ids, mask, n)[0]
    real = mask[:, -n:].bool()
    torch.testing.assert_close(got[real], want[real], rtol=1e-4, atol=1e-4)
    grads = []
    for x in (want, got):
        model.zero_grad()
        x[real].sum().backward()
        grads.append(torch.cat([q.grad.flatten().clone() for q in model.parameters()]))
    assert (grads[0] - grads[1]).norm() < 1e-3 * grads[0].norm()


def test_skipping_padding_blocks_changes_nothing_on_written_tokens():
    g = torch.Generator().manual_seed(11)
    logits = (torch.randn(1, 200, 50, generator=g) * 6).round() / 3  # ties, as in bf16
    ids = torch.randint(0, 50, (1, 200), generator=g)
    for length in (1, 31, 32, 33, 64, 150, 200):
        real = torch.arange(200)[None] < length
        full = top_p_support(logits, ids, 0.9, rows=32)
        fast = top_p_support(logits, ids, 0.9, rows=32, real=real)
        assert torch.equal(full[0][real], fast[0][real])
        assert torch.equal(full[1][real], fast[1][real])
        skipped = -(-length // 32) * 32  # first position of the first all-padding block
        assert fast[0][:, skipped:].all() and not fast[1][:, skipped:].any()


def test_constant_reward_has_no_average_push_only_with_the_fix():
    logits = torch.randn(1, 60, generator=torch.Generator().manual_seed(7)) * 2
    keep, _ = top_p_support(logits, logits.argmax(-1), 0.95)
    sampler = logits.masked_fill(~keep, float("-inf")).softmax(-1)[0]
    pushes = []
    for fixed in (False, True):
        total = torch.zeros(60)
        for y in sampler.nonzero().flatten().tolist():
            x = logits.clone().requires_grad_()
            z = x
            if fixed:
                z = x.masked_fill(~top_p_support(x, torch.tensor([y]), 0.95)[0], float("-inf"))
            z.log_softmax(-1)[0, y].backward()
            total += sampler[y] * x.grad[0]
        pushes.append(total.abs().sum().item())
    assert pushes[0] > 1e-2
    assert pushes[1] < 1e-5


def test_off_is_the_old_path_and_entropy_is_unchanged(setup, monkeypatch):
    model, ids, mask = setup
    on, off = _trainer(0.8), _trainer(None)
    with torch.no_grad():
        a = on._get_per_token_logps_and_entropies(model, ids, mask, 24)[0]
        monkeypatch.setattr("rlforge.train.chunked_logps.top_p_support",
                            lambda *_, **__: pytest.fail("used although the option is off"))
        b = off._get_per_token_logps_and_entropies(model, ids, mask, 24)[0]
    real = mask[:, -24:].bool()
    assert (a[real] >= b[real] - 1e-5).all() and (a[real] > b[real] + 1e-3).any()
    assert on._metrics["train"]["entropy"] == off._metrics["train"]["entropy"]
    assert len(on._metrics["train"]["top_p/written_token_outside_frac"]) == 1
    assert "top_p/written_token_outside_frac" not in off._metrics["train"]


def test_refuses_trls_own_path(setup):
    model, ids, mask = setup
    with pytest.raises(ValueError, match="renormalize_top_p"):
        _trainer(0.8)._get_per_token_logps_and_entropies(
            model, ids, mask, 24, compute_aux_loss=True)


def test_run3_differs_from_run2_in_one_setting():
    a, b = (load_grpo_config(str(f)).model_dump() for f in (_RUN2, _RUN3))
    assert (a.pop("experiment_id"), b.pop("experiment_id")) == (
        "grpo-fixed-denominator-minicpm5", "grpo-fixed-denominator-topp-fix-minicpm5")
    assert (a["grpo"].pop("renormalize_top_p"), b["grpo"].pop("renormalize_top_p")) == (False, True)
    assert a == b


@pytest.mark.parametrize("key,value", [("top_p", 1.0), ("top_k", 20), ("min_p", 0.1),
                                       ("logits_chunk_size", 0), ("use_liger_kernel", True)])
def test_config_refuses_settings_the_fix_does_not_cover(key, value):
    cfg = load_grpo_config(str(_RUN3))
    raw = cfg.model_dump()
    raw["grpo"][key] = value
    if key == "logits_chunk_size":
        raw["grpo"]["trim_trailing_padding"] = False
    with pytest.raises(ValueError, match="renormalize_top_p"):
        type(cfg).model_validate(raw)
