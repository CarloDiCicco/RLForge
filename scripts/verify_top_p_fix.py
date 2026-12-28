"""
scripts/verify_top_p_fix.py
───────────────────────────
Before MiniCPM run 3: does `renormalize_top_p` work with the real model and vLLM?

1. vLLM writes a few answers with the run's sampling and reports the probability it
   gave each token. The trainer scores the same tokens, fix off and fix on.
   Off: trainer minus vLLM is below 0 on average (the mismatch). On: it must be ~0,
   and almost no written token may fall outside the recomputed top-p set.
2. One full-length answer (32,768 tokens) goes forward and backward, fix off and on:
   the fix must fit in memory; the extra time is printed.

No weights are saved or updated. Usage (repo root, GPU free):
    .venv/bin/python scripts/verify_top_p_fix.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from verify_vllm_sync import build_trainer  # noqa: E402

from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.prompt_template import build_prompt_for_task  # noqa: E402
from rlforge.train.grpo_config import load_grpo_config  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # results reach a log file at once
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo-fixed-denominator-topp-fix-minicpm5.yaml")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--tasks", type=int, default=8)
    args = ap.parse_args()
    cfg = load_grpo_config(args.config)
    assert cfg.grpo.renormalize_top_p, "this config does not use the fix"
    top_p = cfg.grpo.top_p
    # The run's own memory cap (as scripts/train_grpo.py). Without it this script took
    # the whole unified memory and the system killed other sessions (2026-12-27).
    torch.cuda.set_per_process_memory_fraction(cfg.grpo.max_memory_fraction)

    train_ids = json.loads(Path(cfg.train_split).read_text())[:args.tasks]
    tasks = {t.task_id: t for t in load_tasks(cfg.tasks_file) if t.task_id in set(train_ids)}
    trainer, tok = build_trainer(cfg, [[{"role": "user", "content": "x"}]] * 2, args.max_tokens,
                                 tempfile.mkdtemp(prefix="top_p_fix_"))
    model, vg = trainer.model, trainer.vllm_generation
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": build_prompt_for_task(tasks[t])[0]}], tokenize=True,
        add_generation_prompt=True, enable_thinking=cfg.enable_thinking, return_dict=False)
        for t in train_ids]
    vg.sync_weights()
    _, answers, logprobs, _ = vg.generate(prompts=prompts, images=None, num_generations=1)
    vllm = torch.cat([torch.tensor([lp[0] for lp in row]) for row in logprobs])

    print(f"\n1. {len(vllm)} tokens in {len(answers)} answers, top_p {top_p}")
    signed, outside = {}, 1.0
    for name, value in (("off", None), ("on", top_p)):
        trainer.renormalize_top_p = value
        trainer._metrics = {"train": collections.defaultdict(list)}
        parts = []
        for p, c in zip(prompts, answers, strict=True):
            ids = torch.tensor([p + list(c)], device=model.device)
            with torch.no_grad():
                parts.append(trainer._get_per_token_logps_and_entropies(
                    model, ids, torch.ones_like(ids), len(c), batch_size=1)[0][0].float().cpu())
        diff = torch.cat(parts) - vllm
        signed[name] = diff.mean().item()
        print(f"   fix {name:<3}: trainer - vLLM = {diff.mean():+.4f} on average, "
              f"absolute {diff.abs().mean():.4f}, largest {diff.abs().max():.3f}")
        fracs = trainer._metrics["train"]["top_p/written_token_outside_frac"]
        if fracs:
            outside = sum(f * len(c) for f, c in zip(fracs, answers, strict=True)) / len(vllm)
            print(f"            written tokens outside the recomputed set: {100 * outside:.3f}%")

    n = cfg.grpo.max_completion_length
    print(f"\n2. one {n}-token answer, forward + backward")
    text = (list(answers[0]) * (n // len(answers[0]) + 1))[:n]
    ids = torch.tensor([prompts[0] + text], device=model.device)
    # As Trainer.train() does before the first step; without it 32k tokens do not fit.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs)
    model.train()
    for name, value in (("off", None), ("on", top_p)):
        trainer.renormalize_top_p = value
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.time()
        with trainer.compute_loss_context_manager():  # the run's bf16 autocast
            logps = trainer._get_per_token_logps_and_entropies(
                model, ids, torch.ones_like(ids), n, batch_size=1)[0]
        logps.mean().backward()
        torch.cuda.synchronize()
        finite = torch.isfinite(logps).all().item() and all(
            torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        print(f"   fix {name:<3}: {time.time() - start:.1f} s, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, all values finite: {finite}")
        assert finite

    ok = abs(signed["on"]) < 0.3 * abs(signed["off"]) and outside < 0.01
    print("\nRESULT:", "OK, the fix removes the mismatch" if ok else "NOT OK, do not start run 3")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
