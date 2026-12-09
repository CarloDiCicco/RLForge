#!/usr/bin/env python3
"""Compare the prompt-style trials of the Gemma 4 E2B BASE checkpoint (2026-12-09).

Reads the trial sweeps written by scripts/run_base_checks.sh (one file per prompt
style, the same first N usable tasks of the Gemma sweep order) and puts the -it
model's sweep on the SAME tasks beside them as the reference. Per style:
pass rate, share of answers that closed their reasoning, share with a ```python
block in the graded answer, cut-offs at the cap, length, and task groups
(always / mixed / never). Why: Dr. GRPO (2503.20783) shows a template can
cripple a base model before RL, which inflates any later gain, so the style is
chosen on the base model's own pre-RL behaviour.

Usage: .venv/bin/python scripts/summarize_base_trials.py runs/sweep_trials
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlforge.models.thinking_format import GEMMA4, NO_TAGS, PLAIN_THINK  # noqa: E402

# How each style's answers are split (the same rule the sweep graded with).
FMT = {"plain": PLAIN_THINK, "none": NO_TAGS, "chatit": GEMMA4}


def load(path: Path) -> dict[str, dict]:
    return {r["task_id"]: r for r in map(json.loads, path.open())}


def row(name: str, recs: list[dict], fmt) -> str:
    answers = [a for r in recs for a in r["answers"]]
    n = len(answers)
    passed = sum(a["passed"] for a in answers) / n
    closed = sum(a["closed_thinking"] for a in answers) / n
    has_py = sum("```python" in fmt.split(a["text"])[1] for a in answers) / n
    capped = sum(a["hit_token_cap"] for a in answers) / n
    toks = [a["completion_tokens"] for a in answers]
    k = [r["n_passed"] for r in recs]
    rounds = recs[0]["rounds"]
    groups = (sum(x == rounds for x in k), sum(0 < x < rounds for x in k), sum(x == 0 for x in k))
    return (f"| {name} | {len(recs)} | {passed:.3f} | {closed:.2f} | {has_py:.2f} | {capped:.3f} | "
            f"{st.mean(toks):.0f} | {st.median(toks):.0f} | {groups[0]}/{groups[1]}/{groups[2]} |")


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/sweep_trials")
    trials = {s: load(d / f"gemma4_e2b_base_{s}.jsonl") for s in FMT
              if (d / f"gemma4_e2b_base_{s}.jsonl").exists()}
    if not trials:
        sys.exit(f"no trial files in {d}")
    common = set.intersection(*(set(t) for t in trials.values()))
    it = {k: v for k, v in load(Path("data/gemma4_e2b_sweep.jsonl")).items() if k in common}
    print(f"{len(common)} tasks common to all trials\n")
    print("| Style | Tasks | Pass | Closed | Python block | Cut off | Mean tok | Median tok | Always/mixed/never |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(row("-it reference (chat)", [it[k] for k in sorted(common) if k in it], GEMMA4))
    for s, t in trials.items():
        print(row(f"base, {s}", [t[k] for k in sorted(common)], FMT[s]))
    # A few raw answers per style, to read by hand (start and end of each).
    out = d / "examples.txt"
    with out.open("w") as f:
        for s, t in trials.items():
            for k in sorted(common)[:3]:
                a = t[k]["answers"][0]
                f.write(f"===== {s} | {k} | passed={a['passed']} tokens={a['completion_tokens']} "
                        f"failure={a['failure_type']}\n{a['text'][:1500]}\n[...]\n{a['text'][-1200:]}\n\n")
    print(f"\nexamples: {out}")


if __name__ == "__main__":
    main()
