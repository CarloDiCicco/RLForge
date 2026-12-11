#!/usr/bin/env python3
"""Summarize the base-model screen (scripts/run_base_screen.sh, 2026-12-09).

One sweep file per config (<model>_<style>.jsonl) in the screen folder. All configs
are compared on the tasks they have ALL finished, with the Gemma E2B -it sweep on
the same tasks as the reference. Per config:
- pass rate, and solved-at-least-once (pass@4);
- task groups always / mixed / never. Mixed tasks are what matters: GRPO learns
  only from groups where some answers pass and some fail;
- answers with a ```python block in the graded part (format health);
- cut-offs at the cap, and LOOPS: cut-off answers whose tail is mostly repeated
  lines (endless repetition), the failure mode we worry most about;
- answer length.
Note: the -it reference was graded with the older grader (g2); the screen uses g3.

Usage: .venv/bin/python scripts/summarize_base_screen.py runs/base_screen
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlforge.models.thinking_format import GEMMA4, NO_TAGS, QWEN  # noqa: E402

# How each style's answers were split for grading (same rule as the sweep).
FMT = {"chat": QWEN, "none": NO_TAGS, "nothink": NO_TAGS}  # by config-name suffix


def load(path: Path) -> dict[str, dict]:
    return {r["task_id"]: r for r in map(json.loads, path.open())}


def looping(text: str) -> bool:
    """Tail made of mostly repeated lines: fewer than half of the last 60
    non-empty lines are distinct. Lines are the unit because loops in these
    models repeat a sentence or a code line; a single very long repeated line
    (e.g. '0 0 0 ...') is caught by the character check."""
    tail = text[-6000:]
    lines = [l.strip() for l in tail.splitlines() if l.strip()][-60:]
    if len(lines) >= 10:
        return len(set(lines)) / len(lines) < 0.5
    return len(set(tail[-2000:].split())) < 20  # one long line of a few repeated tokens


def row(name: str, recs: list[dict], fmt) -> str:
    answers = [a for r in recs for a in r["answers"]]
    n = len(answers)
    rounds = recs[0]["rounds"]
    k = [r["n_passed"] for r in recs]
    always, mixed, never = (sum(x == rounds for x in k), sum(0 < x < rounds for x in k),
                            sum(x == 0 for x in k))
    has_py = sum("```python" in fmt.split(a["text"])[1] for a in answers) / n
    capped = [a for a in answers if a["hit_token_cap"]]
    loops = sum(looping(a["text"]) for a in capped)
    toks = [a["completion_tokens"] for a in answers]
    return (f"| {name} | {len(recs)} | {sum(a['passed'] for a in answers) / n:.3f} | "
            f"{(always + mixed) / len(recs):.2f} | **{mixed / len(recs):.2f}** | "
            f"{always}/{mixed}/{never} | {has_py:.2f} | {len(capped) / n:.3f} | {loops / n:.3f} | "
            f"{st.mean(toks):.0f} | {st.median(toks):.0f} |")


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/base_screen")
    runs = {}
    for p in sorted(d.glob("*.jsonl")):
        recs = load(p)
        if recs:
            runs[p.stem] = recs
    if not runs:
        sys.exit(f"no sweep files in {d}")
    print("Tasks swept so far: " + ", ".join(f"{k} {len(v)}" for k, v in runs.items()) + "\n")
    common = sorted(set.intersection(*(set(v) for v in runs.values())))
    it = load(Path("data/gemma4_e2b_sweep.jsonl"))
    print(f"Compared on the {len(common)} tasks all configs finished.\n")
    print("| Config | Tasks | Pass | Solved ≥1 | Mixed | Always/mixed/never | Python block "
          "| Cut off | Loops | Mean tok | Median tok |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    ref = [it[k] for k in common if k in it]
    if ref:
        print(row("Gemma E2B -it (reference)", ref, GEMMA4))
    for name, recs in runs.items():
        print(row(name, [recs[k] for k in common], FMT[name.rsplit("_", 1)[1]]))
    # Raw answers to read by hand: first 2 common tasks per config, plus one loop.
    out = d / "examples.txt"
    with out.open("w") as f:
        for name, recs in runs.items():
            fmt = FMT[name.rsplit("_", 1)[1]]
            picks = [recs[k]["answers"][0] for k in common[:2]]
            picks += [a for k in common for a in recs[k]["answers"]
                      if a["hit_token_cap"] and looping(a["text"])][:1]
            for a in picks:
                f.write(f"===== {name} | passed={a['passed']} tokens={a['completion_tokens']} "
                        f"capped={a['hit_token_cap']} failure={a['failure_type']}\n"
                        f"{a['text'][:1500]}\n[...]\n{a['text'][-1000:]}\n"
                        f"--- graded part has python block: "
                        f"{'```python' in fmt.split(a['text'])[1]}\n\n")
    print(f"\nexamples: {out}")


if __name__ == "__main__":
    main()
