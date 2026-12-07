#!/usr/bin/env python3
"""Grade chosen eval answers several times, one at a time, with the standard
grader; print verdict, computing time and clock time (2026-12-06).

Why: under the CPU time rule, 6 base-eval answers flipped pass -> timeout while
the GPU was busy (speed test). Hypothesis: they need ~60 s of computing time, and
GPU memory traffic (CPU and GPU share memory on the GB10) adds 1-3%. Run this with
the GPU idle and again busy to measure the difference.

Usage: .venv/bin/python scripts/time_boundary_answers.py <answers.jsonl> <repeats> ROUND:TASK_ID ...
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.models.thinking_format import GEMMA4  # noqa: E402
from rlforge.sandbox.base import standard_grading_config  # noqa: E402
from rlforge.train.reward import VerifierReward  # noqa: E402

answers, repeats, keys = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
want = {(int(k.split(":")[0]), k.split(":", 1)[1]) for k in keys}
rows = {(r["round"], r["task_id"]): r for l in open(answers) for r in [json.loads(l)]
        if (r["round"], r["task_id"]) in want}
tasks = {t.task_id: t for t in load_tasks("data/run3_test.jsonl") if t.task_id in {k[1] for k in want}}
g = VerifierReward(tasks, standard_grading_config(), allow_legacy=True)
for key in sorted(want):
    code = GEMMA4.split(rows[key]["text"])[1]
    for _ in range(repeats):
        t0 = time.time()
        res = g.grade(key[1], code)
        print(f"{key[0]}:{key[1]:16s} {res['failure_type']:8s} cpu={res.get('cpu_time_s')} "
              f"clock={time.time() - t0:.1f}s", flush=True)
