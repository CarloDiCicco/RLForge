#!/usr/bin/env python3
"""Re-grade the timed-out answers of a sweep file with the current grader.

Why (2026-12-05): the first 489 tasks of data/gemma4_e2b_sweep.jsonl were graded
before the sandbox I/O fix (stdin via pipe + 32 KB reads, slowed by busy threads
in the sweep process: false timeouts on tasks with large test inputs/outputs; see
tests/test_busy_parent_io.py). A slow-grader bug can only turn a pass or a wrong
answer into a timeout, so re-grading the timeouts is enough. Writes corrections
to --out (one line per re-graded answer); the sweep file itself is not modified
(the sweep may still be appending to it). Apply them when building the splits.

Usage: .venv/bin/python scripts/regrade_sweep_timeouts.py --first 489
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.models.thinking_format import format_for_model  # noqa: E402
from rlforge.sandbox.base import standard_grading_config  # noqa: E402
from rlforge.train.reward import VerifierReward  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", default="data/gemma4_e2b_sweep.jsonl")
ap.add_argument("--pool", default="data/gemma_pool.jsonl")
ap.add_argument("--model", default="google/gemma-4-E2B-it")
ap.add_argument("--first", type=int, required=True, help="re-grade only the first N tasks of the file")
ap.add_argument("--skip", type=int, default=0, help="start after this many tasks (checks of later parts)")
ap.add_argument("--out", default="data/gemma4_e2b_sweep_regrade.jsonl")
# Few workers: the running sweep already grades 8 at a time on the 10 fast cores.
ap.add_argument("--workers", type=int, default=2)
args = ap.parse_args()

fmt = format_for_model(args.model)
rows = [json.loads(l) for l in open(args.sweep)][args.skip: args.first]
jobs = [(r["task_id"], i, a) for r in rows for i, a in enumerate(r["answers"])
        if a["failure_type"] == "timeout"]
need = {t for t, _, _ in jobs}
tasks = {t.task_id: t for t in load_tasks(args.pool) if t.task_id in need}
# Same limits as the sweep.
g = VerifierReward(tasks, standard_grading_config())


def one(job):
    tid, i, a = job
    res = g.grade(tid, fmt.split(a["text"])[1])
    return {"task_id": tid, "answer": i, "old": a["failure_type"], "new": res["failure_type"],
            "passed": res["correctness"] == 1.0, "timeout_kind": res.get("timeout_kind"),
            "cpu_time_s": res.get("cpu_time_s"), "exec_time_s": res.get("exec_time_s")}


with ThreadPoolExecutor(args.workers) as ex, open(args.out, "w") as f:
    for k, rec in enumerate(ex.map(one, jobs), 1):
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"{k}/{len(jobs)} {rec['task_id']} ans{rec['answer']}: {rec['new']}", flush=True)
