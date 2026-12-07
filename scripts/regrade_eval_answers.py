#!/usr/bin/env python3
"""Re-grade a saved eval's answers with the standard grader, optionally under load.

Why (2026-12-06): checks of the CPU time rule (sandbox/base.py
standard_grading_config) on real answers:
  A. quiet: compare with the verdicts recorded by the eval (clock rule). The new
     rule can only change timeouts (computing time <= clock time for normal
     programs); a pass turning into a fail must be investigated.
  B. --load-per-core 1: one busy process per fast core, pinned to the same cores
     as the graded code (clock time ~2x, more than the Gemma sweep's ~1.6x).
     Compared with A, the verdicts must not change.
Also re-grades the base model's test answers on the rule the final eval uses.

Usage:
  .venv/bin/python scripts/regrade_eval_answers.py --answers <eval>/answers.jsonl \
      --out runs/regrade_eval_quiet.jsonl [--load-per-core 1] [--compare <other.jsonl>]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.models.thinking_format import format_for_model  # noqa: E402
from rlforge.sandbox.base import standard_grading_config  # noqa: E402
from rlforge.sandbox.subprocess_sandbox import fast_cores  # noqa: E402
from rlforge.train.reward import VerifierReward  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--answers", required=True)
ap.add_argument("--tasks", default="data/run3_test.jsonl")
ap.add_argument("--model", default="google/gemma-4-E2B-it")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--load-per-core", type=int, default=0, help="busy processes per fast core")
ap.add_argument("--out", required=True)
ap.add_argument("--compare", default="", help="another output of this script to diff against")
args = ap.parse_args()

fmt = format_for_model(args.model)
rows = [json.loads(l) for l in open(args.answers)]
tasks = {t.task_id: t for t in load_tasks(args.tasks)}
cfg = standard_grading_config()
g = VerifierReward(tasks, cfg, allow_legacy=True)  # allow_legacy: as the eval grades

hogs = []
if args.load_per_core:
    cores = sorted(fast_cores())
    for _ in range(args.load_per_core * len(cores)):
        p = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        os.sched_setaffinity(p.pid, cores)
        hogs.append(p)
    print(f"load: {len(hogs)} busy processes on cores {cores}", flush=True)


def one(r):
    _, answer, closed = fmt.split(r["text"])
    if not closed:
        return {"round": r["round"], "task_id": r["task_id"], "failure_type": "no_answer",
                "passed": False, "cpu_time_s": None, "exec_time_s": None, "timeout_kind": None}
    res = g.grade(r["task_id"], answer)
    return {"round": r["round"], "task_id": r["task_id"], "failure_type": res["failure_type"],
            "passed": res["correctness"] == 1.0, "cpu_time_s": res.get("cpu_time_s"),
            "exec_time_s": res.get("exec_time_s"), "timeout_kind": res.get("timeout_kind")}


t0 = time.time()
try:
    with ThreadPoolExecutor(args.workers) as ex:
        out = list(ex.map(one, rows))
finally:
    for p in hogs:
        p.kill()
    for p in hogs:
        p.wait()
Path(args.out).write_text("".join(json.dumps(o) + "\n" for o in out))
from rlforge.verify.runner import GRADER_VERSION  # noqa: E402
meta = {"answers": args.answers, "grader_version": GRADER_VERSION,
        "sandbox": cfg.model_dump(), "sandbox_config_id": cfg.sandbox_config_id,
        "workers": args.workers, "load_per_core": args.load_per_core, "seconds": round(time.time() - t0)}
Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
print(json.dumps(meta), flush=True)
print("pass rate", round(sum(o["passed"] for o in out) / len(out), 4),
      "failure types", dict(Counter(o["failure_type"] for o in out)), flush=True)


def diff(a_rows, b_rows, label):
    key = lambda o: (o["round"], o["task_id"])
    a = {key(o): o for o in a_rows}
    changes = [(k, a[k]["failure_type"], o["failure_type"]) for o in b_rows
               for k in [key(o)] if a[k]["passed"] != o["passed"]]
    ft_changes = sum(a[key(o)]["failure_type"] != o["failure_type"] for o in b_rows)
    print(f"{label}: pass/fail changes {len(changes)}, failure-type changes {ft_changes}")
    for c in changes:
        print("  ", c)
    return changes


recorded = [{"round": r["round"], "task_id": r["task_id"], "failure_type": r["failure_type"],
             "passed": r["passed"]} for r in rows]
ch = diff(recorded, out, "vs recorded (clock rule)")
print("  of which pass -> fail:", sum(1 for _, a, b in ch if a == "pass"))
if args.compare:
    diff([json.loads(l) for l in open(args.compare)], out, f"vs {args.compare}")
cpu = sorted(o["cpu_time_s"] for o in out if o["cpu_time_s"] is not None)
if cpu:
    print("stdin/stdout suites: computing time p50/p99/max (s):",
          cpu[len(cpu) // 2], cpu[int(len(cpu) * 0.99)], cpu[-1],
          "| within 10 s of the limit:", sum(55 <= c <= 65 for c in cpu))
