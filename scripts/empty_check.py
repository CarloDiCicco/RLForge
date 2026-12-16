"""Empty-solution check: drop tasks whose tests a do-nothing program passes.

Why: the gold check (reference solution passes every test) proves the tests can
be passed, not that they can only be passed by solving the task. If the
expected outputs are empty, or every assert expects None, a program that does
nothing earns reward 1: the task would reward no work, and the model could learn
to exploit it. This runs the do-nothing programs through the SAME grader as
training and the test eval (verify/runner.run_suite, standard grading config):

  - stdin/stdout tasks: `pass` (reads nothing, prints nothing);
  - function tasks: a `Solution` class whose every method returns None (LeetCode
    style, `Solution().method(...)`) plus a top-level function with the task's
    entry-point name returning None (DeepCoder style, `func(...)`).

It also reports, without running anything, stdin/stdout tasks whose expected
outputs are all the same after normalization (or that have a single test): a
program printing one constant would pass them. Those are weak tests, listed for
review, not dropped automatically.

Runs on CPU only, at low priority (nice 19) and with few workers, so it can run
beside a GPU sweep whose grading shares the CPU.

Output: <out>.jsonl (one record per task) and a printed summary.
Usage (repo root):
    .venv/bin/python scripts/empty_check.py --order data/splits/minicpm_sweep_order.json \
        --limit 5500 --out data/empty_check_pool
    .venv/bin/python scripts/empty_check.py --pool data/run3_test.jsonl \
        --order data/splits/run3_test.json --out data/empty_check_test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.sandbox import make_sandbox  # noqa: E402
from rlforge.sandbox.base import standard_grading_config  # noqa: E402
from rlforge.verify.runner import _norm, run_suite  # noqa: E402

STDIO_STUB = "pass\n"


def function_stub(entry_point: str | None) -> str:
    """Do-nothing code for both function-task shapes (class method or plain function)."""
    code = ("class Solution:\n"
            "    # any method name returns a function that returns None\n"
            "    def __getattr__(self, name):\n"
            "        return lambda *args, **kwargs: None\n")
    if entry_point and entry_point.isidentifier():
        code += f"\n\ndef {entry_point}(*args, **kwargs):\n    return None\n"
    return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/gemma_pool.jsonl")
    ap.add_argument("--order", required=True, help="JSON list of task ids")
    ap.add_argument("--limit", type=int, default=0, help="first N ids of the order (0 = all)")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.nice(19)  # inherited by the sandbox subprocesses
    tasks = {t.task_id: t for t in load_tasks(args.pool)}
    ids = json.loads(Path(args.order).read_text())
    if args.limit:
        ids = ids[:args.limit]
    sandbox = make_sandbox(standard_grading_config())

    def check(tid: str) -> dict:
        task = tasks[tid]
        suite = task.grading_suite("hidden")
        rec = {"task_id": tid, "source": task.source, "kind": suite.kind if suite else None}
        if suite is None or suite.is_empty():
            rec.update(empty_passed=None, note="no hidden suite")
            return rec
        if suite.kind == "stdin_stdout":
            code = STDIO_STUB
            outs = {_norm(p.stdout) for p in suite.io_pairs}
            rec["n_tests"] = len(suite.io_pairs)
            rec["distinct_outputs"] = len(outs)
        else:
            code = function_stub(task.entry_point)
            rec["n_tests"] = sum(1 for a in suite.asserts if a.strip().startswith("assert"))
        res = run_suite(sandbox, code, suite)
        rec["empty_passed"] = bool(res.passed)
        rec["failure_type"] = getattr(res.failure_type, "value", str(res.failure_type))
        return rec

    t0 = time.time()
    out = Path(args.out + ".jsonl")
    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, out.open("w") as f:
        for i, rec in enumerate(pool.map(check, ids), 1):
            recs.append(rec)
            f.write(json.dumps(rec) + "\n")
            if i % 500 == 0:
                print(f"[empty] {i}/{len(ids)} checked, {sum(bool(r.get('empty_passed')) for r in recs)} "
                      f"passed by a do-nothing program ({time.time() - t0:.0f} s)", flush=True)

    passed = [r for r in recs if r.get("empty_passed")]
    const = [r for r in recs if r.get("distinct_outputs") == 1]
    print(f"[empty] {len(recs)} tasks in {time.time() - t0:.0f} s -> {out}")
    print(f"[empty] PASSED by a do-nothing program: {len(passed)} "
          f"{dict(Counter(r['source'] for r in passed))}")
    for r in passed[:30]:
        print(f"    {r['task_id']}  {r['source']}  tests={r.get('n_tests')}")
    print(f"[empty] stdin/stdout with ONE distinct expected output (constant output passes): "
          f"{len(const)} {dict(Counter(r['source'] for r in const))}")
    print(f"        of which with a single test: {sum(1 for r in const if r.get('n_tests') == 1)}")
    print(f"[empty] no hidden suite: {sum(1 for r in recs if r.get('empty_passed') is None)}")


if __name__ == "__main__":
    main()
