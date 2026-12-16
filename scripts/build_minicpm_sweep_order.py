"""Sweep order for the MiniCPM5-2B-Midtrain pool sweep, function tasks early (2026-12-11).

Why: the test is 38% function tasks (167 LeetCode of 444), but the pool is mostly
stdin/stdout (function tasks: 277 LiveCodeBench LeetCode + 1,460 DeepCoder
"assert" tasks of 11,685). In the Gemma order the DeepCoder function tasks are
spread over all 11k positions, so a sweep that stops at ~5,500 would reach only
about half of them and the training split would be ~15% function. Sweeping all
of them early gets the split as close to the test's mix as the pool allows.

Order (same pool and test exclusion as data/splits/gemma_sweep_order.json):
  1. the LiveCodeBench block, UNCHANGED (positions 0-591, both formats): the
     tasks closest to the test, and the screen/first sweep already covered part
     of it, so their saved order_index and per-task seeds stay valid;
  2. every DeepCoder function task ("assert" sources), in their Gemma-order
     relative order;
  3. every DeepCoder stdin/stdout task, in their Gemma-order relative order.

Output: data/splits/minicpm_sweep_order.json
Usage (repo root): .venv/bin/python scripts/build_minicpm_sweep_order.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

POOL = Path("data/gemma_pool.jsonl")
GEMMA_ORDER = Path("data/splits/gemma_sweep_order.json")
OUT = Path("data/splits/minicpm_sweep_order.json")


def main() -> None:
    source = {}
    for line in POOL.open():
        t = json.loads(line)
        source[t["task_id"]] = t["source"]
    order = json.loads(GEMMA_ORDER.read_text())

    is_lcb = [source[t].startswith("livecodebench") for t in order]
    n_lcb = sum(is_lcb)
    # The LiveCodeBench block must be the order's prefix, or step 1 would move tasks.
    if not all(is_lcb[:n_lcb]) or any(is_lcb[n_lcb:]):
        raise SystemExit("LiveCodeBench tasks are not one block at the start of the Gemma order")
    lcb = order[:n_lcb]
    dc_function = [t for t in order[n_lcb:] if source[t].endswith("_assert")]
    dc_stdio = [t for t in order[n_lcb:] if source[t].endswith("_stdio")]
    new = lcb + dc_function + dc_stdio
    if sorted(new) != sorted(order):
        raise SystemExit("new order is not a permutation of the Gemma order")

    OUT.write_text(json.dumps(new, indent=1) + "\n")
    print(f"{len(new)} tasks -> {OUT}: LiveCodeBench 0-{n_lcb - 1}, DeepCoder function "
          f"{n_lcb}-{n_lcb + len(dc_function) - 1}, DeepCoder stdin/stdout "
          f"{n_lcb + len(dc_function)}-{len(new) - 1}")
    print("first 5,500 by source:", dict(Counter(source[t] for t in new[:5500])))


if __name__ == "__main__":
    main()
