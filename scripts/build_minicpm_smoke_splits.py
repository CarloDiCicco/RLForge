"""Task lists for the MiniCPM5-2B-Midtrain smoke run (2026-12-11).

Train (data/splits/minicpm_smoke_train.json): the first 40 tasks, in sweep order,
of the base-model screen (MiniCPM Midtrain, thinking, 200 tasks x 4 answers)
that are MIXED (1-3 of 4 answers pass) and NEVER cut off (no answer reached the
32k cap), leaving out the 150 Gemma validation tasks (they are in the same pool). That is the filter planned for the real pool, so the smoke's step
times are those of the real run. 40 tasks = 5 steps of 8.

Val (data/splits/minicpm_smoke_val.json): 16 tasks of the Gemma run's
validation split (older LiveCodeBench, outside the training pool), 8
stdin/stdout + 8 function tasks, first in file order. The smoke only checks that
the probe works with MiniCPM; the real run gets its own validation split.

Usage (repo root):
    .venv/bin/python scripts/build_minicpm_smoke_splits.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

SCREEN = Path("runs/base_screen2/minicpm2b_mid_chat.jsonl")
POOL = Path("data/gemma_pool.jsonl")
GEMMA_VAL = Path("data/splits/gemma_val.json")
OUT_TRAIN = Path("data/splits/minicpm_smoke_train.json")
OUT_VAL = Path("data/splits/minicpm_smoke_val.json")
N_TRAIN, N_VAL_PER_SHAPE = 40, 8


def main() -> None:
    source = {}
    for line in POOL.open():
        t = json.loads(line)
        source[t["task_id"]] = t["source"]

    # The screen swept the pool in its fixed order, and the Gemma validation tasks
    # are part of that pool (41 of the first 200): keep all 150 out of training.
    val_all = json.loads(GEMMA_VAL.read_text())
    rows = [json.loads(line) for line in SCREEN.open()]
    keep = [r for r in rows
            if r["task_id"] not in set(val_all)
            and 0 < r["n_passed"] < r["rounds"]
            and not any(a["hit_token_cap"] for a in r["answers"])]
    keep.sort(key=lambda r: r["order_index"])  # sweep order, not finishing order
    train = [r["task_id"] for r in keep[:N_TRAIN]]
    if len(train) < N_TRAIN:
        raise SystemExit(f"only {len(train)} mixed, never-cut tasks in {SCREEN}")

    val = ([v for v in val_all if source[v] == "livecodebench_stdio"][:N_VAL_PER_SHAPE]
           + [v for v in val_all if source[v] == "livecodebench_leetcode"][:N_VAL_PER_SHAPE])
    overlap = set(train) & set(val)
    if overlap:
        raise SystemExit(f"train/val overlap: {sorted(overlap)}")

    OUT_TRAIN.write_text(json.dumps(train, indent=1) + "\n")
    OUT_VAL.write_text(json.dumps(val, indent=1) + "\n")
    print(f"{len(rows)} screened, {len(keep)} mixed & never cut; train {len(train)} "
          f"{dict(Counter(source[t] for t in train))} -> {OUT_TRAIN}")
    print(f"val {len(val)} {dict(Counter(source[t] for t in val))} -> {OUT_VAL}")


if __name__ == "__main__":
    main()
