#!/usr/bin/env python3
"""Build the training pool and sweep order for the Gemma 4 baseline (2026-12-05).

Pool = (1) older LiveCodeBench problems + (2) the run-3 DeepCoder pool.

(1) LiveCodeBench, contest date before 2024-08-01 (the test window starts on
    that day), AtCoder and LeetCode only: the test's two platforms and formats
    (the 9 Codeforces problems are dropped). Same "train on older, test on newer"
    split DeepCoder used (its dataset card: training = LCB May 2023 - Jul 2024,
    test = LCB Aug 2024 - Feb 2025). No reference solutions, so no gold check;
    their tests are LiveCodeBench's own.
(2) DeepCoder TACO-Verified + SYNTHETIC-1, the 11,093 tasks whose reference
    solution passed every test in our sandbox (data/run3_gold.jsonl).

Outputs
- data/gemma_pool.jsonl                both sources, one task per line
- data/splits/gemma_dev.json           100 LiveCodeBench tasks held out: never
                                       trained on; read during development
                                       (learning curve, run length) so the test
                                       is scored only once
- data/splits/gemma_sweep_order.json   sweep order: all LiveCodeBench tasks
                                       first (dev included, to know their base
                                       pass rate), then DeepCoder, each shuffled
                                       with a fixed seed
- data/splits/gemma_pool_report.json   counts and the overlap check

Overlap check against the test (data/run3_test.jsonl): no shared task id, no
shared normalised statement, no shared LeetCode entry point + statement start.
Any hit stops the script.

Usage: .venv/bin/python scripts/build_gemma_pool.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlforge.adapters.task_loader import load_tasks  # noqa: E402

TEST_START = "2024-08-01"
LCB_FILES = ["data/livecodebench_stdin_stdout.jsonl", "data/livecodebench_leetcode.jsonl"]
DEEPCODER_POOL = "data/run3_pool.jsonl"
GOLD = "data/run3_gold.jsonl"
TEST = "data/run3_test.jsonl"
N_DEV = 100
SEED = 0


def norm(text: str) -> str:
    """Statement normalised for duplicate detection: lower case, no whitespace or punctuation."""
    return re.sub(r"[\W_]+", "", text.lower())


def platform(t) -> str:
    # LeetCode rows carry no platform field; they are the ones with an entry point.
    return t.metadata.get("platform") or ("leetcode" if t.entry_point else "unknown")


def main() -> None:
    lcb = [t for f in LCB_FILES for t in load_tasks(f)
           if str(t.metadata.get("contest_date", "")) < TEST_START
           and platform(t) in ("atcoder", "leetcode")]
    gold = {json.loads(l)["task_id"] for l in open(GOLD)
            if json.loads(l)["status"] == "verified"}
    dc = [t for t in load_tasks(DEEPCODER_POOL) if t.task_id in gold]

    # Overlap check against the test set.
    test = load_tasks(TEST)
    test_ids = {t.task_id for t in test}
    test_text = {norm(t.prompt) for t in test}
    test_lc = {(t.entry_point, norm(t.prompt)[:200]) for t in test if t.entry_point}
    hits = [t.task_id for t in lcb + dc
            if t.task_id in test_ids or norm(t.prompt) in test_text
            or (t.entry_point and (t.entry_point, norm(t.prompt)[:200]) in test_lc)]
    if hits:
        sys.exit(f"overlap with the test set: {hits[:10]} ({len(hits)} tasks)")
    ids = [t.task_id for t in lcb + dc]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate task ids across the two sources")

    rng = random.Random(SEED)
    lcb_ids = sorted(t.task_id for t in lcb)
    dc_ids = sorted(t.task_id for t in dc)
    rng.shuffle(lcb_ids)
    rng.shuffle(dc_ids)
    # Dev set: the first N_DEV of the shuffled LiveCodeBench order (random, both
    # platforms in about their natural proportion).
    dev = sorted(lcb_ids[:N_DEV])

    Path("data/gemma_pool.jsonl").write_text(
        "".join(json.dumps(t.model_dump(mode="json")) + "\n" for t in lcb + dc))
    Path("data/splits/gemma_dev.json").write_text(json.dumps(dev, indent=1) + "\n")
    Path("data/splits/gemma_sweep_order.json").write_text(
        json.dumps(lcb_ids + dc_ids, indent=1) + "\n")
    by_id = {t.task_id: t for t in lcb}
    report = {
        "lcb_before": TEST_START,
        "lcb": len(lcb), "lcb_by_platform": dict(Counter(platform(t) for t in lcb)),
        "lcb_by_difficulty": dict(Counter(t.metadata.get("difficulty") for t in lcb)),
        "deepcoder": len(dc), "pool": len(ids),
        "dev": len(dev), "dev_by_platform": dict(Counter(platform(by_id[i]) for i in dev)),
        "overlap_with_test": 0, "seed": SEED,
    }
    Path("data/splits/gemma_pool_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
