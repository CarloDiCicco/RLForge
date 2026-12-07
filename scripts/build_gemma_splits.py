#!/usr/bin/env python3
"""Build the train and validation splits of the first Gemma run (2026-12-06).

Input: the Gemma 4 E2B sweep (data/gemma4_e2b_sweep.jsonl, 4 answers per task,
training sampling) plus the re-grade of its timed-out answers with the standard
grader (scripts/regrade_sweep_timeouts.py).

Groups (by the corrected number of passing answers out of 4):
  mixed = 1-3, always = 4, never = 0.

Validation (150 tasks, older LiveCodeBench only = the test's platforms, older
problems): per format 30 mixed + 25 always + 20 never, so 60/50/40 overall and
75 AtCoder (stdin/stdout) + 75 LeetCode (function). Mixed tasks show change in
both directions, always-solved ones show forgetting, never-solved ones new skill.

Train (1,000 tasks = 125 steps of 8): 800 mixed + 200 never solved (20%).
  - Mixed: every function-format mixed task left after validation (the test is
    38% function tasks and the pool has few), every LiveCodeBench mixed task left
    (closest to the test), then DeepCoder stdin/stdout mixed tasks at random.
  - Never: drawn at random with the same function share as the mixed part.
  - Fixed order: 125 batches of 8, never-solved tasks per batch in the repeating
    pattern 2,2,1,2,1 (8 per 40 tasks = 20%), each batch shuffled; one seed.
    The trainer reads 8 consecutive tasks per step (shuffle_dataset: false).

Outputs: data/splits/gemma_val.json, data/splits/gemma_train.json (ordered),
data/splits/gemma_splits_report.json.

Usage: .venv/bin/python scripts/build_gemma_splits.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

SWEEP = "data/gemma4_e2b_sweep.jsonl"
POOL = "data/gemma_pool.jsonl"
TEST = "data/splits/run3_test.json"
# Every label comes from the sweep's own grading (grader g2, sweep conditions),
# with ONE exception: the first 489 tasks were graded by code with the I/O bug
# (false timeouts on large test inputs/outputs, fixed 2026-12-05); their timed-out
# answers were re-graded once with the fixed code (same 60 s rule). That corrects
# a code error. Later quiet re-grades (runs/regrade_check_postfix*.jsonl) only
# measured load differences on part of the tasks, so they are NOT applied: every
# other task keeps the sweep's verdict. Any answer that passes on re-grade counts
# as a pass. The labels only SELECT training tasks (no score comes from them);
# training and evaluation grade with grader g3 (LiveCodeBench rule).
CORRECTIONS = ["data/gemma4_e2b_sweep_regrade.jsonl"]
N_STEPS, PER_STEP = 125, 8
N_NEVER = 200
NEVER_PATTERN = [2, 2, 1, 2, 1]                  # never-solved tasks per batch, repeating
VAL_PER_FORMAT = {"mixed": 30, "always": 25, "never": 20}
SEED = 0


def main() -> None:
    rng = random.Random(SEED)
    # Task format and source, from the pool.
    fmt, is_lcb = {}, {}
    for line in open(POOL):
        o = json.loads(line)
        fmt[o["task_id"]] = next(iter(o["test_suites"].values()))["kind"]  # stdin_stdout | assert
        is_lcb[o["task_id"]] = o["task_id"].startswith("LCB/")

    passes = {}
    answers_passed = {}
    for line in open(SWEEP):
        r = json.loads(line)
        passes[r["task_id"]] = r["n_passed"]
        answers_passed[r["task_id"]] = [a["passed"] for a in r["answers"]]
    n_fixed = 0
    for path in CORRECTIONS:
        if not Path(path).exists():
            raise SystemExit(f"missing corrections file {path}")
        for line in open(path):
            c = json.loads(line)
            if c["passed"] and not answers_passed[c["task_id"]][c["answer"]]:
                answers_passed[c["task_id"]][c["answer"]] = True
                passes[c["task_id"]] += 1
                n_fixed += 1

    def group(t: str) -> str:
        k = passes[t]
        return "mixed" if 0 < k < 4 else "always" if k == 4 else "never"

    test = set(json.loads(Path(TEST).read_text()))
    assert not test & set(passes), "a test task is in the sweep"

    # ---- validation: older LiveCodeBench, both formats, three groups ----
    val = []
    for f in ("stdin_stdout", "assert"):
        for g, n in VAL_PER_FORMAT.items():
            cands = sorted(t for t in passes if is_lcb[t] and fmt[t] == f and group(t) == g)
            if len(cands) < n:
                raise SystemExit(f"only {len(cands)} LCB {f} {g} tasks, need {n}")
            val += rng.sample(cands, n)
    val_set = set(val)

    # ---- train: 800 mixed + 200 never ----
    left = [t for t in sorted(passes) if t not in val_set]
    mixed_fn = [t for t in left if group(t) == "mixed" and fmt[t] == "assert"]
    mixed_lcb_io = [t for t in left if group(t) == "mixed" and fmt[t] == "stdin_stdout" and is_lcb[t]]
    mixed_dc_io = [t for t in left if group(t) == "mixed" and fmt[t] == "stdin_stdout" and not is_lcb[t]]
    n_mixed = N_STEPS * PER_STEP - N_NEVER
    take_dc = n_mixed - len(mixed_fn) - len(mixed_lcb_io)
    if take_dc < 0 or take_dc > len(mixed_dc_io):
        raise SystemExit(f"cannot fill {n_mixed} mixed tasks from {len(mixed_fn)} fn, "
                         f"{len(mixed_lcb_io)} LCB io, {len(mixed_dc_io)} DC io")
    mixed = mixed_fn + mixed_lcb_io + rng.sample(mixed_dc_io, take_dc)
    fn_share = len(mixed_fn) / n_mixed
    never_fn = [t for t in left if group(t) == "never" and fmt[t] == "assert"]
    never_io = [t for t in left if group(t) == "never" and fmt[t] == "stdin_stdout"]
    n_never_fn = round(N_NEVER * fn_share)
    never = rng.sample(never_fn, n_never_fn) + rng.sample(never_io, N_NEVER - n_never_fn)

    # ---- fixed order: batches of 8 with 2,2,1,2,1 never-solved tasks ----
    rng.shuffle(mixed)
    rng.shuffle(never)
    order = []
    for b in range(N_STEPS):
        k = NEVER_PATTERN[b % len(NEVER_PATTERN)]
        batch = [never.pop() for _ in range(k)] + [mixed.pop() for _ in range(PER_STEP - k)]
        rng.shuffle(batch)
        order += batch
    assert not mixed and not never and len(order) == len(set(order)) == N_STEPS * PER_STEP
    assert not set(order) & val_set and not set(order) & test

    Path("data/splits/gemma_val.json").write_text(json.dumps(sorted(val), indent=1) + "\n")
    Path("data/splits/gemma_train.json").write_text(json.dumps(order, indent=1) + "\n")

    def describe(ids) -> dict:
        return {"n": len(ids),
                "group": dict(Counter(group(t) for t in ids)),
                "format": dict(Counter(fmt[t] for t in ids)),
                "source": dict(Counter("LCB" if is_lcb[t] else "DeepCoder" for t in ids))}

    report = {"seed": SEED, "answers_corrected_by_regrade": n_fixed,
              "sweep_tasks": len(passes), "sweep_groups": dict(Counter(map(group, passes))),
              "val": describe(val), "train": describe(order),
              "never_pattern_per_batch": NEVER_PATTERN}
    Path("data/splits/gemma_splits_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
