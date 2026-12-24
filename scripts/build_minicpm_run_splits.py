"""Train and validation splits for the MiniCPM5-2B-Midtrain GRPO run (2026-12-15).

All labels come from the MiniCPM pool sweep (data/minicpm5_mid_sweep.jsonl: the
untrained model, 4 answers per task, training sampling, 32k cap). Never used:
the 444 test tasks and the weak-test tasks (data/splits/weak_tests.json).

Format: function (assert / LeetCode class) vs stdin/stdout, kept near the
test's 38% function in every part.

Validation, 100 tasks (data/splits/minicpm_run_val.json; group of each task in
minicpm_run_val_groups.json). Revised 2026-12-16 (user decision) from a first
150-task version with a 4th group (15 mixed with a cut answer): those long
tasks made one probe ~5 h. Cut-offs are tracked on the training answers instead.
  - 50 mixed (1-3 of 4 passed, no answer cut): where learning shows. Picked
    the same way as train, so it mirrors the training data.
  - 25 always solved (4/4): catches the model getting worse.
  - 25 never solved (0/4, no answer cut): catches new skills.
  No validation task had a cut answer in the sweep (user, 2026-12-16), so a
  probe is short and only measures correctness.
  38 of 100 function overall (19 + 9 + 10), and within each format in
  proportion to source x number of passes (1/2/3 of 4).

Train, 1,000 tasks (data/splits/minicpm_run_train.json), mixed & never cut,
not in val. ORDERED: 125 batches of 8, each 3 function + 5 stdin/stdout
(37.5% function), so every step sees the same mix. Within each format the
tasks are drawn in proportion to source x passes, then shuffled.

Fixed seed; deterministic for the same sweep file. Refuses to write if a group
is short (the sweep is still adding stdin/stdout tasks).

Usage (repo root):
    .venv/bin/python scripts/build_minicpm_run_splits.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SWEEP = Path("data/minicpm5_mid_sweep.jsonl")
POOL = Path("data/gemma_pool.jsonl")
TEST = Path("data/splits/run3_test.json")
WEAK = Path("data/splits/weak_tests.json")
OUT_TRAIN = Path("data/splits/minicpm_run_train.json")
OUT_VAL = Path("data/splits/minicpm_run_val.json")
OUT_VAL_GROUPS = Path("data/splits/minicpm_run_val_groups.json")
SEED = 20261215
FUNCTION_SOURCES = {"dc_taco_assert", "dc_primeintellect_assert", "livecodebench_leetcode"}
# group: (function, stdin/stdout)
VAL_GROUPS = {"mixed": (19, 31), "always": (9, 16), "never": (10, 15)}
N_BATCHES, FN_PER_BATCH, STDIO_PER_BATCH = 125, 3, 5


def read_sources() -> dict[str, str]:
    """task_id -> source, from the first characters of each pool line (no full parse)."""
    pat = re.compile(r'"task_id": "([^"]+)", "source": "([^"]+)"')
    out = {}
    with POOL.open() as f:
        for line in f:
            m = pat.search(line[:400])
            if m:
                out[m.group(1)] = m.group(2)
    return out


def group_of(r: dict) -> str | None:
    cut = [a["hit_token_cap"] for a in r["answers"]]
    k, n = r["n_passed"], len(r["answers"])
    if 0 < k < n:
        return "mixed_cut" if any(cut) else "mixed"
    if k == n:
        return "always"
    return "never" if not any(cut) else None  # no cut answer at all (user, 2026-12-16)


def stratified(rows: list[dict], n: int, rng: random.Random, source: dict) -> list[dict]:
    """n rows in proportion to source x passes (largest remainder), random within each stratum."""
    strata = defaultdict(list)
    for r in rows:
        strata[(source[r["task_id"]], r["n_passed"])].append(r)
    keys = sorted(strata)
    if n > len(rows):
        raise ValueError(f"need {n}, have {len(rows)}")
    exact = {k: n * len(strata[k]) / len(rows) for k in keys}
    take = {k: int(exact[k]) for k in keys}
    for k in sorted(keys, key=lambda k: exact[k] - take[k], reverse=True)[: n - sum(take.values())]:
        take[k] += 1
    out = []
    for k in keys:
        out += rng.sample(sorted(strata[k], key=lambda r: r["task_id"]), take[k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report counts, write nothing")
    args = ap.parse_args()
    rng = random.Random(SEED)

    source = read_sources()
    test = set(json.loads(TEST.read_text()))
    weak = set(json.loads(WEAK.read_text())["task_ids"])
    rows = []
    for line in SWEEP.open():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # last line may be mid-write
            continue
    rows = [r for r in rows if r["task_id"] not in test and r["task_id"] not in weak]
    assert all(r["task_id"] in source for r in rows)

    by = defaultdict(list)  # (group, is_function) -> rows
    for r in rows:
        g = group_of(r)
        if g:
            by[(g, source[r["task_id"]] in FUNCTION_SOURCES)].append(r)

    need = {(g, True): f for g, (f, s) in VAL_GROUPS.items()} | {(g, False): s for g, (f, s) in VAL_GROUPS.items()}
    need[("mixed", True)] += N_BATCHES * FN_PER_BATCH
    need[("mixed", False)] += N_BATCHES * STDIO_PER_BATCH
    short = {f"{g} {'function' if fn else 'stdio'}": (len(by[(g, fn)]), n)
             for (g, fn), n in need.items() if len(by[(g, fn)]) < n}
    print(f"{len(rows)} swept tasks (test & weak removed); available vs needed:")
    for (g, fn), n in sorted(need.items()):
        print(f"  {g:9s} {'function' if fn else 'stdio':8s} {len(by[(g, fn)]):5d} / {n}")
    if short:
        print(f"SHORT: {short} -> nothing written")
        raise SystemExit(1)

    val, val_groups = [], {}
    for g, (nf, ns) in VAL_GROUPS.items():
        for fn, n in ((True, nf), (False, ns)):
            pick = stratified(by[(g, fn)], n, rng, source)
            val += [r["task_id"] for r in pick]
            val_groups.update({r["task_id"]: g for r in pick})
    val_set = set(val)

    def train_part(fn: bool, n: int) -> list[str]:
        pool = [r for r in by[("mixed", fn)] if r["task_id"] not in val_set]
        ids = [r["task_id"] for r in stratified(pool, n, rng, source)]
        rng.shuffle(ids)
        return ids

    fns = train_part(True, N_BATCHES * FN_PER_BATCH)
    sds = train_part(False, N_BATCHES * STDIO_PER_BATCH)
    train = []
    for b in range(N_BATCHES):
        batch = fns[b * FN_PER_BATCH:(b + 1) * FN_PER_BATCH] + sds[b * STDIO_PER_BATCH:(b + 1) * STDIO_PER_BATCH]
        rng.shuffle(batch)
        train += batch

    assert len(set(train)) == len(train) == N_BATCHES * (FN_PER_BATCH + STDIO_PER_BATCH)
    assert len(val_set) == len(val) == sum(f + s for f, s in VAL_GROUPS.values())
    assert not (set(train) & val_set) and not ((set(train) | val_set) & (test | weak))

    for name, ids in (("train", train), ("val", val)):
        print(f"{name}: {len(ids)} {dict(sorted(Counter(source[t] for t in ids).items()))}")
    print(f"val groups: {dict(Counter(val_groups.values()))}")
    if args.dry_run:
        return
    OUT_TRAIN.write_text(json.dumps(train, indent=1) + "\n")
    OUT_VAL.write_text(json.dumps(val, indent=1) + "\n")
    OUT_VAL_GROUPS.write_text(json.dumps(val_groups, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT_TRAIN}, {OUT_VAL}, {OUT_VAL_GROUPS}")


if __name__ == "__main__":
    main()
