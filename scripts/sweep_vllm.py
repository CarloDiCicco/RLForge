#!/usr/bin/env python3
"""Sweep: the untrained model's pass rate on candidate training tasks, any model.

Generalises scripts/sweep_run3.py (kept unchanged to reproduce run 3) to any
pinned model (thinking format, sampling and markers per model) and any pool and
order. Written 2026-12-05 for the Gemma 4 baseline.

For each task, in the order of --order, the untrained model writes --rounds
answers with the TRAINING sampling (thinking mode, the model card's setting,
32k cap). The answers are graded with the training grader and the task is
appended to --out the moment it is done (all answers, full text, verdicts).
Stop any time (Ctrl-C); rerunning resumes, skipping tasks already in the file.

"Usable" = the task's reference solution passed every test (--gold), or the
task needs no gold check (id prefix in --no-gold-prefix: LiveCodeBench, whose
tests are the benchmark's own and which has no reference solutions).
"Mixed" = usable and 1..rounds-1 answers pass: the tasks GRPO can learn from.
The sweep stops after the whole --order, or at --target mixed tasks (0 = no
target).

Grading: the standard grader (sandbox/base.py standard_grading_config),
--grade-workers answers at a time. The 5,374 tasks of data/gemma4_e2b_sweep.jsonl
were graded with the earlier rule (60 s of clock time per suite); quiet re-grades
of their timeouts are in data/gemma4_e2b_sweep_regrade.jsonl and runs/.

Usage:
  .venv/bin/python scripts/sweep_vllm.py --model google/gemma-4-E2B-it \
      --pool data/gemma_pool.jsonl --order data/splits/gemma_sweep_order.json \
      --out data/gemma4_e2b_sweep.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thinking_length_study_vllm import DEFAULT_TOP_K, PINNED  # noqa: E402

from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.models.thinking_format import format_for_model  # noqa: E402
from rlforge.prompt_template import build_prompt_for_task  # noqa: E402
from rlforge.sandbox.base import standard_grading_config  # noqa: E402
from rlforge.train.reward import VerifierReward  # noqa: E402


def load_done(path: Path) -> dict[str, int]:
    """task_id -> passes, from an existing output file (resume). Tolerates a cut last line."""
    done = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[r["task_id"]] = r["n_passed"]
    return done


async def main_async(args) -> None:
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    fmt = format_for_model(args.model)
    revision = args.revision or PINNED[args.model]
    sampling = dict(temperature=1.0, top_p=0.95, top_k=args.top_k or DEFAULT_TOP_K[fmt.name],
                    min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)

    tasks = {t.task_id: t for t in load_tasks(args.pool)}
    order = json.loads(Path(args.order).read_text())
    missing = [t for t in order if t not in tasks]
    if missing:
        sys.exit(f"{len(missing)} ids in --order are not in --pool, e.g. {missing[:3]}")
    test_ids = set(json.loads(Path(args.test_split).read_text()))
    if test_ids & set(order):
        sys.exit("a test task is in the sweep order")
    gold = set()
    if args.gold:
        for line in open(args.gold):
            o = json.loads(line)
            if o["status"] == "verified" and 0 < o["n_tests_probed"] == o["n_tests_passed"]:
                gold.add(o["task_id"])
    prefixes = tuple(p for p in args.no_gold_prefix.split(",") if p)

    def usable(t: str) -> bool:
        return t.startswith(prefixes) or t in gold

    out = Path(args.out)
    done = load_done(out)
    meta = {"model": args.model, "revision": revision, "thinking_format": fmt.name,
            "sampling": sampling, "rounds": args.rounds, "max_new_tokens": args.max_new_tokens,
            "pool": args.pool, "order": args.order, "seed": args.seed,
            "grading": {"workers": args.grade_workers,
                        "sandbox": standard_grading_config().model_dump(),
                        "sandbox_config_id": standard_grading_config().sandbox_config_id}}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    def counts() -> dict[str, int]:
        c = Counter()
        for t, k in done.items():
            c["unusable" if not usable(t) else "mixed" if 0 < k < args.rounds
              else "always_solved" if k == args.rounds else "never_solved"] += 1
        return dict(c)

    print(f"[sweep] {args.model} ({fmt.name}), sampling {sampling}; resume: {len(done)} "
          f"saved {counts()}", flush=True)

    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=args.model, revision=revision, seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_new_tokens + 2048))
    tok = engine.get_tokenizer()
    grader = VerifierReward(tasks, standard_grading_config())
    pool = ThreadPoolExecutor(max_workers=args.grade_workers)  # grading beside generation
    lock = asyncio.Lock()
    queue = [(i, t) for i, t in enumerate(order) if t not in done and usable(t)]
    stop = asyncio.Event()
    t_start = time.time()

    async def one_task(idx: int, tid: str) -> None:
        msgs = [{"role": "user", "content": build_prompt_for_task(tasks[tid])[0]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        # Seed per task (its position in the fixed order): reproducible. FINAL_ONLY:
        # one result holding all answers. Special-token markers (Gemma) kept in the text.
        params = SamplingParams(n=args.rounds, max_tokens=args.max_new_tokens,
                                seed=args.seed * 10**6 + idx,
                                output_kind=RequestOutputKind.FINAL_ONLY,
                                skip_special_tokens=not fmt.special_markers, **sampling)
        final = None
        async for o in engine.generate(prompt, params, request_id=uuid.uuid4().hex):
            final = o
        if final is None or len(final.outputs) != args.rounds:
            raise RuntimeError(f"{tid}: expected {args.rounds} answers")
        loop = asyncio.get_running_loop()
        outs = sorted(final.outputs, key=lambda c: c.index)
        splits = [fmt.split(c.text) for c in outs]
        grades = await asyncio.gather(*(
            loop.run_in_executor(pool, grader.grade, tid, ans) for _, ans, closed in splits if closed))
        grades = iter(grades)
        answers = []
        for c, (_, _, closed) in zip(outs, splits):
            g = next(grades) if closed else {"correctness": 0.0, "failure_type": "no_answer"}
            answers.append({"text": c.text, "completion_tokens": len(c.token_ids),
                            "hit_token_cap": c.finish_reason == "length", "closed_thinking": closed,
                            "passed": g["correctness"] == 1.0, "failure_type": g["failure_type"],
                            "timeout_kind": g.get("timeout_kind")})
        rec = {"task_id": tid, "order_index": idx, "n_passed": sum(a["passed"] for a in answers),
               "rounds": args.rounds, "answers": answers}
        async with lock:  # one line per task, written the moment it is graded
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            done[tid] = rec["n_passed"]
            c = counts()
            rate = len(done) / max(1e-9, (time.time() - t_start) / 3600)
            print(f"[sweep] {tid} {rec['n_passed']}/{args.rounds} | saved {len(done)} "
                  f"({rate:.0f}/h this session) | {c}", flush=True)
            if args.target and c.get("mixed", 0) >= args.target:
                stop.set()

    async def worker() -> None:
        while queue and not stop.is_set():
            idx, tid = queue.pop(0)
            await one_task(idx, tid)

    await asyncio.gather(*(worker() for _ in range(args.in_flight)))
    print(f"[sweep] finished: {counts()}", flush=True)
    engine.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=sorted(PINNED))
    ap.add_argument("--revision", default="", help="default: the pinned revision of --model")
    ap.add_argument("--top-k", type=int, default=0, help="default: the model card's value")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--order", required=True, help="JSON list of task ids, swept in this order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default="data/run3_gold.jsonl")
    ap.add_argument("--no-gold-prefix", default="LCB/",
                    help="comma-separated id prefixes that need no gold check")
    ap.add_argument("--test-split", default="data/splits/run3_test.json")
    ap.add_argument("--target", type=int, default=0, help="stop at this many mixed tasks (0 = never)")
    ap.add_argument("--rounds", type=int, default=4, help="answers per task")
    ap.add_argument("--in-flight", type=int, default=64, help="tasks generating at once")
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--grade-workers", type=int, default=8,
                    help="answers graded at once (<= the 10 fast cores)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
