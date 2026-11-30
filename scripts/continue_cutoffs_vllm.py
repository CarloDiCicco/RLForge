"""Continue the cut-off answers of a finished eval up to a larger token cap.

Question it answers: would the answers cut off at 32k have been solved with the
81,920 tokens Qwen suggests for programming competitions?

Why continue instead of generating new answers: the cap does not change how
tokens are sampled before it is reached. An answer that finished within 32k is
already a valid answer under an 81k cap, and a cut-off one only needs its
missing part. Sampling NEW answers for the cut-off tasks only would give the
failures a second try but not the successes, which inflates the score.

How: prompt + saved text go back to the same model as token ids, with the same
sampling settings (read from the source run's meta.json). The sampling has no
presence/repetition penalty, so the next token depends only on those tokens;
other settings are refused.

Limit: the source run saved text, not token ids. The text is tokenized again,
which gives the same text but not always the same tokens. `retokenized_diff`
records the difference in token COUNT (0 does not prove the tokens are equal).
Random seeds are new, so this is a fresh sample of the rest of each answer. New
token ids are saved here. Token counts use the source run's original count.

Output folder (runs/eval/<time>-continue-cutoffs-<tag>/):
- continuations.jsonl: each continuation, saved as soon as it finishes;
- answers.jsonl: ALL source answers (finished ones unchanged, cut-off ones
  replaced by their longer version), same format as the source run;
- summary.json, meta.json.
After a crash, run the same command with --resume <folder>: finished
continuations are kept, unfinished ones start again from the source cap.

    .venv/bin/python scripts/continue_cutoffs_vllm.py \
        --source runs/eval/<finished eval folder> --tag base-81k
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thinking_length_study_vllm import repeated_share, split_thinking  # noqa: E402

CURVE_CAPS = [8192, 16384, 24576, 32768, 40960, 49152, 65536, 81920]
# Far from the source run's seeds (1234 + 1000 * round + task index), so a
# continuation never reuses the random stream that produced its first part.
SEED = 10_000_000


def key(rec: dict) -> tuple[int, str]:
    """One answer = one (round, task)."""
    return rec["round"], rec["task_id"]


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, tolerating only an unfinished LAST line (a crash while
    writing). A bad line anywhere else is real corruption and raises."""
    lines = path.read_text().split("\n")
    rows = []
    for i, line in enumerate(lines):
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:  # a complete line always ends with a newline
                raise
    return rows


def check_source(records: list[dict], meta: dict) -> None:
    """Refuse a source run that is incomplete or cannot be continued exactly."""
    expected = meta["n_tasks"] * meta["args"]["rounds"]
    if len(records) != expected or len({key(r) for r in records}) != expected:
        raise ValueError(f"source has {len(records)} answers, expected {expected} different ones")
    s = meta["sampling"]
    if s["presence_penalty"] != 0 or s["repetition_penalty"] != 1:
        # Penalties count the generated tokens only; here the first part would
        # become prompt, so they would act differently.
        raise ValueError("continuation is only exact without penalties")
    cap = meta["args"]["max_new_tokens"]
    if any(r["hit_token_cap"] and r["completion_tokens"] != cap for r in records):
        raise ValueError("a cut-off answer does not have exactly the source cap's tokens")


def extend_record(src: dict, cont: dict) -> dict:
    """The answer under the larger cap, not graded yet."""
    text = src["text"] + cont["new_text"]
    return {**src, "text": text,
            "completion_tokens": src["completion_tokens"] + len(cont["new_token_ids"]),
            "hit_token_cap": cont["finish_reason"] == "length",
            "closed_thinking": split_thinking(text)[2],
            "repeated": round(repeated_share(text), 4),
            "continued": True, "retokenized_diff": cont["retokenized_diff"]}


def summarize(records: list[dict], source: list[dict], cap: int) -> dict:
    """Scores at the new cap, next to the source run's scores."""
    n = len(records)
    cont = [r for r in records if r["continued"]]
    fin = [r for r in cont if not r["hit_token_cap"]]
    curve = []
    for c in [c for c in CURVE_CAPS if c <= cap]:
        within = [r for r in records if not r["hit_token_cap"] and r["completion_tokens"] <= c]
        curve.append({"cap": c, "pass_rate": sum(r["passed"] for r in within) / n,
                      "finished": len(within) / n})
    return {
        "answers": n,
        "pass_rate_source": sum(r["passed"] for r in source) / n,
        "pass_rate": sum(r["passed"] for r in records) / n,
        "cut_off_source": sum(r["hit_token_cap"] for r in source) / n,
        "cut_off": sum(r["hit_token_cap"] for r in records) / n,
        "mean_tokens": sum(r["completion_tokens"] for r in records) / n,
        "continued": len(cont),
        "continued_finished": len(fin),
        "continued_passed": sum(r["passed"] for r in cont),
        "continued_still_cut_off": len(cont) - len(fin),
        "continued_still_cut_off_looping": sum(r["repeated"] > 0.2 for r in cont if r["hit_token_cap"]),
        "continued_failures": dict(Counter(r["failure_type"] for r in cont if not r["passed"])),
        "curve": curve,
    }


def resolve_model(meta: dict) -> tuple[str, str | None]:
    """The exact model of the source run: pinned base, or its merged copy."""
    if not meta["args"].get("adapter"):
        return "Qwen/Qwen3.5-4B", meta["args"]["revision"]
    adapter = Path(meta["args"]["adapter"]).resolve()
    merged = Path(meta["args"]["merged_dir"]) / f"{adapter.parent.name}__{adapter.name}"
    # Same adapter, base and scale as recorded by the source run, or stop.
    if json.loads((merged / "merge_info.json").read_text()) != meta["merge"]:
        sys.exit(f"{merged} is not the merged model the source run used")
    return str(merged), None


def prepare_requests(todo: list[dict], prompts: dict[str, str], tok, max_total: int,
                     max_model_len: int) -> list[dict]:
    """Token ids to continue from, checked one by one before any long GPU work."""
    special = set(tok.all_special_ids)
    reqs = []
    for r in todo:
        # As text first, then ids: the same two steps as a chat request.
        chat = tok.apply_chat_template([{"role": "user", "content": prompts[r["task_id"]]}],
                                       add_generation_prompt=True, enable_thinking=True, tokenize=False)
        prompt_ids = tok(chat, add_special_tokens=False)["input_ids"]
        # split_special_tokens: the saved text has no special tokens, so something
        # like "<|im_end|>" in it was written as plain characters.
        text_ids = tok(r["text"], add_special_tokens=False, split_special_tokens=True)["input_ids"]
        if special & set(text_ids):
            sys.exit(f"special token inside the saved text of {key(r)}")
        if tok.decode(text_ids, clean_up_tokenization_spaces=False) != r["text"]:
            sys.exit(f"saved text of {key(r)} does not survive tokenization")
        # The budget uses the ORIGINAL count, so every answer has the same total cap.
        new = max_total - r["completion_tokens"]
        if new <= 0 or len(prompt_ids) + len(text_ids) + new > max_model_len:
            sys.exit(f"{key(r)} does not fit: {len(prompt_ids)} + {len(text_ids)} + {new}")
        reqs.append({"rec": r, "prompt_ids": prompt_ids, "text_ids": text_ids, "max_tokens": new})
    return reqs


def generate(llm, reqs: list[dict], sampling: dict, task_index: dict[str, int], path: Path) -> None:
    """Run all requests and save each one as soon as it finishes.

    llm.generate() returns only when every request is done, so a crash would lose
    everything. This is the same engine loop, with a save after each answer."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    pending = {}
    for i, q in enumerate(reqs):
        r = q["rec"]
        params = SamplingParams(max_tokens=q["max_tokens"],
                                seed=SEED + 1000 * r["round"] + task_index[r["task_id"]],
                                output_kind=RequestOutputKind.FINAL_ONLY, **sampling)
        pending[str(i)] = q
        engine.add_request(str(i), {"prompt_token_ids": q["prompt_ids"] + q["text_ids"]}, params)

    t0, done, tokens = time.time(), 0, 0
    with open(path, "a") as f:
        while engine.has_unfinished_requests():
            for o in engine.step():
                if not o.finished:
                    continue
                q, c = pending.pop(o.request_id), o.outputs[0]
                if c.finish_reason not in ("stop", "length"):
                    sys.exit(f"unexpected finish reason {c.finish_reason!r} for {key(q['rec'])}")
                if c.finish_reason == "length" and len(c.token_ids) != q["max_tokens"]:
                    sys.exit(f"{key(q['rec'])} stopped before its token budget")
                r = q["rec"]
                f.write(json.dumps({
                    "round": r["round"], "task_id": r["task_id"], "finish_reason": c.finish_reason,
                    "retokenized_diff": len(q["text_ids"]) - r["completion_tokens"],
                    "new_text": c.text, "new_token_ids": list(c.token_ids)}) + "\n")
                f.flush()
                os.fsync(f.fileno())
                done += 1
                tokens += len(c.token_ids)
                mins = (time.time() - t0) / 60
                # tok/s counts finished answers only, so it starts too low.
                print(f"[continue] {done}/{len(reqs)} done  {key(r)}  +{len(c.token_ids)} tokens  "
                      f"{c.finish_reason}  elapsed {mins:.0f}m  {tokens / (60 * mins):.0f} tok/s",
                      flush=True)
    if pending:
        sys.exit(f"{len(pending)} requests never finished; run again with --resume")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="finished eval folder to continue")
    ap.add_argument("--max-total-tokens", type=int, default=81920, help="new cap, source tokens included")
    ap.add_argument("--max-model-len", type=int, default=83968,
                    help="prompt + answer limit; kept at the full size in smoke tests")
    ap.add_argument("--max-num-seqs", type=int, default=28,
                    help="answers generated at once; too many at 81k overflow the KV cache, "
                         "and vLLM then has to recompute some of them")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: continue only N cut-off answers and score only those")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", default="", help="output folder of an interrupted run")
    args = ap.parse_args()

    # vLLM needs `ninja` from this environment's bin/ (see thinking_length_study_vllm.py).
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

    from rlforge.adapters.task_loader import load_tasks
    from rlforge.prompt_template import build_prompt_for_task
    from rlforge.sandbox.base import SandboxConfig
    from rlforge.train.reward import VerifierReward

    src_dir = Path(args.source)
    src_meta = json.loads((src_dir / "meta.json").read_text())
    source = load_jsonl(src_dir / "answers.jsonl")
    check_source(source, src_meta)
    model, revision = resolve_model(src_meta)
    sampling = src_meta["sampling"]

    cut = sorted((r for r in source if r["hit_token_cap"]), key=key)
    # Fixed random order: a smoke test sees a mix of tasks, not the first few.
    random.Random(0).shuffle(cut)
    if args.limit:
        cut = cut[: args.limit]
        source = list(cut)  # a smoke test scores only these, never the full test set

    task_index = {t: i for i, t in enumerate(sorted(json.load(open(src_meta["args"]["split"]))))}
    tasks = {t.task_id: t for t in load_tasks(src_meta["args"]["tasks_file"]) if t.task_id in task_index}
    prompts = {}
    for r in cut:
        prompt, template = build_prompt_for_task(tasks[r["task_id"]])
        if template != r["prompt_template_id"]:
            sys.exit(f"{r['task_id']}: prompt template is now {template}, was {r['prompt_template_id']}")
        prompts[r["task_id"]] = prompt

    import torch
    import vllm
    config = {"source": str(src_dir.resolve()), "max_total_tokens": args.max_total_tokens,
              "max_model_len": args.max_model_len, "limit": args.limit, "seed": SEED,
              "model": model, "revision": revision, "sampling": sampling}
    if args.resume:
        out = Path(args.resume)
        # A resumed run must produce the same experiment, so its settings must match.
        if json.loads((out / "meta.json").read_text())["config"] != config:
            sys.exit("--resume: settings differ from the interrupted run")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = Path("runs/eval") / f"{stamp}-continue-cutoffs{('-' + args.tag) if args.tag else ''}"
        out.mkdir(parents=True, exist_ok=False)
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"],
                                    capture_output=True, text=True).stdout.strip())
        (out / "meta.json").write_text(json.dumps(
            {"config": config, "args": vars(args), "source_meta": src_meta, "git_commit": git,
             "git_dirty": dirty, "vllm": vllm.__version__, "torch": torch.__version__,
             "started_at": stamp}, indent=2))
        # The script may not be committed yet: keep the exact code with its results.
        (out / Path(__file__).name).write_text(Path(__file__).read_text())

    cont_path = out / "continuations.jsonl"
    conts = load_jsonl(cont_path) if cont_path.exists() else []
    if conts:  # drop an unfinished last line; atomic, so a crash here loses nothing
        tmp = cont_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(c) + "\n" for c in conts))
        tmp.replace(cont_path)
    elif cont_path.exists():
        cont_path.unlink()
    have = {key(c) for c in conts}
    todo = [r for r in cut if key(r) not in have]
    print(f"[continue] model {model}\n[continue] {len(cut)} cut-off answers, {len(have)} already done, "
          f"{len(todo)} to do, cap {args.max_total_tokens} -> {out}", flush=True)

    if todo:
        from vllm import LLM, SamplingParams
        llm = LLM(model, revision=revision, seed=src_meta["args"]["seed"],
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs)
        reqs = prepare_requests(todo, prompts, llm.get_tokenizer(), args.max_total_tokens,
                                args.max_model_len)
        # Our prompt ids must equal the ones llm.chat() builds (the source run
        # used llm.chat()), otherwise the model would continue from another prompt.
        by_task = {q["rec"]["task_id"]: q["prompt_ids"] for q in reqs}
        outs = llm.chat([[{"role": "user", "content": prompts[t]}] for t in by_task],
                        SamplingParams(max_tokens=1), use_tqdm=False,
                        chat_template_kwargs={"enable_thinking": True})
        for t, o in zip(by_task, outs):
            if list(o.prompt_token_ids) != by_task[t]:
                sys.exit(f"{t}: prompt tokens differ from llm.chat()")
        print(f"[continue] {len(by_task)} prompts identical to llm.chat(); token count after "
              f"retokenizing differs for {sum(len(q['text_ids']) != q['rec']['completion_tokens'] for q in reqs)}"
              f"/{len(reqs)} answers", flush=True)
        generate(llm, reqs, sampling, task_index, cont_path)

    # Grading comes after all generations are on disk: if it fails, --resume
    # grades again without generating anything.
    by_key = {key(c): c for c in load_jsonl(cont_path)}
    if set(by_key) != {key(r) for r in cut}:
        sys.exit("continuations do not match the cut-off answers")
    grader = VerifierReward(tasks, SandboxConfig(backend="bwrap", timeout_s=60.0, cpu_s=60, mem_mb=8192),
                            allow_legacy=True)  # same grader settings as the source run
    tok = None
    records = []
    for r in source:
        if key(r) not in by_key:
            records.append({**r, "continued": False})
            continue
        rec = extend_record(r, by_key[key(r)])
        _, answer, closed = split_thinking(rec["text"])
        if closed:
            if tok is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(model, revision=revision)
            g = grader.grade(rec["task_id"], answer)
            rec.update(passed=g["correctness"] == 1.0, failure_type=g["failure_type"],
                       answer_tokens=len(tok.encode(answer, add_special_tokens=False)))
        else:
            rec.update(passed=False, failure_type="no_answer", answer_tokens=0)
        records.append(rec)
    with open(out / "answers.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = summarize(records, source, args.max_total_tokens)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
