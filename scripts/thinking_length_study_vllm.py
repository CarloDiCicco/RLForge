"""Thinking-mode length study on vLLM: same study as thinking_length_study.py,
generated with vLLM instead of Hugging Face generate().

Why a second version: HF generate() runs a batch in lockstep (a finished answer
keeps its slot until the longest one ends) and slows down as answers grow, so a
32k thinking study takes most of a day. vLLM gives a freed slot to the next
answer immediately and keeps per-token cost flat, which is the same speed-up it
would bring to GRPO rollouts and to thinking-mode evaluation — so this run also
measures that speed on this machine.

What is the same as the HF version (so the two are comparable):
- model and pinned revision, the training prompt (build_prompt_for_task), chat
  template with enable_thinking=True, no system prompt;
- sampling: temperature 0.6, top_p 0.95, top_k 20, min_p 0, no penalties;
- grading: only the text after the end of thinking (Qwen "</think>", Gemma 4
  "<channel|>"; models/thinking_format.py); unfinished thinking = no answer;
- record format and summary (pass rate, cut-off share, lengths, cap curve).

What is new: EVERY answer's text is saved, including cut-off ones, plus a
`repeated` score (share of 30-word windows seen earlier in the same answer), so
long-but-real reasoning can be told apart from loops.

Runs in the project environment (.venv: torch 2.13 + vLLM 0.31):
    .venv/bin/python scripts/thinking_length_study_vllm.py \
        --rounds 4 --max-new-tokens 32768
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlforge.adapters.task_loader import load_tasks  # noqa: E402
from rlforge.models.thinking_format import QWEN, ThinkingFormat, format_for_model  # noqa: E402
from rlforge.prompt_template import build_prompt_for_task, check_prompt_templates  # noqa: E402
from rlforge.sandbox.base import SandboxConfig, standard_grading_config  # noqa: E402
from rlforge.train.reward import VerifierReward  # noqa: E402

THINK_END = QWEN.end  # Qwen only; other families go through ThinkingFormat

# Pinned revision per model (the default for --revision), so an eval can never
# silently load whatever the hub repo holds today.
PINNED = {
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "google/gemma-4-E2B-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "google/gemma-4-E4B-it": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    # Base (pre-trained only) checkpoint of E2B-it; no chat template. Only
    # sweep_vllm.py supports it so far (--prompt-style plain or chat-from-it).
    "google/gemma-4-E2B": "433813a669639fd7eaa83155828e9000ed357d53",
    # More base checkpoints for the base-model screen (2026-12-09).
    "google/gemma-4-E4B": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
    "Qwen/Qwen3.5-2B-Base": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "Qwen/Qwen3.5-4B-Base": "1001bb4d826a52d1f399e183466143f4da7b741b",
    # Second screen: MiniCPM5 2B pre-training-only and mid-training (before SFT)
    # checkpoints, and two fully open bases (OLMo 3 7B, SmolLM3 3B).
    "openbmb/MiniCPM5-2B-Base": "e09861095569642c3cf632d80e3200ee1d30b547",
    "openbmb/MiniCPM5-2B-Midtrain": "cceb0a157ba55ad5feb380dab1ce1909a76abf68",
    # SFT checkpoint (before the vendor's RL): the classic RL starting point.
    "openbmb/MiniCPM5-2B-SFT": "9db063584f59cda95a5bef6bb7a4b4eda1ebd33e",
    "allenai/Olmo-3-1025-7B": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
    "HuggingFaceTB/SmolLM3-3B-Base": "d78a42f79198603e614095753484a04c10c2b940",
}
# Model-card top_k for thinking mode (top_p 0.95 for both families). plain_think
# is only used by the Gemma 4 base so far, hence Gemma's 64.
DEFAULT_TOP_K = {"qwen_think": 20, "gemma4_channel": 64, "plain_think": 64, "no_tags": 64}
CURVE_CAPS = [2048, 4096, 6144, 8192, 12288, 16384, 24576, 32768]


def split_thinking(text: str, fmt: ThinkingFormat = QWEN) -> tuple[str, str, bool]:
    """Return (reasoning, answer, closed). closed=False: no answer was produced."""
    return fmt.split(text)


def repeated_share(text: str, n: int = 30, stride: int = 10) -> float:
    """Share of n-word windows that already appeared earlier in the text.
    ~0 for normal reasoning; high when the model loops on the same passage."""
    words = text.split()
    grams = [" ".join(words[i:i + n]) for i in range(0, max(0, len(words) - n), stride)]
    seen: set[str] = set()
    dup = 0
    for g in grams:
        dup += g in seen
        seen.add(g)
    return dup / max(1, len(grams))


def curve(records: list[dict], max_cap: int) -> list[dict]:
    """Pass rate and finished share at each cap, from one long run: an answer that
    finished within C tokens would have been identical under a cap of C."""
    n = len(records)
    rows = []
    for cap in [c for c in CURVE_CAPS if c <= max_cap]:
        within = [r for r in records if not r["hit_token_cap"] and r["completion_tokens"] <= cap]
        rows.append({"cap": cap, "pass_rate": sum(r["passed"] for r in within) / n,
                     "finished": len(within) / n})
    return rows


def merge_adapter(adapter: Path, base_dir: Path, out_dir: Path) -> dict:
    """Fold a LoRA adapter into the base weights: W += (alpha / r) * B @ A.

    Why merge instead of vLLM's LoRA support: the adapter also covers the
    linear-attention projections (in_proj_qkv/z/a/b, out_proj), which vLLM's LoRA
    path may not handle for Qwen3.5. A merged copy is a plain checkpoint, so vLLM
    loads it exactly like the untrained model. The sum is done in float32 and
    stored back in the base dtype (bf16), as PEFT's merge does.
    Every adapter weight must find its base weight, or the merge is refused.
    """
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        sys.exit("merge_adapter handles plain LoRA only")
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = {}
    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            lora[k] = f.get_tensor(k)
    pairs = {}  # base weight name -> (A, B)
    for k in lora:
        if k.endswith(".lora_A.weight"):
            name = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
            pairs[name] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])
    if 2 * len(pairs) != len(lora):
        sys.exit(f"adapter has {len(lora)} tensors, expected 2 per module ({len(pairs)} modules)")

    out_dir.mkdir(parents=True, exist_ok=False)
    # Sharded checkpoints list their files in an index; Gemma 4 ships one file.
    index_path = base_dir / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
              if index_path.exists() else ["model.safetensors"])
    done = set()
    for shard in shards:
        tensors = {}
        with safe_open(str(base_dir / shard), "pt") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if k in pairs:
                    a, b = pairs[k]
                    w = (w.float() + scale * (b.float() @ a.float())).to(w.dtype)
                    done.add(k)
                tensors[k] = w.contiguous()
        save_file(tensors, str(out_dir / shard), metadata={"format": "pt"})
    if done != set(pairs):
        shutil.rmtree(out_dir)
        sys.exit(f"{len(set(pairs) - done)} adapter modules have no base weight, e.g. "
                 f"{sorted(set(pairs) - done)[:3]}")
    for p in base_dir.iterdir():  # config, index, tokenizer, chat template, ...
        if not p.name.endswith(".safetensors") and p.is_file():
            shutil.copy(p, out_dir / p.name)
    info = {"adapter": str(adapter), "base": str(base_dir), "modules_merged": len(done),
            "scale": scale}
    (out_dir / "merge_info.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks-file", default="data/livecodebench_leetcode.jsonl")
    ap.add_argument("--split", default="data/splits/lcb_leetcode_v2_val.json")
    ap.add_argument("--rounds", type=int, default=4, help="answers per task")
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", choices=sorted(PINNED))
    ap.add_argument("--revision", default="", help="default: the pinned revision of --model")
    ap.add_argument("--top-k", type=int, default=0,
                    help="default: the model card's value (Qwen 20, Gemma 4 64)")
    # Sampling knobs, to compare settings against looping. Defaults = Qwen's
    # thinking-mode "precise coding" row; the "general" row is temperature 1.0,
    # presence_penalty 1.5 (model card: 0-2 reduces endless repetitions).
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    # The cap must be chosen WITHOUT the test set, so the test split is refused
    # unless asked for explicitly: only for the one-time untrained baseline score
    # on test, with settings and cap already fixed on validation.
    ap.add_argument("--allow-test", action="store_true",
                    help="allow the test split (baseline score only, never for choosing settings)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (quick tests)")
    ap.add_argument("--tag", default="", help="suffix for the output folder name")
    ap.add_argument("--prompt-templates", default="",
                    help="comma-separated prompt template ids this eval may use, e.g. "
                         "stdio_instruct_v1,generic_instruct_v1; stops if a task needs another. "
                         "Empty = no check. Counts are saved in meta.json either way.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5,
                    help="share of the 121 GB unified memory vLLM may reserve")
    ap.add_argument("--adapter", default="",
                    help="LoRA adapter folder of a trained run; merged into the base weights "
                         "(cached under --merged-dir) and evaluated instead of the untrained model")
    ap.add_argument("--merged-dir", default=str(Path.home() / "data/cache/merged"))
    # Grading (2026-12-05). Before: one answer at a time; one 60 s timeout
    # blocked everything behind it (Gemma round 1: 26 min generating, 72 min
    # grading). Graded in parallel on any core, 1-5 of 444 verdicts changed: this
    # CPU has 10 fast + 10 slow cores, and code on a slow core or waiting for a
    # core crossed the 60 s limit. Then (2026-12-05): graded code pinned to the
    # fast cores, 8 answers at a time. Since 2026-12-06 the time rule is
    # LiveCodeBench's official one (6 s per test case; sandbox/base.py
    # standard_grading_config). --legacy-grading = sequential, any core, 60 s per suite.
    ap.add_argument("--grade-workers", type=int, default=8,
                    help="answers graded in parallel (<= the 10 fast cores)")
    ap.add_argument("--legacy-grading", action="store_true",
                    help="sequential, any core (exactly how runs before 2026-12-05 were graded)")
    args = ap.parse_args()
    args.revision = args.revision or PINNED[args.model]
    fmt = format_for_model(args.model)
    args.top_k = args.top_k or DEFAULT_TOP_K[fmt.name]

    # vLLM compiles some GPU code on first use with `ninja`, which lives in this
    # environment's bin/ folder. Started by full path (no `activate`), that folder
    # is not on PATH and start-up fails with "No such file: ninja"; add it here.
    import os
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    from vllm import LLM, SamplingParams  # imported late: only the vLLM env has it

    split_ids = json.load(open(args.split))
    if "test" in Path(args.split).name and not args.allow_test:
        sys.exit("refusing to run on the test split: the cap must be chosen without it")
    tasks = {t.task_id: t for t in load_tasks(args.tasks_file) if t.task_id in set(split_ids)}
    ids = sorted(tasks)[: args.limit or None]

    # Prompts are built here, before any GPU work, so a format the eval was not
    # meant to include stops it at once (see --prompt-templates).
    built = {tid: build_prompt_for_task(tasks[tid]) for tid in ids}
    template_counts = dict(Counter(tpl for _, tpl in built.values()))
    declared = [t for t in args.prompt_templates.split(",") if t] or None
    if declared is not None:
        check_prompt_templates(template_counts, declared)
    print(f"[length-study-vllm] prompt templates: {template_counts}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path("runs/eval") / f"{stamp}-thinking-length-study-vllm{('-' + args.tag) if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=False)
    import torch
    import vllm
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"],
                                capture_output=True, text=True).stdout.strip())
    sampling = {"temperature": args.temperature, "top_p": 0.95, "top_k": args.top_k, "min_p": 0.0,
                "presence_penalty": args.presence_penalty, "repetition_penalty": 1.0}
    meta = {"args": vars(args), "sampling": sampling, "enable_thinking": True, "engine": "vllm",
            "thinking_format": fmt.name,
            "vllm": vllm.__version__, "torch": torch.__version__, "n_tasks": len(ids),
            "git_commit": git, "git_dirty": dirty, "started_at": stamp,
            "prompt_templates": {"declared": declared, "counts": template_counts}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[length-study-vllm] {len(ids)} tasks x {args.rounds} rounds, cap {args.max_new_tokens}, -> {out}",
          flush=True)

    model, revision = args.model, args.revision
    if args.adapter:
        from huggingface_hub import snapshot_download
        adapter = Path(args.adapter).resolve()
        base_dir = Path(snapshot_download(args.model, revision=args.revision))
        # one cached merge per adapter folder: <run>__<checkpoint>
        merged = Path(args.merged_dir) / f"{adapter.parent.name}__{adapter.name}"
        if not (merged / "merge_info.json").exists():
            print(f"[length-study-vllm] merging {adapter} -> {merged}", flush=True)
            merge_adapter(adapter, base_dir, merged)
        meta["merge"] = json.loads((merged / "merge_info.json").read_text())
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        model, revision = str(merged), None
    llm = LLM(model, revision=revision, seed=args.seed,
              gpu_memory_utilization=args.gpu_memory_utilization,
              # prompt (<1k tokens) + the full answer must fit in one sequence
              max_model_len=args.max_new_tokens + 2048)
    # allow_legacy: evaluation only (5 HumanEval+ suites cannot be split; see verify/runner.py)
    # Default: the standard grader (LiveCodeBench time rule, fast cores;
    # sandbox/base.py). Legacy: the pre-2026-12-05 grader.
    sandbox = (SandboxConfig(backend="bwrap", timeout_s=60.0, cpu_s=60, mem_mb=8192)
               if args.legacy_grading else standard_grading_config())
    if args.legacy_grading:
        args.grade_workers = 1
    from rlforge.verify.runner import GRADER_VERSION
    meta["grading"] = {"grader_version": "g1" if args.legacy_grading else GRADER_VERSION,
                       "sandbox": sandbox.model_dump(), "sandbox_config_id": sandbox.sandbox_config_id,
                       "workers": args.grade_workers}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    grader = VerifierReward(tasks, sandbox, allow_legacy=True)
    tok = llm.get_tokenizer()

    messages = [[{"role": "user", "content": built[tid][0]}] for tid in ids]
    records = []
    gen_s = 0.0
    # One vLLM call per round, saved right after it: a crash loses at most the
    # round in progress. (One call for all rounds would be slightly faster, but
    # would lose everything on a crash.)
    for rnd in range(args.rounds):
        # Own seed per answer so rounds are different samples, and reproducible.
        # Markers that are special tokens (Gemma 4) are deleted by vLLM's default
        # decode; keep them in the text so the split can find them.
        params = [SamplingParams(max_tokens=args.max_new_tokens, seed=args.seed + 1000 * rnd + i,
                                 skip_special_tokens=not fmt.special_markers, **sampling)
                  for i in range(len(ids))]
        t0 = time.time()
        outputs = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": True}, use_tqdm=True)
        gen_s += time.time() - t0
        rows = grade_round(rnd, ids, outputs, tasks, tok, grader, fmt, args.grade_workers)
        for r in rows:  # which prompt format produced this answer
            r["prompt_template_id"] = built[r["task_id"]][1]
        with open(out / "answers.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        records += rows
        print(f"[length-study-vllm] round {rnd + 1}/{args.rounds}: "
              f"{sum(r['passed'] for r in rows)}/{len(rows)} passed, "
              f"{sum(r['hit_token_cap'] for r in rows)} cut off, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

    write_summary(records, gen_s, args, out)


def grade_round(rnd, ids, outputs, tasks, tok, grader, fmt: ThinkingFormat = QWEN,
                workers: int = 1) -> list[dict]:
    """Grade one round: only the text after the end of thinking counts as the answer.

    Answers are graded `workers` at a time; rows come back in task order either way.
    """
    from concurrent.futures import ThreadPoolExecutor

    def one(pair):
        return _grade_one(rnd, pair[0], pair[1], tasks, tok, grader, fmt)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(one, zip(ids, outputs)))


def _grade_one(rnd, tid, o, tasks, tok, grader, fmt: ThinkingFormat) -> dict:
    """Record for one answer (the body of the former sequential loop)."""
    c = o.outputs[0]
    text = c.text
    reasoning, answer, closed = split_thinking(text, fmt)
    rec = {"round": rnd, "task_id": tid, "difficulty": tasks[tid].metadata.get("difficulty"),
           "completion_tokens": len(c.token_ids), "hit_token_cap": c.finish_reason == "length",
           "closed_thinking": closed,
           "answer_tokens": len(tok.encode(answer, add_special_tokens=False)) if closed else 0,
           "repeated": round(repeated_share(text), 4)}
    if closed:
        g = grader.grade(tid, answer)
        rec.update(passed=g["correctness"] == 1.0, failure_type=g["failure_type"],
                   timeout_kind=g.get("timeout_kind"))
    else:
        rec.update(passed=False, failure_type="no_answer")
    rec["text"] = text
    return rec


def write_summary(records: list[dict], gen_s: float, args, out: Path) -> None:
    """Pass rate, cut-offs (and how many of them loop), lengths, cap curve, speed."""
    lengths = sorted(r["completion_tokens"] for r in records if not r["hit_token_cap"])
    pct = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else None  # noqa: E731
    cut = [r for r in records if r["hit_token_cap"]]
    summary = {
        "answers": len(records),
        "pass_rate": sum(r["passed"] for r in records) / len(records),
        "cut_off": len(cut) / len(records),
        "cut_off_looping": sum(r["repeated"] > 0.2 for r in cut),
        "finished_length_p50_p90_p99": [pct(0.5), pct(0.9), pct(0.99)],
        "curve": curve(records, args.max_new_tokens),
        "generation_minutes": gen_s / 60,
        "tokens_per_s": sum(r["completion_tokens"] for r in records) / gen_s,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
