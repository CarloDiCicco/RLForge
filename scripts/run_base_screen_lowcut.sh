#!/usr/bin/env bash
# Base-model screen, round 200 for the LOW-CUT-OFF configs (decided 2026-12-10 ~18:50).
#
# The user's rule: answers cut at the 32k cap are the real problem for GRPO (they
# push "budget internalization", make training slow and waste rollouts), while a
# low pass rate still leaves room to improve. So every config whose round-100 cut-off
# rate was <= 15% gets its round 200 too, after the two leaders
# (scripts/run_base_screen_leaders.sh, tmux base_leaders) have finished.
# Left out, with reasons:
#   gemma_e2b_none : 2/100 mixed tasks, so GRPO would have almost nothing to learn from;
#   olmo3_7b_none  : stopped by the user at 66/100 (only ~6 long answers fit on the GPU).
# Order: most learning signal (mixed tasks) first; the vendor-SFT checkpoint last.
# Same command as the screens; sweep_vllm.py resumes, so each config only adds
# tasks 101-200 to its own file.
#   tmux new-session -d -s base_lowcut -c ~/repos/RLForge 'bash scripts/run_base_screen_lowcut.sh; exec bash'
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/base_screen_leaders   # one folder holding links to every round-200 config
mkdir -p "$OUT"
LOG="$OUT/run_base_screen_lowcut.log"

# 1) Wait for the leaders' round 200 to finish (never share the GPU between our jobs).
echo "[$(date)] waiting for the leaders' round 200" | tee -a "$LOG"
until grep -q "leaders round 200 done" "$OUT/run_base_screen_leaders.log" 2>/dev/null; do sleep 60; done
while pgrep -f '^\.venv/bin/python scripts/(train_grpo|thinking_length_study_vllm|sweep_vllm)\.py' >/dev/null; do
  sleep 30
done
sleep 30  # let vLLM release the GPU memory

# name | model | prompt style | extra args | screen folder (args exactly as in round 100)
CONFIGS=(
  "qwen4b_none|Qwen/Qwen3.5-4B-Base|none|--top-k 20|runs/base_screen"
  "minicpm2b_mid_none|openbmb/MiniCPM5-2B-Midtrain|none||runs/base_screen2"
  "minicpm2b_base_none|openbmb/MiniCPM5-2B-Base|none||runs/base_screen2"
  "qwen2b_none|Qwen/Qwen3.5-2B-Base|none|--top-k 20|runs/base_screen"
  "gemma_e4b_none|google/gemma-4-E4B|none||runs/base_screen"
  "qwen2b_nothink|Qwen/Qwen3.5-2B-Base|chat-nothink|--top-k 20|runs/base_screen2"
  "smollm3_3b_none|HuggingFaceTB/SmolLM3-3B-Base|none||runs/base_screen2"
  "minicpm2b_sft_chat|openbmb/MiniCPM5-2B-SFT|chat|--top-k -1|runs/base_screen2"
)
for c in "${CONFIGS[@]}"; do
  IFS='|' read -r name model style extra dir <<< "$c"
  echo "[$(date)] phase 200: $name" | tee -a "$LOG"
  # shellcheck disable=SC2086
  .venv/bin/python scripts/sweep_vllm.py --model "$model" --prompt-style "$style" $extra \
    --limit 200 --pool data/gemma_pool.jsonl --order data/splits/gemma_sweep_order.json \
    --out "$dir/$name.jsonl" >> "$dir/$name.log" 2>&1 \
    || echo "[$(date)] $name FAILED in phase 200, see $dir/$name.log" | tee -a "$LOG"
  grep -E "^\[sweep\] finished" "$dir/$name.log" | tail -1 | tee -a "$LOG" || true
  # Link the config only once it has all 200 tasks: the summarizer compares the
  # files on their COMMON tasks, so a half-done file would shrink the comparison.
  ln -sf "$(realpath "$dir/$name.jsonl")" "$OUT/$name.jsonl"
  # Refresh the all-configs summary after every config, so a morning look sees
  # everything finished so far.
  .venv/bin/python scripts/summarize_base_screen.py "$OUT" > "$OUT/summary_phase200_all.md" 2>&1 || true
  sleep 20  # let vLLM release the GPU memory
done
cat "$OUT/summary_phase200_all.md" >> "$LOG"
echo "[$(date)] low-cut-off round 200 done" | tee -a "$LOG"
