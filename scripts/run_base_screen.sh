#!/usr/bin/env bash
# Base-model screen (2026-12-09): which BASE checkpoint is worth RL?
#
# Six configs = model x prompt style, all on the same tasks (the Gemma sweep order,
# whose -it sweep is the reference), 4 answers per task, 32k cap:
#   Qwen3.5-2B-Base, Qwen3.5-4B-Base : chat (own template, opens <think>) and none (plain text)
#   gemma-4-E2B, gemma-4-E4B         : none only (their chat format was never trained
#                                      into the base: 60% cut off in the E2B check)
# Runs in PHASES of 100 tasks (100, 200, 300, 400): every config reaches 100 tasks
# before any goes to 200, so whenever it is stopped, all configs cover the same
# tasks. sweep_vllm.py resumes, so each phase only adds the next 100 tasks.
#   tmux new-session -d -s base_screen -c ~/repos/RLForge 'bash scripts/run_base_screen.sh; exec bash'
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/base_screen
mkdir -p "$OUT"
LOG="$OUT/run_base_screen.log"
PHASES=${PHASES:-"100 200 300 400"}

# Start Gemma E2B from the 32-task check (same tasks, seeds and sampling).
if [ ! -s "$OUT/gemma_e2b_none.jsonl" ] && [ -s runs/sweep_trials/gemma4_e2b_base_none.jsonl ]; then
  cp runs/sweep_trials/gemma4_e2b_base_none.jsonl "$OUT/gemma_e2b_none.jsonl"
fi

# name | model | prompt style | extra args
CONFIGS=(
  "gemma_e2b_none|google/gemma-4-E2B|none|"
  "qwen2b_chat|Qwen/Qwen3.5-2B-Base|chat|"
  "qwen2b_none|Qwen/Qwen3.5-2B-Base|none|--top-k 20"
  "qwen4b_chat|Qwen/Qwen3.5-4B-Base|chat|"
  "qwen4b_none|Qwen/Qwen3.5-4B-Base|none|--top-k 20"
  "gemma_e4b_none|google/gemma-4-E4B|none|"
)

# Wait for this model's download (its tmux session exits when done).
wait_download() {
  local s=""
  case "$1" in
    Qwen/Qwen3.5-4B-Base) s=dl_qwen ;;
    google/gemma-4-E4B) s=dl_gemma4b ;;
  esac
  [ -n "$s" ] || return 0
  while tmux has-session -t "$s" 2>/dev/null; do sleep 60; done
}

# Never share the GPU with another of our jobs.
while pgrep -f '^\.venv/bin/python scripts/(train_grpo|thinking_length_study_vllm|sweep_vllm)\.py' >/dev/null; do
  sleep 60
done

for n in $PHASES; do
  for c in "${CONFIGS[@]}"; do
    IFS='|' read -r name model style extra <<< "$c"
    wait_download "$model"
    echo "[$(date)] phase $n: $name" | tee -a "$LOG"
    # shellcheck disable=SC2086
    .venv/bin/python scripts/sweep_vllm.py --model "$model" --prompt-style "$style" $extra \
      --limit "$n" --pool data/gemma_pool.jsonl --order data/splits/gemma_sweep_order.json \
      --out "$OUT/$name.jsonl" >> "$OUT/$name.log" 2>&1 \
      || echo "[$(date)] $name FAILED in phase $n, see $OUT/$name.log" | tee -a "$LOG"
    grep -E "^\[sweep\] finished" "$OUT/$name.log" | tail -1 | tee -a "$LOG" || true
    sleep 20  # let vLLM release the GPU memory
  done
  echo "[$(date)] phase $n done" | tee -a "$LOG"
  .venv/bin/python scripts/summarize_base_screen.py "$OUT" > "$OUT/summary_phase$n.md" 2>&1 || true
  cat "$OUT/summary_phase$n.md" >> "$LOG"
done
echo "[$(date)] screen done" | tee -a "$LOG"
