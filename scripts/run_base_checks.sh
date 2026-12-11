#!/usr/bin/env bash
# Prompt-style checks on the Gemma 4 E2B BASE checkpoint (2026-12-09).
#
# Waits until the training run and the final test eval have exited (it must never
# share the GPU), then runs three short trial sweeps on the same first N usable tasks
# of the Gemma sweep order, one per prompt style (no tags / R1-Zero tags / the
# -it chat template), and prints the comparison. Launch it in tmux from the repo
# root; it only reads the training process, never touches it.
#   tmux new-session -d -s base_checks -c ~/repos/RLForge 'bash scripts/run_base_checks.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
N=${N:-32}
OUT=runs/sweep_trials
mkdir -p "$OUT"
LOG="$OUT/run_base_checks.log"

# Wait for every GPU job of ours to exit: training and the final test eval. The
# patterns are anchored on the python command itself ("^.venv/bin/python"), so a
# leftover tmux/bash wrapper whose command line merely contains the name does
# not keep the wait going forever.
echo "[$(date)] waiting for training / eval GPU jobs to exit" | tee -a "$LOG"
while pgrep -f '^\.venv/bin/python scripts/(train_grpo|thinking_length_study_vllm|sweep_vllm)\.py' >/dev/null; do
  sleep 60
done
# Let the GPU memory be released before vLLM starts.
sleep 120
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tee -a "$LOG"

for style in none plain chat-from-it; do
  name=${style/chat-from-it/chatit}
  echo "[$(date)] trial: $style, first $N usable tasks" | tee -a "$LOG"
  .venv/bin/python scripts/sweep_vllm.py --model google/gemma-4-E2B --prompt-style "$style" \
    --limit "$N" --pool data/gemma_pool.jsonl --order data/splits/gemma_sweep_order.json \
    --out "$OUT/gemma4_e2b_base_${name}.jsonl" > "$OUT/trial_${name}.log" 2>&1 \
    || echo "[$(date)] trial $style FAILED, see $OUT/trial_${name}.log" | tee -a "$LOG"
  grep -E "^\[sweep\] (finished|.*resume)" "$OUT/trial_${name}.log" | tee -a "$LOG" || true
done

echo "[$(date)] all trials done" | tee -a "$LOG"
.venv/bin/python scripts/summarize_base_trials.py "$OUT" 2>&1 | tee -a "$LOG"
