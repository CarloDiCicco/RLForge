#!/usr/bin/env bash
# Base-model screen, round 200 for the two leaders only (decided 2026-12-10 18:40).
#
# After round 100 of both screens, two configs lead: MiniCPM5-2B-Midtrain and
# Qwen3.5-4B-Base, both in their own thinking format. The user chose to stop part 2
# early (OLMo 3 7B was very slow and already clearly weak: stopped at 66/100 tasks)
# and to spend the night on round 200 of the two leaders only, so their 200-task
# numbers are ready for the Friday-morning decision. Same command as the screens
# (same pool, order, 4 answers, 32k cap, sampling); sweep_vllm.py resumes, so each
# config only adds tasks 101-200 to its existing file.
#   tmux new-session -d -s base_leaders -c ~/repos/RLForge 'bash scripts/run_base_screen_leaders.sh; exec bash'
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/base_screen_leaders
mkdir -p "$OUT"
LOG="$OUT/run_base_screen_leaders.log"

# 1) Stop part 2 (tmux base_screen2: its waiter script and the OLMo sweep). Safe:
#    every finished task is on disk and sweep_vllm.py resumes.
echo "[$(date)] stopping part 2 (OLMo at $(wc -l < runs/base_screen2/olmo3_7b_none.jsonl)/100 tasks)" | tee -a "$LOG"
tmux kill-session -t base_screen2 2>/dev/null || true
sleep 10
pkill -f '^\.venv/bin/python scripts/sweep_vllm\.py' 2>/dev/null || true
while pgrep -f '^\.venv/bin/python scripts/(train_grpo|thinking_length_study_vllm|sweep_vllm)\.py' >/dev/null; do
  sleep 15
done
# vLLM's engine child (VLLM::EngineCore) normally exits with its parent; wait for
# the GPU to be empty, and after 10 minutes remove a leftover engine.
for _ in $(seq 40); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
  sleep 15
done
pkill -f 'VLLM::EngineCore' 2>/dev/null || true
sleep 30  # let the GPU memory be released
echo "[$(date)] part 2 stopped, GPU free" | tee -a "$LOG"

# 2) Round 200 of the leaders. The faster one (MiniCPM, ~2 h) first, so one
#    200-task result is available early. Each config keeps its original file.
# name | model | prompt style | extra args | screen folder
CONFIGS=(
  "minicpm2b_mid_chat|openbmb/MiniCPM5-2B-Midtrain|chat|--top-k -1|runs/base_screen2"
  "qwen4b_chat|Qwen/Qwen3.5-4B-Base|chat||runs/base_screen"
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
  # The summarizer compares every *.jsonl in a folder on their common tasks, so the
  # leaders' files are linked here (not copied: the screen folders stay the source).
  ln -sf "$(realpath "$dir/$name.jsonl")" "$OUT/$name.jsonl"
  sleep 20  # let vLLM release the GPU memory
done
.venv/bin/python scripts/summarize_base_screen.py "$OUT" > "$OUT/summary_phase200.md" 2>&1 || true
cat "$OUT/summary_phase200.md" >> "$LOG"
echo "[$(date)] leaders round 200 done" | tee -a "$LOG"
