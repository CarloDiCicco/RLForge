#!/usr/bin/env bash
# Base-model screen, part 2 (decided 2026-12-09): new base candidates.
#
# Waits until the first screen (scripts/run_base_screen.sh, tmux session
# base_screen) has finished its round of 100 tasks, then stops it (agreed with the
# user: testing more models first matters more before the Friday decision; part 1
# is resumed to 200 tasks at the end) and screens, on the SAME tasks (same pool,
# order, 4 answers, 32k cap):
#   MiniCPM5-2B Base (pre-training only) and Midtrain (before SFT): own chat
#     template (opens <think>, same convention as Qwen) and plain text;
#   MiniCPM5-2B SFT (before the vendor's RL, the classic RL start): chat only;
#   SmolLM3-3B-Base and OLMo 3 7B base (fully open data; no chat template): plain text;
#   Qwen3.5-2B-Base with thinking OFF (own template; the official default mode of the 2B).
# The final post-trained MiniCPM5 checkpoint is excluded on purpose.
# Rounds of 100 tasks, as in part 1, so all configs always cover the same tasks;
# after rounds 100 and 200 here, part 1 is resumed for its round 200.
#   tmux new-session -d -s base_screen2 -c ~/repos/RLForge 'bash scripts/run_base_screen2.sh; exec bash'
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/base_screen2
mkdir -p "$OUT"
LOG="$OUT/run_base_screen2.log"
PHASES=${PHASES:-"100 200"}

# name | model | prompt style | extra args
# MiniCPM5 thinking mode: temperature 1.0, top_p 0.95, no top_k (model card);
# top_k -1 disables it in vLLM. Plain-text runs use the script's default.
# qwen2b_nothink: Qwen3.5-2B with its own template and thinking OFF. Added after
# reading the official Qwen3.5-2B card: non-thinking is that model's DEFAULT mode,
# and the card warns the 2B is prone to thinking loops (as seen in part 1).
CONFIGS=(
  "qwen2b_nothink|Qwen/Qwen3.5-2B-Base|chat-nothink|--top-k 20"
  "minicpm2b_base_chat|openbmb/MiniCPM5-2B-Base|chat|--top-k -1"
  "minicpm2b_base_none|openbmb/MiniCPM5-2B-Base|none|"
  "minicpm2b_mid_chat|openbmb/MiniCPM5-2B-Midtrain|chat|--top-k -1"
  "minicpm2b_mid_none|openbmb/MiniCPM5-2B-Midtrain|none|"
  "minicpm2b_sft_chat|openbmb/MiniCPM5-2B-SFT|chat|--top-k -1"
  "smollm3_3b_none|HuggingFaceTB/SmolLM3-3B-Base|none|"
  "olmo3_7b_none|allenai/Olmo-3-1025-7B|none|"
)

# 1) Wait for part 1 to finish its 100-task round, then stop it. Stopping is safe:
#    every finished task is already on disk and sweep_vllm.py resumes.
echo "[$(date)] waiting for part 1 to finish round 100" | tee -a "$LOG"
until grep -q "phase 100 done" runs/base_screen/run_base_screen.log 2>/dev/null; do sleep 30; done
echo "[$(date)] part 1 round 100 done; stopping part 1" | tee -a "$LOG"
tmux kill-session -t base_screen 2>/dev/null || true
# The session's sweep (it may have just started round 200) must be gone too.
sleep 10
pkill -f '^\.venv/bin/python scripts/sweep_vllm\.py' 2>/dev/null || true
while pgrep -f '^\.venv/bin/python scripts/(train_grpo|thinking_length_study_vllm|sweep_vllm)\.py' >/dev/null; do
  sleep 15
done
# vLLM's engine runs in a child process (shown as VLLM::EngineCore) that normally
# exits with its parent; wait for the GPU to be empty, and after 10 minutes remove
# a leftover engine of part 1 so it cannot hold the GPU memory.
for _ in $(seq 40); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
  sleep 15
done
pkill -f 'VLLM::EngineCore' 2>/dev/null || true
echo "[$(date)] part 1 stopped, GPU free" | tee -a "$LOG"
# 2) Wait for the candidate downloads (tmux sessions dl_cand/dl_cand2 exit when done).
while tmux has-session -t dl_cand 2>/dev/null || tmux has-session -t dl_cand2 2>/dev/null; do
  sleep 60
done
sleep 60  # let the GPU memory be released

for n in $PHASES; do
  for c in "${CONFIGS[@]}"; do
    IFS='|' read -r name model style extra <<< "$c"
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
echo "[$(date)] screen 2 done; resuming part 1 for its round 200" | tee -a "$LOG"
PHASES=200 bash scripts/run_base_screen.sh
echo "[$(date)] part 1 round 200 done too; all finished" | tee -a "$LOG"
