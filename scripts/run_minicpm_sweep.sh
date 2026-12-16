#!/usr/bin/env bash
# Training-pool sweep for MiniCPM5-2B-Midtrain, thinking (2026-12-11).
#
# What: the untrained model answers each pool task 4 times (training sampling:
# temperature 1.0, top_p 0.95, no top-k, 32k cap, grader g3), in the order
# data/splits/minicpm_sweep_order.json: the LiveCodeBench block first (as in the
# Gemma order), then ALL DeepCoder function tasks, then DeepCoder stdin/stdout
# (scripts/build_minicpm_sweep_order.py: gets the training split as close to the
# test's 38% function tasks as the pool allows). The real run's training split
# (~1,200 usable tasks, train on ~1,000) is drawn from this file: mixed tasks
# (1-3 of 4 pass), no cut-off, maybe a length cap decided from the data.
#
# History: started 2026-12-11 14:10 with the Gemma order and LIMIT 3000, after
# continuing the screen's 200 tasks; stopped at ~300 tasks (all LiveCodeBench,
# same positions in both orders) and restarted with this order and LIMIT 5500.
#
# Starts only when no training or sweep job holds the GPU. Resumable: tasks
# already in $OUT are skipped, so a bigger LIMIT continues where it stopped.
#
# Usage (repo root, inside tmux):  bash scripts/run_minicpm_sweep.sh
set -u
cd "$(dirname "$0")/.."

ORDER=data/splits/minicpm_sweep_order.json
OUT=data/minicpm5_mid_sweep.jsonl
LOG=data/minicpm5_mid_sweep.log
LIMIT=${LIMIT:-5500}   # ~2 h per 100 tasks -> ~4.5 days in all; may stop early at ~1,200 usable

say() { echo "[$(date)] $*" | tee -a "$LOG"; }

# Anchored patterns: the tmux server's command line can contain an old
# "scripts/train_grpo.py" launch string (2026-12-11), so match the python
# process itself, plus vLLM's engine process, which can outlive its parent.
gpu_busy() {
    pgrep -f '^\.venv/bin/python scripts/(train_grpo|sweep_vllm)\.py' >/dev/null \
        || pgrep -f '^VLLM::EngineCore' >/dev/null
}
while gpu_busy; do sleep 30; done
say "GPU free"

if [ ! -s "$OUT" ]; then
    cp runs/base_screen2/minicpm2b_mid_chat.jsonl "$OUT"
    say "seeded $OUT with the screen's $(wc -l < "$OUT") tasks"
fi

say "sweep: first $LIMIT tasks of $ORDER"
.venv/bin/python scripts/sweep_vllm.py --model openbmb/MiniCPM5-2B-Midtrain \
    --prompt-style chat --top-k -1 --limit "$LIMIT" \
    --pool data/gemma_pool.jsonl --order "$ORDER" \
    --out "$OUT" >> "$LOG" 2>&1
say "sweep finished (exit $?), $(wc -l < "$OUT") tasks in $OUT"
