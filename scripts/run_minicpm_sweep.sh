#!/usr/bin/env bash
# Training-pool sweep for MiniCPM5-2B-Midtrain, thinking (2026-12-11).
#
# What: the untrained model answers each pool task 4 times (training sampling:
# temperature 1.0, top_p 0.95, no top-k, 32k cap, grader g3), in the fixed order
# data/splits/gemma_sweep_order.json (all LiveCodeBench first, then DeepCoder).
# The real run's training and validation splits are drawn from this file: mixed
# tasks (1-3 of 4 pass), with or without cut-offs, as decided after the smoke.
#
# Why it continues the screen: the screen (runs/base_screen2/minicpm2b_mid_chat.jsonl)
# already swept the first 200 tasks of the same order with the same settings and
# per-task seeds, so they are copied in and the sweep resumes after them.
#
# When: it waits until the smoke run has finished cleanly (its console log says
# "adapter saved to" and no train_grpo.py process is left), so the two never
# share the GPU. If the smoke fails, this keeps waiting.
#
# Resumable: rerun with a bigger LIMIT to go deeper (it skips tasks already saved).
#
# Usage (repo root, inside tmux):  bash scripts/run_minicpm_sweep.sh
set -u
cd "$(dirname "$0")/.."

SMOKE_LOG=runs/train/20261211-grpo-minicpm5-smoke.console.log
OUT=data/minicpm5_mid_sweep.jsonl
LOG=data/minicpm5_mid_sweep.log
LIMIT=${LIMIT:-3000}   # ~2.2 h per 100 tasks in the screen -> ~2.7 days for 3,000

say() { echo "[$(date)] $*" | tee -a "$LOG"; }

say "waiting for the smoke run to finish ($SMOKE_LOG)"
until grep -q "\[train_grpo\] adapter saved to" "$SMOKE_LOG" 2>/dev/null \
      && ! pgrep -f "scripts/train_grpo.py" >/dev/null; do
    sleep 60
done
# vLLM's engine process can outlive its parent for a few seconds.
while pgrep -f "VLLM::EngineCore" >/dev/null; do sleep 10; done
say "smoke done, GPU free"

if [ ! -s "$OUT" ]; then
    cp runs/base_screen2/minicpm2b_mid_chat.jsonl "$OUT"
    say "seeded $OUT with the screen's $(wc -l < "$OUT") tasks"
fi

say "sweep: first $LIMIT tasks of the order"
.venv/bin/python scripts/sweep_vllm.py --model openbmb/MiniCPM5-2B-Midtrain \
    --prompt-style chat --top-k -1 --limit "$LIMIT" \
    --pool data/gemma_pool.jsonl --order data/splits/gemma_sweep_order.json \
    --out "$OUT" >> "$LOG" 2>&1
say "sweep finished (exit $?), $(wc -l < "$OUT") tasks in $OUT"
