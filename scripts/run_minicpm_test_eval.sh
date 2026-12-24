#!/usr/bin/env bash
# Test-set score (LiveCodeBench v6, 444 tasks x 4 answers) for MiniCPM5-2B-Midtrain,
# untrained or with a trained LoRA adapter. Run from the repo root, inside tmux, with
# the GPU free (never beside the sweep or a training run).
#
# Sampling = training and sweep (model card): temperature 1.0, top_p 0.95, top_k off,
# min_p 0, no penalties, 32k cap, thinking on, seed 1234. The eval script's own
# defaults (temperature 0.6, top_k 20 for this chat format) are Qwen's, so both are
# set here explicitly.
#
# Usage:
#   scripts/run_minicpm_test_eval.sh                       # untrained baseline
#   scripts/run_minicpm_test_eval.sh <run>/final_adapter   # trained model
#   LIMIT=5 scripts/run_minicpm_test_eval.sh               # quick check, first 5 tasks
#   RESUME_DIR=<eval folder> scripts/run_minicpm_test_eval.sh  # continue an interrupted eval
set -euo pipefail

ADAPTER="${1:-}"
TAG="minicpm5-mid-test-r4"
EXTRA=()
if [ -n "$ADAPTER" ]; then
    EXTRA+=(--adapter "$ADAPTER")
    TAG="$TAG-$(basename "$(dirname "$ADAPTER")")-$(basename "$ADAPTER")"
else
    TAG="$TAG-base"
fi
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT") && TAG="$TAG-limit$LIMIT"
# Continue an interrupted eval in its own folder (answers already saved are kept):
#   RESUME_DIR=runs/eval/<eval folder> scripts/run_minicpm_test_eval.sh [adapter]
[ -n "${RESUME_DIR:-}" ] && EXTRA+=(--resume-dir "$RESUME_DIR")

.venv/bin/python scripts/thinking_length_study_vllm.py \
    --model openbmb/MiniCPM5-2B-Midtrain \
    --tasks-file data/run3_test.jsonl --split data/splits/run3_test.json --allow-test \
    --rounds 4 --seed 1234 --max-new-tokens 32768 \
    --temperature 1.0 --top-k -1 --presence-penalty 0.0 \
    --prompt-templates stdio_instruct_v1,generic_instruct_v1 \
    --gpu-memory-utilization 0.85 \
    --tag "$TAG" "${EXTRA[@]}"
