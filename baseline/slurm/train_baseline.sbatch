#!/bin/bash
#SBATCH --job-name=cl-baseline-50m
#SBATCH --account=plgcompling-gpu
#SBATCH --partition=plgrid-gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

set -euo pipefail

# Usage examples:
#   # Auto-create next numbered run (run1, run2, run3, ...):
#   sbatch baseline/slurm/train_baseline.sbatch
#
#   # Explicit run name, reusing tokenizer + tokenized .bin from run1:
#   RUN_NAME=run2 REUSE_TOKENS_FROM=run1 sbatch baseline/slurm/train_baseline.sbatch
#
#   # Reuse only tokenizer from run1 (re-tokenize with new data/filtering):
#   RUN_NAME=run3 REUSE_TOKENIZER_FROM=run1 sbatch baseline/slurm/train_baseline.sbatch
#
#   # Warm-start weights from run1/model/best (fresh optimizer/LR schedule):
#   RUN_NAME=run4 REUSE_TOKENS_FROM=run1 INIT_FROM=run1/model/best sbatch baseline/slurm/train_baseline.sbatch
#
#   # Pass any extra CLI overrides to baseline.train (e.g. LR, max-steps):
#   EXTRA_TRAIN_ARGS="--learning-rate 3e-4 --max-steps 2000" sbatch baseline/slurm/train_baseline.sbatch

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
VENV_DIR="${VENV_DIR:-$SCRATCH/cl-competition/.venv}"
DATA_DIR="${DATA_DIR:-/net/pr2/projects/plgrid/plggcompling/cl-competition/public}"
RUNS_ROOT="${RUNS_ROOT:-$SCRATCH/cl-competition/runs}"
CONFIG="${CONFIG:-configs/baseline_50m.yaml}"
export HF_HOME="${HF_HOME:-$SCRATCH/cl-competition/.hf-cache}"

mkdir -p "$PROJECT_DIR/logs" "$RUNS_ROOT" "$HF_HOME"
cd "$PROJECT_DIR"

# Auto-pick next run1/run2/run3... if RUN_NAME is not explicitly provided
if [[ -z "${RUN_NAME:-}" ]]; then
  n=1
  while [[ -d "$RUNS_ROOT/run${n}" ]]; do
    n=$((n + 1))
  done
  RUN_NAME="run${n}"
fi

WORK_DIR="$RUNS_ROOT/$RUN_NAME"
MODEL_DIR="$WORK_DIR/model"
mkdir -p "$WORK_DIR"

# Resolve tokenizer & tokenized dirs (reuse from a previous run if requested)
if [[ -n "${REUSE_TOKENS_FROM:-}" ]]; then
  SRC_RUN="$RUNS_ROOT/$REUSE_TOKENS_FROM"
  [[ -d "$REUSE_TOKENS_FROM" ]] && SRC_RUN="$REUSE_TOKENS_FROM"
  TOKENIZER_DIR="$SRC_RUN/tokenizer"
  TOKENIZED_DIR="$SRC_RUN/tokenized"
else
  if [[ -n "${REUSE_TOKENIZER_FROM:-}" ]]; then
    SRC_RUN="$RUNS_ROOT/$REUSE_TOKENIZER_FROM"
    [[ -d "$REUSE_TOKENIZER_FROM" ]] && SRC_RUN="$REUSE_TOKENIZER_FROM"
    TOKENIZER_DIR="$SRC_RUN/tokenizer"
  else
    TOKENIZER_DIR="$WORK_DIR/tokenizer"
  fi
  TOKENIZED_DIR="$WORK_DIR/tokenized"
fi

echo "[$(date)] Run: $RUN_NAME | WORK_DIR=$WORK_DIR"
echo "[$(date)] TOKENIZER_DIR=$TOKENIZER_DIR | TOKENIZED_DIR=$TOKENIZED_DIR"

source "$VENV_DIR/bin/activate"
nvidia-smi

# 1. Train custom Polish BPE tokenizer (skipped if reused or already present)
if [[ ! -f "$TOKENIZER_DIR/tokenizer.json" ]]; then
  echo "[$(date)] Training Polish BPE tokenizer..."
  python -u -m baseline.train_tokenizer \
    --config "$CONFIG" \
    --train-dir "$DATA_DIR/train" \
    --output-dir "$TOKENIZER_DIR"
fi

# 2. Pre-tokenize train/val into packed .bin memmaps (skipped if reused or already present)
if [[ ! -f "$TOKENIZED_DIR/train.bin" ]]; then
  echo "[$(date)] Pre-tokenizing train/val..."
  python -u -m baseline.prepare_tokens \
    --data-dir "$DATA_DIR" \
    --tokenizer-dir "$TOKENIZER_DIR" \
    --output-dir "$TOKENIZED_DIR"
fi

# 3. Train from scratch (or resume/init from a previous run)
echo "[$(date)] Starting training ($RUN_NAME)..."
TRAIN_ARGS=(
  --config "$CONFIG"
  --tokenized-dir "$TOKENIZED_DIR"
  --tokenizer-dir "$TOKENIZER_DIR"
  --output-dir "$MODEL_DIR"
  --resume-from "${RESUME_FROM:-auto}"
)
if [[ -n "${INIT_FROM:-}" ]]; then
  INIT_PATH="$RUNS_ROOT/$INIT_FROM"
  [[ -d "$INIT_FROM" ]] && INIT_PATH="$INIT_FROM"
  TRAIN_ARGS+=(--init-from "$INIT_PATH")
fi
if [[ -n "${BASELINE_HF_REPO:-}" ]]; then
  TRAIN_ARGS+=(--push-to-hub "$BASELINE_HF_REPO")
fi
if [[ -n "${EXTRA_TRAIN_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  TRAIN_ARGS+=($EXTRA_TRAIN_ARGS)
fi

python -u -m baseline.train "${TRAIN_ARGS[@]}"

echo "[$(date)] Run $RUN_NAME complete."
