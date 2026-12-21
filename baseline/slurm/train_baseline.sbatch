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

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
VENV_DIR="${VENV_DIR:-$SCRATCH/cl-competition/.venv}"
DATA_DIR="${DATA_DIR:-/net/pr2/projects/plgrid/plggcompling/cl-competition/public}"
WORK_DIR="${WORK_DIR:-$SCRATCH/cl-competition/runs/baseline-50m}"
TOKENIZER_DIR="$WORK_DIR/tokenizer"
TOKENIZED_DIR="$WORK_DIR/tokenized"
MODEL_DIR="$WORK_DIR/model"
export HF_HOME="${HF_HOME:-$SCRATCH/cl-competition/.hf-cache}"

mkdir -p "$PROJECT_DIR/logs" "$WORK_DIR" "$HF_HOME"
cd "$PROJECT_DIR"

source "$VENV_DIR/bin/activate"

nvidia-smi

# 1. Train custom Polish BPE tokenizer (skipped if already present)
if [[ ! -f "$TOKENIZER_DIR/tokenizer.json" ]]; then
  echo "[$(date)] Training Polish BPE tokenizer..."
  python -m baseline.train_tokenizer \
    --config configs/baseline_50m.yaml \
    --train-dir "$DATA_DIR/train" \
    --output-dir "$TOKENIZER_DIR"
fi

# 2. Pre-tokenize train/val into packed .bin memmaps (skipped if already present)
if [[ ! -f "$TOKENIZED_DIR/train.bin" ]]; then
  echo "[$(date)] Pre-tokenizing train/val..."
  python -m baseline.prepare_tokens \
    --data-dir "$DATA_DIR" \
    --tokenizer-dir "$TOKENIZER_DIR" \
    --output-dir "$TOKENIZED_DIR"
fi

# 3. Train ~50M Llama-style baseline from scratch (~1.5h on 1x V100)
echo "[$(date)] Starting from-scratch baseline training..."
HUB_ARGS=()
if [[ -n "${BASELINE_HF_REPO:-}" ]]; then
  HUB_ARGS+=(--push-to-hub "$BASELINE_HF_REPO")
fi

python -u -m baseline.train \
  --config configs/baseline_50m.yaml \
  --tokenized-dir "$TOKENIZED_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output-dir "$MODEL_DIR" \
  --resume-from auto \
  "${HUB_ARGS[@]}"

echo "[$(date)] Baseline training complete."
