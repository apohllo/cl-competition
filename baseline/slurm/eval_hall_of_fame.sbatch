#!/bin/bash
#SBATCH --job-name=cl-hall-of-fame
#SBATCH --account=plgcompling-gpu
#SBATCH --partition=plgrid-gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/hof_%j.out
#SBATCH --error=logs/hof_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
VENV_DIR="${VENV_DIR:-$SCRATCH/cl-competition/.venv}"
MODE="${MODE:-val}"   # 'val' for live public leaderboard; 'test' for final private test_id+test_ood
if [[ "$MODE" == "val" ]]; then
  EVAL_DIR="${EVAL_DIR:-/net/pr2/projects/plgrid/plggcompling/cl-competition/public}"
  MD_OUT="${MD_OUT:-$PROJECT_DIR/hall_of_fame/LEADERBOARD.md}"
else
  EVAL_DIR="${EVAL_DIR:-$SCRATCH/cl-competition/processed/private}"
  MD_OUT="${MD_OUT:-$PROJECT_DIR/hall_of_fame/LEADERBOARD_FINAL.md}"
fi
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/hall_of_fame/results}"
REGISTRY="${REGISTRY:-$PROJECT_DIR/hall_of_fame/submissions.yaml}"
export HF_HOME="${HF_HOME:-$SCRATCH/cl-competition/.hf-cache}"

mkdir -p "$PROJECT_DIR/logs" "$RESULTS_DIR" "$HF_HOME"
cd "$PROJECT_DIR"

source "$VENV_DIR/bin/activate"

nvidia-smi

echo "[$(date)] Running Hall of Fame evaluation (mode=$MODE, dir=$EVAL_DIR)..."
python -m hall_of_fame.run_leaderboard \
  --mode "$MODE" \
  --registry "$REGISTRY" \
  --test-dir "$EVAL_DIR" \
  --results-dir "$RESULTS_DIR" \
  --markdown-out "$MD_OUT"

echo "[$(date)] Hall of Fame updated -> $MD_OUT"
