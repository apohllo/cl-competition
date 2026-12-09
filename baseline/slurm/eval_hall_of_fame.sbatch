#!/bin/bash
#SBATCH --job-name=cl-hall-of-fame
#SBATCH --account=REPLACE_WITH_PLGRID_GPU_GRANT-gpu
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
PRIVATE_TEST_DIR="${PRIVATE_TEST_DIR:-$SCRATCH/cl-competition/processed/private}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/hall_of_fame/results}"
REGISTRY="${REGISTRY:-$PROJECT_DIR/hall_of_fame/submissions.yaml}"

mkdir -p "$PROJECT_DIR/logs" "$RESULTS_DIR"
cd "$PROJECT_DIR"

module purge || true
module load python/3.11 cuda/12.1 || true
source .venv/bin/activate

nvidia-smi

echo "[$(date)] Running Hall of Fame evaluation across registered submissions..."
python -m hall_of_fame.run_leaderboard \
  --registry "$REGISTRY" \
  --test-dir "$PRIVATE_TEST_DIR" \
  --results-dir "$RESULTS_DIR" \
  --markdown-out "$PROJECT_DIR/hall_of_fame/LEADERBOARD.md"

echo "[$(date)] Hall of Fame updated."
