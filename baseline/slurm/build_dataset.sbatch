#!/bin/bash
#SBATCH --job-name=cl-build-splits
#SBATCH --account=REPLACE_WITH_PLGRID_CPU_GRANT
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/build_splits_%j.out
#SBATCH --error=logs/build_splits_%j.err

set -euo pipefail

# Configure via environment or edit below:
PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH/cl-competition/speakleash_cache}"
OUT_DIR="${OUT_DIR:-$SCRATCH/cl-competition/processed}"

mkdir -p "$PROJECT_DIR/logs" "$CACHE_DIR" "$OUT_DIR"
cd "$PROJECT_DIR"

# Activate uv / Python environment (adjust module load for your Ares setup)
module purge || true
module load python/3.11 || true
source .venv/bin/activate

echo "[$(date)] Building SpeakLeash competition splits..."
python -m data.build_splits \
  --mix-config configs/dataset_mix.yaml \
  --private-config configs/private_eval.yaml \
  --output-dir "$OUT_DIR" \
  --cache-dir "$CACHE_DIR"

# Optional: publish to HuggingFace Hub (requires HF_TOKEN in env)
if [[ -n "${PUBLIC_HF_REPO:-}" ]]; then
  EXTRA_ARGS=()
  if [[ -n "${PRIVATE_TEST_HF_REPO:-}" ]]; then
    EXTRA_ARGS+=(--private-test-repo "$PRIVATE_TEST_HF_REPO")
  fi
  python -m data.publish_hf \
    --processed-dir "$OUT_DIR" \
    --public-repo "$PUBLIC_HF_REPO" \
    "${EXTRA_ARGS[@]}"
fi

echo "[$(date)] Dataset build finished."
