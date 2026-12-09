# Polish Small LM Training Competition (`cl-competition`)

Infrastructure for a university **from-scratch Polish Small Language Model (SLM)** pre-training competition on **Cyfronet Ares** (`plgrid-gpu-v100`, NVIDIA Tesla V100 32GB):

1. **`data/`** — Curated **SpeakLeash** (*Spichlerz*) multi-domain corpus (~3.0B tokens `train`, ~15M `val`, ~20M private `test_id`, ~15M private `test_ood`) with HMAC secret-salt decoy-pool subsampling, exact + 13-gram decontamination, and HuggingFace Hub publishing.
2. **`baseline/`** — From-scratch ~50M-parameter Llama-style Polish causal LM (custom Byte-Level BPE tokenizer, V100 FP16 + `GradScaler`, PyTorch SDPA) sized for a **~1.5h run on 1× V100**, plus Ares Slurm `.sbatch` scripts.
3. **`eval/` & `hall_of_fame/`** — Standardized tokenizer-agnostic **Bits Per Byte (BPB)** evaluator for HuggingFace `AutoModelForCausalLM` + `AutoTokenizer` submissions, tokenizer anti-gaming checks, and Markdown/JSON Hall of Fame leaderboard generator.

---

## Setup

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[plot]"
```

On Cyfronet Ares, install the CUDA-enabled PyTorch wheel matching the loaded `cuda` module (e.g., `cu121`).

---

## 1. Build & Publish SpeakLeash Splits (Instructor)

1. Copy the private config template and set a strong random `secret_salt` + your chosen held-out `ood_domains`:
   ```bash
   cp configs/private_eval.example.yaml configs/private_eval.yaml
   python3 -c "import secrets; print(secrets.token_hex(32))"
   ```
2. Run on Ares CPU partition (or locally):
   ```bash
   export HF_TOKEN=hf_...
   export PUBLIC_HF_REPO="your-org/pl-slm-competition-2026"
   export PRIVATE_TEST_HF_REPO="your-org/pl-slm-competition-2026-private-test"
   sbatch baseline/slurm/build_dataset.sbatch
   ```

---

## 2. Run the Baseline Model (~1.5h on 1× Ares V100)

```bash
export DATA_DIR="$SCRATCH/cl-competition/processed/public"
export BASELINE_HF_REPO="your-org/cl-competition-baseline-50m"  # optional
sbatch baseline/slurm/train_baseline.sbatch
```

---

## 3. Evaluate Submissions & Update the Hall of Fame (Instructor)

1. Copy `hall_of_fame/submissions.example.yaml` to `hall_of_fame/submissions.yaml` and register student HF repos (`repo_id`).
2. Run evaluation on Ares V100:
   ```bash
   sbatch baseline/slurm/eval_hall_of_fame.sbatch
   ```
3. Inspect the generated leaderboard in `hall_of_fame/LEADERBOARD.md`.
