# Polish Small LM Training Competition (`cl-competition`)

Infrastructure and baseline for the **Polish Small Language Model (SLM) from-scratch pre-training competition** on **ACK Cyfronet AGH — Ares** (`plgrid-gpu-v100`, NVIDIA Tesla V100-SXM2 32GB).

- **Dataset (HuggingFace)**: `apohllo/pl-slm-competition-2026` (`train` + `val`, sourced from SpeakLeash with anti-leakage protections)
- **Baseline Model (HuggingFace)**: `apohllo/cl-competition-baseline-50m` (~55M Llama-style causal LM trained from scratch)
- **License**: [MITNC-1.0](LICENSE) (MIT + No Claude)

---

## Competition Guidelines

1. **From-Scratch Training (Hard Requirement)**:
   - All models **must be initialized randomly** and trained from scratch **exclusively on the competition `train` split** (`apohllo/pl-slm-competition-2026`).
   - Fine-tuning, continual pre-training, distillation from pretrained LLMs, or training on external datasets (including raw SpeakLeash) is **strictly prohibited**.
2. **Compute Budget on Cyfronet Ares (`plgrid-gpu-v100`)**:
   - **Final training run hard limit**: **2 hours** wall-clock (`--time=02:00:00`) on 1× NVIDIA V100 32GB.
   - **Total experimentation budget**: ~30 GPU-hours per student/team (for ablations, tokenizer design, data filtering/curriculum, and hyperparameter sweeps).
3. **Custom Tokenizers Allowed**:
   - You may design and train your own tokenizer on `train` (e.g., BPE, Unigram, different vocab sizes).
   - Tokenizers must pass automatic **integrity checks** (`<unk>` rate ≤ 0.5% and UTF-8 roundtrip char ratio in `[0.95, 1.05]`) to prevent lossy tokenization from gaming BPB.
4. **Submission Format**:
   - Push your final model + tokenizer to **HuggingFace Hub** as a standard `AutoModelForCausalLM` + `AutoTokenizer` repository (must load cleanly with `trust_remote_code=False`).
   - Submit your HF `repo_id`, commit hash (`revision`), and reported Ares GPU-hours for the Hall of Fame.
5. **Evaluation & Hall of Fame**:
   - **Primary Metric**: Tokenizer-agnostic **Bits Per Byte (BPB)** (lower is better), computed via strided sliding-window NLL in FP32:
     $$\text{BPB} = \frac{\sum \text{NLL}_{\text{nats}}}{\text{num\_utf8\_bytes} \cdot \ln(2)}$$
   - **Live Leaderboard (during the competition)**: Macro BPB across public `val` domains (`--mode val`).
   - **Final Ranking (after deadline)**: `0.5 × Macro Test-ID BPB + 0.5 × Macro Test-OOD BPB` on instructor-private `test_id` + `test_ood` (`--mode test`).

---

## Environment Setup on Cyfronet Ares (with `uv`)

Use an **interactive GPU session** on a V100 compute node for environment setup (`uv` / PyTorch CUDA installation, verifying `nvidia-smi`, downloading datasets, or short debugging runs — do not run heavy installs or GPU code on the login node):

```bash
srun -A plgcompling-gpu -p plgrid-gpu-v100 --gres=gpu:1 -N 1 -n 1 --ntasks-per-node=1 --mem=32GB -t 1:00:00 --pty /bin/bash -l
```

Inside the interactive session (keep `.venv`, `uv`, and HuggingFace caches on `$SCRATCH` so you don't exceed Ares's 10 GB `$HOME` quota; no `module load Python/CUDA` is needed since `uv` and PyTorch wheels bundle their own Python 3.11 and CUDA runtime):

```bash
git clone git@github.com:apohllo/cl-competition.git
cd cl-competition

# Install uv if not already available
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Keep venv and caches on $SCRATCH (off the 10 GB $HOME quota)
export UV_CACHE_DIR="$SCRATCH/cl-competition/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$SCRATCH/cl-competition/.uv-python"
export HF_HOME="$SCRATCH/cl-competition/.hf-cache"
export VENV_DIR="$SCRATCH/cl-competition/.venv"

uv venv "$VENV_DIR" --python 3.11
source "$VENV_DIR/bin/activate"
uv pip install "torch>=2.6,<2.8" --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[plot]"

# Verify V100 GPU visibility
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> **V100 Engineering Note**: NVIDIA V100 (`sm_70`) does **not** support native `bfloat16` or FlashAttention-2. Use **`float16` + `torch.amp.GradScaler`** and PyTorch native `scaled_dot_product_attention` (`sdpa`), as configured in [configs/baseline_50m.yaml](configs/baseline_50m.yaml).

---

## Competition Dataset on Ares

The public `train` and `val` splits are pre-mirrored read-only for the `plggcompling` group at:

```text
/net/pr2/projects/plgrid/plggcompling/cl-competition/public
```

**Do not re-download the dataset on Ares** — `train_baseline.sbatch` already uses this shared path by default.
If you are working on your own local machine outside Ares, you can download it from HuggingFace Hub:

```bash
huggingface-cli download apohllo/pl-slm-competition-2026 \
  --repo-type dataset --local-dir data/processed/public
```

---

## Running the Baseline Model (~1.5h on 1× Ares V100)

```bash
export BASELINE_HF_REPO="apohllo/cl-competition-baseline-50m"  # optional; requires HF_TOKEN
sbatch baseline/slurm/train_baseline.sbatch
```

This job:
1. Trains a lossless 32k Polish Byte-Level BPE tokenizer on `train` ([baseline/train_tokenizer.py](baseline/train_tokenizer.py)).
2. Pre-tokenizes `train` and `val` into packed `.bin` memmaps ([baseline/prepare_tokens.py](baseline/prepare_tokens.py)).
3. Trains a ~55M `LlamaForCausalLM` from scratch (`fp16` + `GradScaler` + SDPA) within the **2-hour hard limit** ([baseline/train.py](baseline/train.py)).

### Inference Demo (Text Completion CLI)

Generate completions from a local checkpoint or HuggingFace repo (omit `--prompt` for interactive REPL mode):

```bash
python -m baseline.generate \
  --model apohllo/cl-competition-baseline-50m \
  --prompt "W Krakowie nad Wisłą" \
  --max-new-tokens 100
```

---

## Instructor Workflows

### 1. Build & Publish SpeakLeash Splits
1. Copy the private config template and set a strong random `secret_salt` + your held-out `ood_domains`:
   ```bash
   cp configs/private_eval.example.yaml configs/private_eval.yaml
   python3 -c "import secrets; print(secrets.token_hex(32))"
   ```
2. Build splits (`data/build_splits.py`) and publish to HuggingFace Hub:
   ```bash
   export HF_TOKEN="hf_..."
   python -m data.publish_hf \
     --processed-dir /mnt/data/cl-competition/processed \
     --public-repo apohllo/pl-slm-competition-2026 \
     --private-test-repo apohllo/pl-slm-competition-2026-private-test
   ```

### 2. Evaluate Submissions & Update the Hall of Fame
1. Copy `hall_of_fame/submissions.example.yaml` to `hall_of_fame/submissions.yaml` and register student HF repos (`repo_id`).
2. Run on Ares V100:
   ```bash
   # Live validation leaderboard during the competition:
   MODE=val sbatch baseline/slurm/eval_hall_of_fame.sbatch

   # Final private test_id + test_ood leaderboard after deadline:
   MODE=test sbatch baseline/slurm/eval_hall_of_fame.sbatch
   ```
3. Inspect the generated leaderboard in `hall_of_fame/LEADERBOARD.md`.
