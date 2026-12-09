# AGENTS.md — Polish Small LM Training Competition (CL-Competition)

## Project Overview

This repository provides the infrastructure for a university **Small Language Model (SLM) pre-training competition** in Polish:

1. **Curated Dataset & Splits (`data/`)**: Reproducible pipeline to download, filter, deduplicate, and split a multi-domain Polish corpus sourced from **SpeakLeash** (*Spichlerz*), with anti-leakage protections and HuggingFace Hub publishing.
2. **Baseline Model Run (`baseline/`)**: Clean, well-documented **from-scratch** causal LM training baseline tailored for **Cyfronet Ares** (Slurm + NVIDIA V100 32GB, ~1–2h training run), serving as both a reference implementation for students and the benchmark entry on the Hall of Fame.
3. **Evaluation & Hall of Fame (`eval/` / `hall_of_fame/`)**: Standardized, leak-free evaluation harness (HuggingFace `AutoModelForCausalLM` + `AutoTokenizer`) and leaderboard comparison across student submissions using tokenizer-agnostic **Bits Per Byte (BPB)**.

---

## Confirmed Competition Rules & Decisions

- **From-scratch training (hard requirement)**: All models must be initialized randomly and trained from scratch exclusively on the competition `train` split (no continual pre-training or fine-tuning of existing pretrained checkpoints).
- **Compute budget on Ares**:
  - **~30 GPU-hours** total per student/team for full experimentation (ablations, tokenizer experiments, hyperparameter sweeps).
  - **~1–2 hours** for the final real training run (on 1× V100; ~0.7B–1.2B tokens for a ~35M–60M parameter model).
- **Custom tokenizers allowed**: Students may design and train their own tokenizers on `train`. Consequently, **Bits Per Byte (BPB)** is the mandatory primary evaluation metric, with anti-gaming checks on `<unk>` rate and roundtrip coverage.
- **Distribution & submission platform**: **HuggingFace Hub** (with optional local read-only mirror on Ares):
  - Dataset: `train` and `val` published to a HF Dataset repo (and mirrored on Ares). `test_id` and `test_ood` kept **instructor-private** (private HF Dataset repo / private Ares directory).
  - Submissions: Standard HuggingFace `AutoModelForCausalLM` + `AutoTokenizer` repo (loaded with `trust_remote_code=False` by default for safety).

---

## Compute Environment: ACK Cyfronet AGH — Ares Supercomputer

- **Partition**: `plgrid-gpu-v100`
- **Hardware per GPU node**:
  - **8 × NVIDIA Tesla V100-SXM2 (32 GB HBM2)** (Volta architecture, compute capability `sm_70`)
  - **Intel Xeon Gold 6242** (32 CPU cores/node), **384 GB RAM** (~46 GB RAM & 4 CPUs per GPU)
  - **InfiniBand EDR** interconnect
- **Critical V100 Engineering Constraints**:
  - **No native BF16**: V100 (`sm_70`) does not support `bfloat16` Tensor Cores. Use **`float16` + `torch.amp.GradScaler`** (with gradient clipping and FP32 master weights / loss accumulation).
  - **No FlashAttention-2**: FA2 requires Ampere (`sm_80+`). Use PyTorch `scaled_dot_product_attention` with `mem_efficient` / `math` backends.
- **Compute Budget Math (1–2 GPU-hours on 1× V100 @ 35–40% MFU, ~45–50 TFLOPS FP16)**:
  - **1 GPU-hour**: $C \approx 1.6\text{–}1.8 \times 10^{17}$ FLOPs ($N \cdot D \approx 2.8 \times 10^{16}$) → Chinchilla-optimal **~38M params** on **~750M tokens**.
  - **2 GPU-hours**: $C \approx 3.2\text{–}3.6 \times 10^{17}$ FLOPs ($N \cdot D \approx 5.7 \times 10^{16}$) → Chinchilla-optimal **~53M params** on **~1.05B tokens**.
  - **Baseline target**: **~50M params** (Llama-style: RoPE, RMSNorm, SwiGLU, tied embeddings, 32k Polish BPE) trained for **~1.5h on 1× V100** (~0.8B–1.0B tokens).

---

## Corpus: SpeakLeash (Polish) & Anti-Leakage Split Design

- Accessed via the official `speakleash` Python package (`pip install speakleash`).
- **Operational note**: Initializing `Speakleash(cache_dir)` fetches manifests for all **838 datasets** (~1–2 min). Always point `Speakleash` to a **persistent cache directory** so manifests and `.jsonl.zst` archives are reused.
- **Target Competition Corpus Size**:
  - **`train`**: **~3.0B tokens** (~14B chars, ~5.5 GB compressed) — 3×–4× larger than a 1–2h V100 run so students can perform quality filtering, domain reweighting, and curriculum learning without running out of unique tokens, while staying fast to download and tokenize.
  - **`val`** (public): **~15M tokens** (~70M chars, ~30 MB compressed), document-level stratified across all 7 domains (~5–10s eval on 1× V100).
  - **`test_id`** (instructor-private): **~20M tokens** (~95M chars, ~40 MB compressed), document-level stratified across all 7 domains.
  - **`test_ood`** (instructor-private): **~15M tokens** (~70M chars, ~30 MB compressed), drawn from **secretly held-out SpeakLeash sources** (never committed to the public repo) + optional fresh post-SpeakLeash Polish text.

### Anti-Leakage / Test-Set Security (Even When Students Know It Is SpeakLeash)

1. **Secret-salt subsampling with large discarded decoy pool**: For every source dataset, `train`, `val`, and `test_id` are assigned via `HMAC-SHA256(secret_salt, doc_hash)`, while **50–90% of the source dataset is discarded into an unused pool**. Even if a student downloads the original SpeakLeash datasets and subtracts `train ∪ val`, >95% of the remainder is unused decoy documents — `test_id` cannot be isolated without the secret salt.
2. **Metadata scrubbing**: Replace exact SpeakLeash dataset names with coarse domain labels (`web`, `encyclopedia`, `formal`, `conversational`, `academic`, `news`, `prose`) and shuffle documents before publishing `train`/`val`.
3. **Private OOD config**: Keep the list of `test_ood` SpeakLeash dataset names (chosen out of 838) and the `secret_salt` in an instructor-only private config file (`.gitignore`d, never published to the student repo). Optionally include a small `test_fresh` slice of recent Polish public-domain text (2025–2026) absent from SpeakLeash entirely.
4. **Deduplication & decontamination**: Exact normalized SHA-256 deduplication across all splits + n-gram/MinHash decontamination removing any `train` doc overlapping with `val`/`test`.

---

## Evaluation & Hall of Fame

- **Primary Metric**: **Bits Per Byte (BPB)** on private `test_id` and `test_ood` (plus combined macro-domain BPB):
  $$\text{BPB} = \frac{\sum \text{NLL}_{\text{nats}}}{\text{num\_utf8\_bytes} \cdot \ln(2)}$$
  Evaluated via strided sliding-window NLL so models with different context lengths are scored fairly.
- **Tokenizer Integrity Checks**:
  - Track `<unk>` token rate and UTF-8 roundtrip fidelity; flag/reject lossy tokenizers that drop characters or emit excessive `<unk>` tokens to game BPB.
- **Secondary Metrics & Metadata**:
  - Per-domain BPB breakdown (`web`, `encyclopedia`, `formal`, `conversational`, `academic`, `news`, `prose`, `ood`).
  - Parameter count (total & non-embedding), vocab size, context length, reported Ares GPU-hours, and measured inference throughput (tokens/s).

---

## Planned Repository Structure

```text
cl-competition/
├── AGENTS.md                 # Project context & conventions (this file)
├── pyproject.toml            # Python dependencies (managed with uv)
├── configs/
│   ├── dataset_mix.yaml      # Public domain mix & split target sizes (no secrets)
│   ├── private_eval.example.yaml  # Template for instructor-only salt & OOD sources
│   └── baseline_50m.yaml     # Baseline 50M Llama-style model & 1.5h V100 config
├── data/                     # SpeakLeash download, dedup, salted split, HF upload
├── baseline/                 # From-scratch PyTorch/HF trainer, tokenizer trainer, Ares Slurm scripts
├── eval/                     # Standardized BPB evaluator (HF AutoModelForCausalLM)
└── hall_of_fame/             # Submission registry, leaderboard generator & comparison report
```

---

## Coding Conventions

- Python 3.10+ (compatible with Ares HPC modules / `uv` virtualenvs).
- Deterministic pipelines (explicit seeds, HMAC/hash-based splitting).
- Never commit secrets (`private_eval.yaml`, `SPLIT_SALT`), raw datasets, or large checkpoints to git.
- Avoid hardcoding Ares paths; configure via environment variables or YAML configs (`DATA_DIR`, `OUTPUT_DIR`, `CACHE_DIR`).
