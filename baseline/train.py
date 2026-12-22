"""From-scratch Llama-style Causal LM trainer tailored for Cyfronet Ares NVIDIA V100 (32GB).

Key V100 engineering choices:
- Uses FP16 autocast + GradScaler (V100 sm_70 has no native BF16 Tensor Cores).
- Uses PyTorch SDPA (`attn_implementation="sdpa"`, no FlashAttention-2 dependency).
- Initializes LlamaForCausalLM completely from scratch (no pretrained weights).
- Saves standard HuggingFace `AutoModelForCausalLM` + `AutoTokenizer` checkpoints
  ready for direct Hall of Fame evaluation or `huggingface_hub` upload.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from baseline.plot_progress import render_progress


class PackedMemmapDataset(Dataset):
    """Fixed-length contiguous blocks from a packed 1D token `.bin` memmap.

    Note: HuggingFace CausalLM models shift `labels` internally by 1 token,
    so we return unshifted `x` and pass `model(input_ids=x, labels=x)`.
    """

    def __init__(self, bin_path: Path, dtype: np.dtype, seq_len: int):
        self.data = np.memmap(bin_path, dtype=dtype, mode="r")
        self.seq_len = seq_len
        self.num_blocks = len(self.data) // seq_len

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len].astype(np.int64)
        return torch.from_numpy(chunk)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_val(
    model: LlamaForCausalLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_batches: int,
    bytes_per_token: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for i, x in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                out = model(input_ids=x, labels=x)
                loss = out.loss
        else:
            loss = model(input_ids=x, labels=x).loss
        total_loss += float(loss.item())
        n_batches += 1
    model.train()
    mean_loss = total_loss / max(1, n_batches)
    # Approximate BPB on packed val stream: nats/token / (bytes/token * ln(2))
    val_bpb = mean_loss / max(bytes_per_token * math.log(2.0), 1e-8)
    return {
        "val_loss": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(mean_loss, 20.0)), 2),
        "val_bpb_est": round(val_bpb, 4),
    }


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": float(cfg["weight_decay"])},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=float(cfg["learning_rate"]),
        betas=(float(cfg.get("adam_beta1", 0.9)), float(cfg.get("adam_beta2", 0.95))),
        eps=float(cfg.get("adam_eps", 1e-8)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train from-scratch Polish Small LM baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_50m.yaml"))
    parser.add_argument("--tokenized-dir", type=Path, default=Path("outputs/tokenized"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("outputs/baseline-tokenizer"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline-50m"))
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps from config")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override warmup_steps from config")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override learning_rate from config")
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Initialize model weights from a previous HF checkpoint dir (starts fresh optimizer/LR at step 0).",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to checkpoint dir, or 'auto' to resume from latest checkpoint-* in output-dir.",
    )
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo_id to push final model")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    mcfg = dict(cfg["model"])

    if args.max_steps is not None:
        tcfg["max_steps"] = args.max_steps
    if args.warmup_steps is not None:
        tcfg["warmup_steps"] = args.warmup_steps
    if args.learning_rate is not None:
        tcfg["learning_rate"] = args.learning_rate
    if args.micro_batch_size is not None:
        tcfg["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        tcfg["grad_accum_steps"] = args.grad_accum_steps
    if args.seq_len is not None:
        tcfg["seq_len"] = args.seq_len
        mcfg["max_position_embeddings"] = max(int(mcfg["max_position_embeddings"]), args.seq_len)

    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prec = str(tcfg.get("precision", "fp16")).lower()
    if device.type != "cuda":
        amp_dtype = None
        use_scaler = False
    elif prec == "fp16":
        amp_dtype = torch.float16
        use_scaler = True
    elif prec == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    else:
        amp_dtype = None
        use_scaler = False

    # Load tokenizer & tokenized metadata
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
    meta = json.loads((args.tokenized_dir / "meta.json").read_text(encoding="utf-8"))
    dtype = np.dtype(meta["dtype"])

    mcfg["vocab_size"] = len(tokenizer)
    mcfg["bos_token_id"] = tokenizer.bos_token_id
    mcfg["eos_token_id"] = tokenizer.eos_token_id
    mcfg["pad_token_id"] = tokenizer.pad_token_id
    mcfg.pop("architectures", None)

    # Initialize completely from scratch (or warm-start from a previous competition run via --init-from)
    if args.init_from:
        print(f"[train] Initializing weights from previous run checkpoint: {args.init_from}", flush=True)
        model = LlamaForCausalLM.from_pretrained(
            args.init_from, attn_implementation="sdpa", use_kernels=False
        ).to(device)
    else:
        llama_cfg = LlamaConfig(**mcfg)
        llama_cfg._attn_implementation = "sdpa"
        model = LlamaForCausalLM(llama_cfg).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    non_emb_params = sum(
        p.numel() for n, p in model.named_parameters() if "embed_tokens" not in n and "lm_head" not in n
    )
    print(
        f"[train] From-scratch LlamaForCausalLM | total_params={total_params:,} "
        f"(non_emb={non_emb_params:,}) | device={device} | precision={amp_dtype or 'fp32'}",
        flush=True,
    )

    seq_len = int(tcfg["seq_len"])
    micro_bs = int(tcfg["micro_batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    max_steps = int(tcfg["max_steps"])
    num_workers = int(tcfg.get("num_workers", 2)) if device.type == "cuda" else 0

    train_ds = PackedMemmapDataset(args.tokenized_dir / "train.bin", dtype=dtype, seq_len=seq_len)
    val_ds = PackedMemmapDataset(args.tokenized_dir / "val.bin", dtype=dtype, seq_len=seq_len)
    if len(train_ds) == 0:
        raise ValueError("train.bin has fewer tokens than seq_len + 1.")

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_bs,
        shuffle=True,
        drop_last=len(train_ds) >= micro_bs,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=micro_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = build_optimizer(model, tcfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    val_bpt = float(meta["splits"].get("val", {}).get("bytes_per_token", 4.7))

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    # Optional resume from checkpoint-<step>
    resume_dir: Path | None = None
    if args.resume_from == "auto":
        ckpts = sorted(
            (p for p in args.output_dir.glob("checkpoint-*") if p.is_dir() and (p / "trainer_state.pt").exists()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if ckpts:
            resume_dir = ckpts[-1]
    elif args.resume_from:
        resume_dir = Path(args.resume_from)

    if resume_dir is not None and (resume_dir / "trainer_state.pt").exists():
        print(f"[train] Resuming from {resume_dir}...", flush=True)
        model = LlamaForCausalLM.from_pretrained(
            str(resume_dir), attn_implementation="sdpa", use_kernels=False
        ).to(device)
        optimizer = build_optimizer(model, tcfg)
        state = torch.load(resume_dir / "trainer_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        if use_scaler and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_step = int(state.get("step", 0))
        tokens_seen = int(state.get("tokens_seen", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        print(f"[train] Resumed at step {start_step}/{max_steps} (tokens_seen={tokens_seen:,})", flush=True)

    keep_last_ckpts = int(tcfg.get("keep_last_checkpoints", 2))
    model.train()
    train_iter = iter(train_loader)
    t0 = time.time()
    session_tokens = 0

    for step in range(start_step, max_steps):
        lr = get_lr(
            step=step,
            warmup_steps=int(tcfg["warmup_steps"]),
            max_steps=max_steps,
            max_lr=float(tcfg["learning_rate"]),
            min_lr=float(tcfg["min_learning_rate"]),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(grad_accum):
            try:
                x = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x = next(train_iter)

            x = x.to(device, non_blocking=True)
            tokens_seen += x.numel()
            session_tokens += x.numel()

            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    loss = model(input_ids=x, labels=x).loss / grad_accum
                scaler.scale(loss).backward()
            else:
                loss = model(input_ids=x, labels=x).loss / grad_accum
                loss.backward()
            accum_loss += float(loss.item())

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"])))
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step_num = step + 1
        if step_num % int(tcfg.get("log_interval", 10)) == 0 or step_num == start_step + 1 or step_num == max_steps:
            elapsed = time.time() - t0
            tok_s = session_tokens / max(elapsed, 1e-6)
            done_steps = step_num - start_step
            eta_sec = (elapsed / max(1, done_steps)) * (max_steps - step_num)
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            rec = {
                "step": step_num,
                "train_loss": round(accum_loss, 4),
                "lr": round(lr, 7),
                "grad_norm": round(grad_norm, 3),
                "tokens_seen": tokens_seen,
                "tok_per_sec": round(tok_s, 1),
                "elapsed_sec": round(elapsed, 1),
                "eta_min": round(eta_sec / 60.0, 1),
                "vram_gb": round(vram_gb, 2),
            }
            pct = 100.0 * step_num / max_steps
            print(
                f"step {step_num:5d}/{max_steps} ({pct:5.1f}%) | loss={rec['train_loss']:.4f} | "
                f"lr={lr:.2e} | gn={grad_norm:.2f} | tok/s={tok_s:,.0f} | "
                f"vram={vram_gb:.1f}GB | eta={eta_sec/60.0:.1f}m",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if (
            len(val_ds) > 0
            and (step_num % int(tcfg.get("eval_interval", 250)) == 0 or step_num == max_steps)
        ):
            val_metrics = evaluate_val(
                model=model,
                val_loader=val_loader,
                device=device,
                amp_dtype=amp_dtype,
                max_batches=int(tcfg.get("eval_max_batches", 64)),
                bytes_per_token=val_bpt,
            )
            print(f"  [val @ step {step_num}] {val_metrics}", flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step_num, **val_metrics}) + "\n")
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                best_dir = args.output_dir / "best"
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))
            render_progress(log_path, out_dir=args.output_dir)

        if step_num % int(tcfg.get("save_interval", 500)) == 0:
            ckpt_dir = args.output_dir / f"checkpoint-{step_num}"
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            torch.save(
                {
                    "step": step_num,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val_loss,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else None,
                },
                ckpt_dir / "trainer_state.pt",
            )
            print(f"  [ckpt] Saved {ckpt_dir}", flush=True)
            if keep_last_ckpts > 0:
                import shutil

                old_ckpts = sorted(
                    (p for p in args.output_dir.glob("checkpoint-*") if p.is_dir()),
                    key=lambda p: int(p.name.split("-")[-1]),
                )
                for old in old_ckpts[:-keep_last_ckpts]:
                    shutil.rmtree(old, ignore_errors=True)

    # Save final HuggingFace model + tokenizer + training summary
    total_sec = time.time() - t0
    final_dir = args.output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "run_name": cfg.get("run_name", "baseline"),
        "from_scratch": True,
        "total_params": total_params,
        "non_embedding_params": non_emb_params,
        "vocab_size": len(tokenizer),
        "seq_len": seq_len,
        "max_steps": max_steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(total_sec, 2),
        "gpu_hours": round(total_sec / 3600.0, 4) if device.type == "cuda" else 0.0,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "best_val_loss": None if math.isinf(best_val_loss) else round(best_val_loss, 4),
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] Done! Saved final HF model to {final_dir}")
    print(json.dumps(summary, indent=2))

    if args.push_to_hub:
        print(f"[train] Pushing final model + tokenizer to HuggingFace Hub: {args.push_to_hub}")
        model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
