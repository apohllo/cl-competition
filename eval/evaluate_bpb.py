"""Standardized Bits Per Byte (BPB) evaluator for HuggingFace Causal LMs.

Fair across custom tokenizers and varying context lengths:
- Computes exact UTF-8 byte counts on raw evaluation documents.
- Uses strided sliding-window NLL accumulation in FP32.
- Runs tokenizer integrity checks (<unk> rate & UTF-8 roundtrip ratio) to prevent BPB gaming.
- Reports overall & per-domain BPB on `test_id` and `test_ood`, plus combined score.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

LN2 = math.log(2.0)


def load_parquet_split(split_dir: Path, max_docs_per_domain: int | None = None) -> dict[str, list[str]]:
    """Load documents grouped by `domain` from Parquet shards."""
    shards = sorted(split_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found in {split_dir}")
    by_domain: dict[str, list[str]] = defaultdict(list)
    for shard in shards:
        table = pq.read_table(shard, columns=["text", "domain"])
        for text, domain in zip(table.column("text").to_pylist(), table.column("domain").to_pylist()):
            if not text:
                continue
            if max_docs_per_domain is not None and len(by_domain[domain]) >= max_docs_per_domain:
                continue
            by_domain[domain].append(text)
    return dict(by_domain)


def check_tokenizer_integrity(tokenizer, sample_texts: list[str]) -> dict:
    """Detect lossy tokenizers (excessive <unk> or dropped characters) that could game BPB."""
    probe = [
        "Zażółć gęślą jaźń! Światło księżyca odbija się w Wiśle — 2026 r.",
        *sample_texts[:50],
    ]
    unk_id = tokenizer.unk_token_id
    total_tokens = 0
    unk_tokens = 0
    orig_chars = 0
    dec_chars = 0

    for text in probe:
        ids = tokenizer.encode(text, add_special_tokens=False)
        total_tokens += len(ids)
        if unk_id is not None:
            unk_tokens += sum(1 for i in ids if i == unk_id)
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        orig_chars += len(text)
        dec_chars += len(decoded)

    unk_rate = unk_tokens / max(1, total_tokens)
    roundtrip_ratio = dec_chars / max(1, orig_chars)
    passed = (unk_rate <= 0.005) and (0.95 <= roundtrip_ratio <= 1.05)

    return {
        "unk_rate": round(unk_rate, 6),
        "roundtrip_char_ratio": round(roundtrip_ratio, 4),
        "integrity_passed": passed,
    }


@torch.no_grad()
def score_domain_bpb(
    model,
    tokenizer,
    texts: list[str],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_length: int,
    stride: int,
) -> dict:
    """Compute exact strided sliding-window NLL (nats) and BPB over a list of documents."""
    eos_id = tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id

    total_nll_nats = 0.0
    total_utf8_bytes = 0
    total_scored_tokens = 0
    t0 = time.time()

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        if bos_id is not None:
            seq = [bos_id] + ids
        else:
            seq = ids
        if eos_id is not None:
            seq = seq + [eos_id]
        if len(seq) < 2:
            continue

        total_utf8_bytes += len(text.encode("utf-8"))
        input_ids = torch.tensor([seq], dtype=torch.long)
        seq_len = input_ids.size(1)

        prev_end = 0
        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            trg_len = end - prev_end  # Number of newly scored tokens in this window
            chunk = input_ids[:, begin:end].to(device)
            if chunk.size(1) < 2:
                break

            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(input_ids=chunk).logits
            else:
                logits = model(input_ids=chunk).logits

            # Shift logits & targets for causal next-token prediction in FP32
            shift_logits = logits[:, :-1, :].float()
            shift_labels = chunk[:, 1:]

            # Only score the last `trg_len` positions (avoiding double-counting overlap)
            # For the very first window (begin == 0), score all positions [0 .. end-2]
            if begin == 0:
                score_start = 0
            else:
                score_start = max(0, shift_labels.size(1) - trg_len)

            sel_logits = shift_logits[:, score_start:, :].contiguous()
            sel_labels = shift_labels[:, score_start:].contiguous()

            nll = F.cross_entropy(
                sel_logits.view(-1, sel_logits.size(-1)),
                sel_labels.view(-1),
                reduction="sum",
            )
            total_nll_nats += float(nll.item())
            total_scored_tokens += int(sel_labels.numel())

            prev_end = end
            if end == seq_len:
                break

    elapsed = time.time() - t0
    bpb = total_nll_nats / max(total_utf8_bytes * LN2, 1e-12)
    token_ppl = math.exp(min(total_nll_nats / max(1, total_scored_tokens), 20.0))

    return {
        "bpb": round(bpb, 5),
        "token_ppl": round(token_ppl, 3),
        "total_nll_nats": round(total_nll_nats, 2),
        "total_utf8_bytes": total_utf8_bytes,
        "total_scored_tokens": total_scored_tokens,
        "num_docs": len(texts),
        "eval_sec": round(elapsed, 2),
    }


def evaluate_submission(
    model_path_or_repo: str,
    test_dir: Path,
    revision: str | None = None,
    max_ctx: int = 1024,
    max_docs_per_domain: int | None = None,
    trust_remote_code: bool = False,
    mode: str = "test",
) -> dict:
    """Evaluate a HuggingFace AutoModelForCausalLM + AutoTokenizer.

    `mode="val"` evaluates only the public `val` split (for the live competition HoF).
    `mode="test"` evaluates private `test_id` and `test_ood` (for final grading).
    """
    if mode not in ("val", "test"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'val' or 'test')")
    target_splits = ("val",) if mode == "val" else ("test_id", "test_ood")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else None

    print(f"[eval] Loading {model_path_or_repo} (revision={revision}) on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path_or_repo,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_repo,
        revision=revision,
        trust_remote_code=trust_remote_code,
        torch_dtype=amp_dtype if amp_dtype is not None else torch.float32,
    ).to(device)
    model.eval()

    model_max_pos = int(
        getattr(model.config, "max_position_embeddings", None)
        or getattr(model.config, "n_positions", None)
        or max_ctx
    )
    window_len = min(model_max_pos, max_ctx)
    stride = max(1, window_len // 2)

    total_params = sum(p.numel() for p in model.parameters())
    non_emb_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if "embed" not in n.lower() and "lm_head" not in n.lower() and "wte" not in n.lower()
    )

    split_results: dict[str, dict] = {}
    sample_texts_for_integrity: list[str] = []
    total_tokens_all = 0
    total_eval_sec = 0.0

    for split_name in target_splits:
        split_path = test_dir / split_name
        if not split_path.exists():
            continue
        by_domain = load_parquet_split(split_path, max_docs_per_domain=max_docs_per_domain)
        if not sample_texts_for_integrity:
            for docs in by_domain.values():
                sample_texts_for_integrity.extend(docs[:10])

        per_domain: dict[str, dict] = {}
        split_nll = 0.0
        split_bytes = 0

        for domain, docs in tqdm(sorted(by_domain.items()), desc=f"Eval {split_name}", leave=False):
            res = score_domain_bpb(
                model=model,
                tokenizer=tokenizer,
                texts=docs,
                device=device,
                amp_dtype=amp_dtype,
                max_length=window_len,
                stride=stride,
            )
            per_domain[domain] = res
            split_nll += res["total_nll_nats"]
            split_bytes += res["total_utf8_bytes"]
            total_tokens_all += res["total_scored_tokens"]
            total_eval_sec += res["eval_sec"]

        micro_bpb = split_nll / max(split_bytes * LN2, 1e-12)
        macro_bpb = sum(v["bpb"] for v in per_domain.values()) / max(1, len(per_domain))
        split_results[split_name] = {
            "micro_bpb": round(micro_bpb, 5),
            "macro_bpb": round(macro_bpb, 5),
            "total_utf8_bytes": split_bytes,
            "per_domain": per_domain,
        }

    integrity = check_tokenizer_integrity(tokenizer, sample_texts_for_integrity)

    if mode == "val":
        val_bpb = split_results.get("val", {}).get("macro_bpb")
        return {
            "mode": "val",
            "model": model_path_or_repo,
            "revision": revision,
            "architecture": type(model).__name__,
            "total_params": total_params,
            "non_embedding_params": non_emb_params,
            "vocab_size": len(tokenizer),
            "eval_window_len": window_len,
            "primary_bpb": val_bpb,
            "val_bpb": val_bpb,
            "combined_bpb": val_bpb,
            "test_id_bpb": None,
            "test_ood_bpb": None,
            "eval_tokens_per_sec": round(total_tokens_all / max(total_eval_sec, 1e-6), 1),
            "tokenizer_integrity": integrity,
            "splits": split_results,
        }

    id_bpb = split_results.get("test_id", {}).get("macro_bpb")
    ood_bpb = split_results.get("test_ood", {}).get("macro_bpb")
    if id_bpb is not None and ood_bpb is not None:
        combined_bpb = round(0.5 * id_bpb + 0.5 * ood_bpb, 5)
    else:
        combined_bpb = id_bpb if id_bpb is not None else ood_bpb

    return {
        "mode": "test",
        "model": model_path_or_repo,
        "revision": revision,
        "architecture": type(model).__name__,
        "total_params": total_params,
        "non_embedding_params": non_emb_params,
        "vocab_size": len(tokenizer),
        "eval_window_len": window_len,
        "primary_bpb": combined_bpb,
        "val_bpb": None,
        "combined_bpb": combined_bpb,
        "test_id_bpb": id_bpb,
        "test_ood_bpb": ood_bpb,
        "eval_tokens_per_sec": round(total_tokens_all / max(total_eval_sec, 1e-6), 1),
        "tokenizer_integrity": integrity,
        "splits": split_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a HF Causal LM using Bits Per Byte (BPB).")
    parser.add_argument("--model", type=str, required=True, help="Local path or HuggingFace repo_id")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed/private"))
    parser.add_argument("--mode", choices=["val", "test"], default="test", help="Evaluate 'val' (public) or 'test' (private ID+OOD)")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--max-ctx", type=int, default=1024)
    parser.add_argument("--max-docs-per-domain", type=int, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    result = evaluate_submission(
        model_path_or_repo=args.model,
        test_dir=args.test_dir,
        revision=args.revision,
        max_ctx=args.max_ctx,
        max_docs_per_domain=args.max_docs_per_domain,
        trust_remote_code=args.trust_remote_code,
        mode=args.mode,
    )
    out_str = json.dumps(result, indent=2, ensure_ascii=False)
    print(out_str)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out_str, encoding="utf-8")


if __name__ == "__main__":
    main()
