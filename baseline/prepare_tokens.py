"""Pre-tokenize train/val Parquet shards into packed numpy memmap `.bin` files.

Fast, streaming tokenization so the V100 training loop is never CPU-bound.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer


def tokenize_split(
    split_dir: Path,
    tokenizer,
    out_bin: Path,
    dtype: np.dtype,
    batch_size: int = 1024,
) -> dict:
    shards = sorted(split_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found in {split_dir}")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define an eos_token_id.")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    total_docs = 0
    total_utf8_bytes = 0

    with out_bin.open("wb") as f_out:
        for shard in tqdm(shards, desc=f"Tokenizing {split_dir.name}"):
            pf = pq.ParquetFile(shard)
            for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
                texts = [t for t in batch.column("text").to_pylist() if t]
                if not texts:
                    continue
                encoded = tokenizer(
                    texts,
                    add_special_tokens=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )["input_ids"]
                flat: list[int] = []
                for text, ids in zip(texts, encoded):
                    total_docs += 1
                    total_utf8_bytes += len(text.encode("utf-8"))
                    flat.extend(ids)
                    flat.append(eos_id)
                arr = np.asarray(flat, dtype=dtype)
                arr.tofile(f_out)
                total_tokens += len(arr)

    return {
        "bin_path": str(out_bin),
        "dtype": dtype.name,
        "num_docs": total_docs,
        "num_tokens": total_tokens,
        "total_utf8_bytes": total_utf8_bytes,
        "bytes_per_token": round(total_utf8_bytes / max(total_tokens, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize Parquet shards into packed .bin files.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/public"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tokenized"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
    dtype = np.dtype(np.uint16) if len(tokenizer) < 65535 else np.dtype(np.uint32)

    meta = {
        "tokenizer_dir": str(args.tokenizer_dir),
        "vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": dtype.name,
        "splits": {},
    }
    for split in ("train", "val"):
        split_dir = args.data_dir / split
        if split_dir.exists():
            meta["splits"][split] = tokenize_split(
                split_dir=split_dir,
                tokenizer=tokenizer,
                out_bin=args.output_dir / f"{split}.bin",
                dtype=dtype,
            )

    meta_path = args.output_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[prepare_tokens] Wrote {meta_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
