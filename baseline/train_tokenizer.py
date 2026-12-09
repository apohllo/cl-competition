"""Train a lossless Byte-Level BPE Polish tokenizer from scratch on the `train` split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast


def iter_parquet_texts(train_dir: Path, max_chars: int) -> Iterator[str]:
    """Stream text documents from Parquet shards up to `max_chars`."""
    shards = sorted(train_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found in {train_dir}")
    total_chars = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
            for text in batch.column("text").to_pylist():
                if not text:
                    continue
                yield text
                total_chars += len(text)
                if total_chars >= max_chars:
                    return


def train_bpe_tokenizer(
    train_dir: Path,
    output_dir: Path,
    vocab_size: int = 32768,
    min_frequency: int = 2,
    sample_chars: int = 300_000_000,
) -> Path:
    """Train a Byte-Level BPE tokenizer (0% <unk> rate, lossless UTF-8 roundtrip)."""
    special_tokens = ["<|bos|>", "<|eos|>", "<|pad|>"]

    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(
        f"[tokenizer] Training Byte-Level BPE (vocab={vocab_size}, sample_chars={sample_chars:,}) "
        f"from {train_dir}"
    )
    tok.train_from_iterator(iter_parquet_texts(train_dir, sample_chars), trainer=trainer)

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        clean_up_tokenization_spaces=False,
    )
    hf_tok.save_pretrained(str(output_dir))

    # Sanity check Polish diacritics roundtrip
    sample = "Zażółć gęślą jaźń! 123 — test polskiej tokenizacji."
    ids = hf_tok.encode(sample, add_special_tokens=False)
    decoded = hf_tok.decode(ids, skip_special_tokens=True)
    assert decoded == sample, f"Roundtrip mismatch: {decoded!r} != {sample!r}"
    print(
        f"[tokenizer] Saved to {output_dir} | vocab_size={len(hf_tok)} | "
        f"Polish roundtrip OK ({len(sample)} chars -> {len(ids)} tokens)"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a from-scratch Polish BPE tokenizer.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_50m.yaml"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/processed/public/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline-tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--sample-chars", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tcfg = cfg.get("tokenizer", {})
    vocab_size = args.vocab_size or int(tcfg.get("vocab_size", 32768))
    min_freq = int(tcfg.get("min_frequency", 2))
    sample_chars = args.sample_chars or int(tcfg.get("sample_chars", 300_000_000))

    train_bpe_tokenizer(
        train_dir=args.train_dir,
        output_dir=args.output_dir,
        vocab_size=vocab_size,
        min_frequency=min_freq,
        sample_chars=sample_chars,
    )


if __name__ == "__main__":
    main()
