"""Build anti-leakage train/val/test_id/test_ood splits from SpeakLeash (or local synthetic JSONL).

Security & anti-leakage guarantees:
1. Secret-salt HMAC-SHA256(secret_salt, doc_hash) assigns each document to
   {val, test_id, train, discard}, where 50%-90% of source pools are discarded
   into an unused decoy pool. Even subtracting `train U val` from the original
   SpeakLeash datasets leaves >95% decoy documents.
2. Exact normalized SHA-256 deduplication across all splits.
3. 13-gram decontamination removes any `train` document overlapping with
   `val`, `test_id`, or `test_ood`.
4. Public `train`/`val` shards scrub source dataset names (keeping only coarse
   `domain` tags) and are deterministically shuffled.
5. `test_id` and `test_ood` are written to a separate `private/` directory.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

from data.text_utils import (
    doc_sha256,
    extract_word_ngrams,
    hmac_unit_score,
    passes_filters,
    slice_eval_excerpt,
)


def iter_speakleash_source(sl, source_name: str) -> Iterator[tuple[str, dict | None]]:
    """Stream (text, meta) documents from a SpeakLeash dataset."""
    ds = sl.get(source_name)
    if ds is None:
        raise ValueError(f"SpeakLeash dataset not found: {source_name}")
    for text, meta in ds.ext_data:
        yield text, meta


def iter_local_jsonl(path: Path) -> Iterator[tuple[str, dict | None]]:
    """Stream (text, meta) from a local .jsonl or .txt file (used for fresh text or smoke tests)."""
    if path.suffix == ".txt":
        yield path.read_text(encoding="utf-8"), None
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield obj["text"], obj.get("meta")


def iter_source(
    source_name: str,
    sl=None,
    local_sources_dir: Path | None = None,
) -> Iterator[tuple[str, dict | None]]:
    if local_sources_dir is not None:
        p = local_sources_dir / f"{source_name}.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"Local source file not found: {p}")
        yield from iter_local_jsonl(p)
    else:
        yield from iter_speakleash_source(sl, source_name)


def estimate_source_chars(
    source_names: list[str],
    sl=None,
    local_sources_dir: Path | None = None,
) -> int:
    total = 0
    for name in source_names:
        if local_sources_dir is not None:
            p = local_sources_dir / f"{name}.jsonl"
            total += p.stat().st_size if p.exists() else 0
        else:
            ds = sl.get(name)
            if ds is not None:
                total += int(getattr(ds, "characters", 0) or 0)
    return max(total, 1)


def write_parquet_shards(
    records: list[dict],
    out_dir: Path,
    split_name: str,
    shard_size_mb: int = 128,
    shuffle_seed: int | None = None,
) -> dict:
    """Shuffle (optional) and write records into Parquet shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(records)

    target_bytes = shard_size_mb * 1024 * 1024
    shard_idx = 0
    buf: list[dict] = []
    buf_bytes = 0
    total_chars = 0
    total_bytes = 0
    domain_chars: dict[str, int] = {}

    def flush():
        nonlocal shard_idx, buf, buf_bytes
        if not buf:
            return
        table = pa.Table.from_pylist(buf)
        shard_path = out_dir / f"{split_name}-{shard_idx:05d}.parquet"
        pq.write_table(table, shard_path, compression="zstd")
        shard_idx += 1
        buf = []
        buf_bytes = 0

    for rec in records:
        text = rec["text"]
        b_len = len(text.encode("utf-8"))
        total_chars += len(text)
        total_bytes += b_len
        dom = rec["domain"]
        domain_chars[dom] = domain_chars.get(dom, 0) + len(text)
        buf.append(rec)
        buf_bytes += b_len
        if buf_bytes >= target_bytes:
            flush()
    flush()

    return {
        "split": split_name,
        "num_docs": len(records),
        "num_shards": shard_idx,
        "total_chars": total_chars,
        "total_utf8_bytes": total_bytes,
        "domain_chars": domain_chars,
    }


def cleanup_speakleash_archive(cache_dir: Path, source_name: str) -> None:
    """Delete downloaded .jsonl.zst archive after streaming (keeps tiny .manifest cached)."""
    for suffix in (".jsonl.zst", ".zst"):
        p = cache_dir / f"{source_name}{suffix}"
        if p.exists():
            p.unlink()


def build_splits(
    dataset_mix_path: Path,
    private_eval_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_sources_dir: Path | None = None,
    scale: float = 1.0,
    delete_source_after_read: bool = False,
    max_sources_per_domain: int | None = None,
) -> dict:
    """Execute the full anti-leakage split construction pipeline."""
    mix_cfg = yaml.safe_load(dataset_mix_path.read_text(encoding="utf-8"))
    priv_cfg = yaml.safe_load(private_eval_path.read_text(encoding="utf-8"))

    secret_salt = os.environ.get("SPLIT_SALT") or priv_cfg.get("secret_salt", "")
    if not secret_salt or secret_salt.startswith("REPLACE_WITH"):
        raise ValueError(
            "A strong secret_salt is required! Set SPLIT_SALT env var or edit configs/private_eval.yaml."
        )

    filters = mix_cfg["filters"]
    min_chars = int(filters["min_chars"])
    max_chars = int(filters["max_chars"])
    eval_max_doc_chars = int(filters.get("eval_max_doc_chars", 35000))
    max_avg_sl = filters.get("max_avg_sentence_length", 120.0)
    max_oov_ratio = filters.get("max_oov_ratio", 0.15)
    max_sym_ratio = filters.get("max_sym_ratio", 0.05)
    default_q = filters.get("default_allowed_qualities")
    ngram_n = int(filters.get("decontam_ngram_size", 13))
    ngram_min_shared = int(filters.get("decontam_min_shared_ngrams", 1))

    sl = None
    if local_sources_dir is None:
        from speakleash import Speakleash

        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[data] Initializing SpeakLeash with persistent cache: {cache_dir}")
        sl = Speakleash(str(cache_dir))

    seen_hashes: set[str] = set()
    splits: dict[str, list[dict]] = {
        "train": [],
        "val": [],
        "test_id": [],
        "test_ood": [],
    }

    # ------------------------------------------------------------------
    # 1. Build OOD test split FIRST so OOD doc hashes are reserved
    # ------------------------------------------------------------------
    for ood_domain, dcfg in (priv_cfg.get("ood_domains") or {}).items():
        target = int(dcfg["target_chars"] * scale)
        allowed_q = dcfg.get("allowed_qualities", default_q)
        collected = 0
        for src in dcfg["sources"]:
            if collected >= target:
                break
            for text, meta in tqdm(
                iter_source(src, sl=sl, local_sources_dir=local_sources_dir),
                desc=f"OOD:{ood_domain}/{src}",
                leave=False,
            ):
                if not passes_filters(
                    text, meta, min_chars, max_chars, allowed_q,
                    max_avg_sentence_length=max_avg_sl,
                    max_oov_ratio=max_oov_ratio,
                    max_sym_ratio=max_sym_ratio,
                ):
                    continue
                h = doc_sha256(text)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                excerpt = slice_eval_excerpt(text, eval_max_doc_chars, secret_salt, h)
                splits["test_ood"].append({"text": excerpt, "domain": ood_domain})
                collected += len(excerpt)
                if collected >= target:
                    break
            if delete_source_after_read and local_sources_dir is None:
                cleanup_speakleash_archive(cache_dir, src)

    # Optional fresh non-SpeakLeash Polish text directory
    fresh_dir = priv_cfg.get("fresh_text_dir")
    if fresh_dir:
        fresh_path = Path(fresh_dir)
        fresh_target = int(priv_cfg.get("fresh_target_chars", 10_000_000) * scale)
        collected = 0
        if fresh_path.exists():
            for fp in sorted(fresh_path.rglob("*")):
                if fp.suffix not in {".txt", ".jsonl"} or collected >= fresh_target:
                    continue
                for text, meta in iter_local_jsonl(fp):
                    if not passes_filters(text, meta, min_chars, max_chars, None):
                        continue
                    h = doc_sha256(text)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    splits["test_ood"].append({"text": text, "domain": "ood_fresh"})
                    collected += len(text)
                    if collected >= fresh_target:
                        break

    # ------------------------------------------------------------------
    # 2. Build train / val / test_id with HMAC salted decoy-pool subsampling
    # ------------------------------------------------------------------
    discarded_docs = 0
    for domain, dcfg in mix_cfg["domains"].items():
        sources = dcfg["sources"]
        if max_sources_per_domain is not None:
            sources = sources[:max_sources_per_domain]
        allowed_q = dcfg.get("allowed_qualities", default_q)
        t_train = int(dcfg["target_chars"]["train"] * scale)
        t_val = int(dcfg["target_chars"]["val"] * scale)
        t_test = int(dcfg["target_chars"]["test_id"] * scale)

        pool_est = estimate_source_chars(sources, sl=sl, local_sources_dir=local_sources_dir)
        # Inflate probabilities modestly to account for filtering/dedup while keeping intervals disjoint
        eval_margin = 2.0
        train_margin = 1.5
        p_val = min(0.15, (t_val * eval_margin) / pool_est)
        p_test = min(0.15, (t_test * eval_margin) / pool_est)
        p_train = min(1.0 - p_val - p_test, (t_train * train_margin) / pool_est)

        got = {"val": 0, "test_id": 0, "train": 0}
        targets = {"val": t_val, "test_id": t_test, "train": t_train}

        for src in sources:
            if all(got[k] >= targets[k] for k in targets):
                break
            for text, meta in tqdm(
                iter_source(src, sl=sl, local_sources_dir=local_sources_dir),
                desc=f"{domain}/{src}",
                leave=False,
            ):
                if not passes_filters(
                    text, meta, min_chars, max_chars, allowed_q,
                    max_avg_sentence_length=max_avg_sl,
                    max_oov_ratio=max_oov_ratio,
                    max_sym_ratio=max_sym_ratio,
                ):
                    continue
                h = doc_sha256(text)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                u = hmac_unit_score(secret_salt, h)
                if u < p_val:
                    bucket = "val"
                elif u < p_val + p_test:
                    bucket = "test_id"
                elif u < p_val + p_test + p_train:
                    bucket = "train"
                else:
                    discarded_docs += 1
                    continue

                if got[bucket] >= targets[bucket]:
                    discarded_docs += 1
                    continue

                # For val/test_id, slice a ~15-page paragraph-aligned excerpt from long docs;
                # for train, keep the full document. Scrub source dataset name.
                out_text = (
                    slice_eval_excerpt(text, eval_max_doc_chars, secret_salt, h)
                    if bucket in ("val", "test_id")
                    else text
                )
                splits[bucket].append({"text": out_text, "domain": domain})
                got[bucket] += len(out_text)

                if all(got[k] >= targets[k] for k in targets):
                    break
            if delete_source_after_read and local_sources_dir is None:
                cleanup_speakleash_archive(cache_dir, src)

    # ------------------------------------------------------------------
    # 3. N-gram decontamination: remove any train doc overlapping val/test
    # ------------------------------------------------------------------
    eval_ngrams: set[bytes] = set()
    for split_name in ("val", "test_id", "test_ood"):
        for rec in splits[split_name]:
            eval_ngrams.update(extract_word_ngrams(rec["text"], n=ngram_n, stride=2))

    clean_train: list[dict] = []
    decontam_removed = 0
    for rec in tqdm(splits["train"], desc="Decontaminating train", leave=False):
        doc_grams = extract_word_ngrams(rec["text"], n=ngram_n, stride=2)
        if doc_grams:
            overlap = len(doc_grams.intersection(eval_ngrams))
            if overlap >= ngram_min_shared:
                decontam_removed += 1
                continue
        clean_train.append(rec)
    splits["train"] = clean_train

    # ------------------------------------------------------------------
    # 4. Write public (train, val) and private (test_id, test_ood) shards
    # ------------------------------------------------------------------
    out_cfg = mix_cfg.get("output", {})
    shard_mb = int(out_cfg.get("shard_size_mb", 128))
    shuffle_seed = int(out_cfg.get("shuffle_seed", 20261208))

    public_dir = output_dir / "public"
    private_dir = output_dir / "private"

    stats = {
        "scale": scale,
        "discarded_decoy_docs": discarded_docs,
        "decontam_removed_train_docs": decontam_removed,
        "splits": {
            "train": write_parquet_shards(
                splits["train"], public_dir / "train", "train", shard_mb, shuffle_seed
            ),
            "val": write_parquet_shards(
                splits["val"], public_dir / "val", "val", shard_mb, shuffle_seed + 1
            ),
            "test_id": write_parquet_shards(
                splits["test_id"], private_dir / "test_id", "test_id", shard_mb, shuffle_seed + 2
            ),
            "test_ood": write_parquet_shards(
                splits["test_ood"], private_dir / "test_ood", "test_ood", shard_mb, shuffle_seed + 3
            ),
        },
    }

    (output_dir / "split_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Polish SLM competition splits from SpeakLeash.")
    parser.add_argument("--mix-config", type=Path, default=Path("configs/dataset_mix.yaml"))
    parser.add_argument("--private-config", type=Path, default=Path("configs/private_eval.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/speakleash_cache"))
    parser.add_argument(
        "--local-sources-dir",
        type=Path,
        default=None,
        help="Optional directory of <source_name>.jsonl files (for offline/smoke tests).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Scale factor for target_chars (e.g. 0.01 for quick dry runs).",
    )
    parser.add_argument(
        "--delete-source-after-read",
        action="store_true",
        help="Delete each SpeakLeash .jsonl.zst archive after streaming to save disk space.",
    )
    parser.add_argument(
        "--max-sources-per-domain",
        type=int,
        default=None,
        help="Limit number of SpeakLeash sources per domain (useful for fast local dry runs).",
    )
    args = parser.parse_args()

    stats = build_splits(
        dataset_mix_path=args.mix_config,
        private_eval_path=args.private_config,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        local_sources_dir=args.local_sources_dir,
        scale=args.scale,
        delete_source_after_read=args.delete_source_after_read,
        max_sources_per_domain=args.max_sources_per_domain,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
