"""Build anti-leakage train/val/test_id/test_ood splits from SpeakLeash (or local JSONL).

Concurrent architecture:
1. Parallel downloads (`--download-workers`, ThreadPoolExecutor) via Speakleash `check_file()`.
2. Parallel per-source streaming, quality_ai + linguistic filtering, SHA-256 hashing,
   HMAC-SHA256 decoy-pool bucketing, and eval excerpt slicing (`--workers`, ProcessPoolExecutor).
   Workers discard 50%-90% decoy documents immediately; the main process merges in deterministic
   source order to enforce exact cross-source dedup and per-domain char targets.
3. Parallel 13-gram decontamination (`fork` ProcessPoolExecutor sharing read-only `eval_ngrams`
   via copy-on-write) removing any `train` doc overlapping `val`, `test_id`, or `test_ood`.
4. Public `train`/`val` shards scrub source names (keeping only coarse `domain` tags) and are
   deterministically shuffled; `test_id`/`test_ood` are written to `private/`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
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

# Module-level globals populated before fork() for zero-copy decontamination workers
_SHARED_EVAL_NGRAMS: set[bytes] = set()
_SHARED_NGRAM_N: int = 13
_SHARED_NGRAM_MIN: int = 1


def iter_file_records(file_path: Path) -> Iterator[tuple[str, dict | None]]:
    """Stream (text, meta) from a SpeakLeash `.jsonl.zst` archive or local `.jsonl`/`.txt`."""
    name = file_path.name
    if name.endswith(".jsonl.zst") or name.endswith(".zst"):
        from lm_dataformat import Reader

        for text, meta in Reader(str(file_path)).stream_data(get_meta=True):
            yield text, meta
    elif file_path.suffix == ".txt":
        yield file_path.read_text(encoding="utf-8"), None
    else:
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                yield obj["text"], obj.get("meta")


def _process_ood_source_worker(task: dict) -> dict:
    """Worker: stream one OOD source file, filter, dedup locally, slice ~15-page excerpts."""
    file_path = Path(task["file_path"])
    ood_domain = task["domain"]
    target = task["target"]
    secret_salt = task["secret_salt"]
    fcfg = task["filters"]

    local_seen: set[str] = set()
    kept: list[tuple[str, str]] = []  # (doc_hash, excerpt)
    collected = 0

    for text, meta in iter_file_records(file_path):
        if not passes_filters(
            text,
            meta,
            fcfg["min_chars"],
            fcfg["max_chars"],
            task["allowed_qualities"],
            max_avg_sentence_length=fcfg["max_avg_sl"],
            max_oov_ratio=fcfg["max_oov_ratio"],
            max_sym_ratio=fcfg["max_sym_ratio"],
        ):
            continue
        h = doc_sha256(text)
        if h in local_seen:
            continue
        local_seen.add(h)
        excerpt = slice_eval_excerpt(text, fcfg["eval_max_doc_chars"], secret_salt, h)
        kept.append((h, excerpt))
        collected += len(excerpt)
        if collected >= target:
            break

    if task.get("delete_after_read") and file_path.name.endswith(".zst") and file_path.exists():
        file_path.unlink(missing_ok=True)

    return {"domain": ood_domain, "source": task["source"], "kept": kept}


def _process_id_source_worker(task: dict) -> dict:
    """Worker: stream one ID source file, filter, HMAC-bucket, drop decoy pool immediately."""
    file_path = Path(task["file_path"])
    domain = task["domain"]
    secret_salt = task["secret_salt"]
    fcfg = task["filters"]
    p_val = task["p_val"]
    p_test = task["p_test"]
    p_train = task["p_train"]
    targets = task["targets"]  # {"val": ..., "test_id": ..., "train": ...}

    local_seen: set[str] = set()
    buckets: dict[str, list[tuple[str, str]]] = {"val": [], "test_id": [], "train": []}
    got = {"val": 0, "test_id": 0, "train": 0}
    discarded = 0

    for text, meta in iter_file_records(file_path):
        if not passes_filters(
            text,
            meta,
            fcfg["min_chars"],
            fcfg["max_chars"],
            task["allowed_qualities"],
            max_avg_sentence_length=fcfg["max_avg_sl"],
            max_oov_ratio=fcfg["max_oov_ratio"],
            max_sym_ratio=fcfg["max_sym_ratio"],
        ):
            continue
        h = doc_sha256(text)
        if h in local_seen:
            continue
        local_seen.add(h)

        u = hmac_unit_score(secret_salt, h)
        if u < p_val:
            bucket = "val"
        elif u < p_val + p_test:
            bucket = "test_id"
        elif u < p_val + p_test + p_train:
            bucket = "train"
        else:
            discarded += 1
            continue

        # Per-source cap matches domain target so a single worker never buffers excess
        if got[bucket] >= targets[bucket]:
            discarded += 1
            continue

        out_text = (
            slice_eval_excerpt(text, fcfg["eval_max_doc_chars"], secret_salt, h)
            if bucket in ("val", "test_id")
            else text
        )
        buckets[bucket].append((h, out_text))
        got[bucket] += len(out_text)

        if all(got[k] >= targets[k] for k in targets):
            break

    if task.get("delete_after_read") and file_path.name.endswith(".zst") and file_path.exists():
        file_path.unlink(missing_ok=True)

    return {
        "domain": domain,
        "source": task["source"],
        "buckets": buckets,
        "discarded": discarded,
    }


def _extract_eval_ngrams_chunk(args: tuple[list[str], int]) -> set[bytes]:
    texts, ngram_n = args
    grams: set[bytes] = set()
    for t in texts:
        grams.update(extract_word_ngrams(t, n=ngram_n, stride=2))
    return grams


def _decontam_train_chunk(texts: list[str]) -> list[bool]:
    """Fork worker: return keep-mask for a chunk of train docs using shared `_SHARED_EVAL_NGRAMS`."""
    eval_ngrams = _SHARED_EVAL_NGRAMS
    n = _SHARED_NGRAM_N
    min_shared = _SHARED_NGRAM_MIN
    keep: list[bool] = []
    for text in texts:
        doc_grams = extract_word_ngrams(text, n=n, stride=2)
        if doc_grams and len(doc_grams.intersection(eval_ngrams)) >= min_shared:
            keep.append(False)
        else:
            keep.append(True)
    return keep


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


def _resolve_source_files(
    source_names: list[str],
    sl,
    local_sources_dir: Path | None,
    download_workers: int,
) -> tuple[dict[str, Path], dict[str, int]]:
    """Download all needed SpeakLeash archives concurrently (or resolve local JSONLs)."""
    unique_sources = list(dict.fromkeys(source_names))
    paths: dict[str, Path] = {}
    char_estimates: dict[str, int] = {}

    if local_sources_dir is not None:
        for src in unique_sources:
            p = local_sources_dir / f"{src}.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Local source file not found: {p}")
            paths[src] = p
            char_estimates[src] = max(1, p.stat().st_size)
        return paths, char_estimates

    datasets = {}
    for src in unique_sources:
        ds = sl.get(src)
        if ds is None:
            raise ValueError(f"SpeakLeash dataset not found: {src}")
        datasets[src] = ds
        char_estimates[src] = max(1, int(getattr(ds, "characters", 0) or 0))

    print(
        f"[data] Downloading/verifying {len(unique_sources)} SpeakLeash archives "
        f"with {download_workers} concurrent workers..."
    )

    def _fetch(src_name: str) -> tuple[str, Path]:
        ok, fpath = datasets[src_name].check_file()
        if not ok or not fpath:
            raise RuntimeError(f"Failed to download SpeakLeash dataset: {src_name}")
        return src_name, Path(fpath)

    with ThreadPoolExecutor(max_workers=download_workers) as pool:
        futs = [pool.submit(_fetch, src) for src in unique_sources]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Downloading SpeakLeash"):
            src_name, fpath = fut.result()
            paths[src_name] = fpath

    return paths, char_estimates


def build_splits(
    dataset_mix_path: Path,
    private_eval_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_sources_dir: Path | None = None,
    scale: float = 1.0,
    delete_source_after_read: bool = False,
    max_sources_per_domain: int | None = None,
    workers: int | None = None,
    download_workers: int = 4,
) -> dict:
    """Execute the concurrent anti-leakage split construction pipeline."""
    global _SHARED_EVAL_NGRAMS, _SHARED_NGRAM_N, _SHARED_NGRAM_MIN

    if workers is None:
        workers = min(16, max(1, os.cpu_count() or 4))

    mix_cfg = yaml.safe_load(dataset_mix_path.read_text(encoding="utf-8"))
    priv_cfg = yaml.safe_load(private_eval_path.read_text(encoding="utf-8"))

    secret_salt = os.environ.get("SPLIT_SALT") or priv_cfg.get("secret_salt", "")
    if not secret_salt or secret_salt.startswith("REPLACE_WITH"):
        raise ValueError(
            "A strong secret_salt is required! Set SPLIT_SALT env var or edit configs/private_eval.yaml."
        )

    filters = mix_cfg["filters"]
    fcfg = {
        "min_chars": int(filters["min_chars"]),
        "max_chars": int(filters["max_chars"]),
        "eval_max_doc_chars": int(filters.get("eval_max_doc_chars", 35000)),
        "max_avg_sl": filters.get("max_avg_sentence_length", 120.0),
        "max_oov_ratio": filters.get("max_oov_ratio", 0.15),
        "max_sym_ratio": filters.get("max_sym_ratio", 0.05),
    }
    default_q = filters.get("default_allowed_qualities")
    ngram_n = int(filters.get("decontam_ngram_size", 13))
    ngram_min_shared = int(filters.get("decontam_min_shared_ngrams", 1))

    # Collect full list of sources to download
    all_source_names: list[str] = []
    ood_domains = priv_cfg.get("ood_domains") or {}
    for dcfg in ood_domains.values():
        all_source_names.extend(dcfg["sources"])
    for dcfg in mix_cfg["domains"].values():
        srcs = dcfg["sources"]
        if max_sources_per_domain is not None:
            srcs = srcs[:max_sources_per_domain]
        all_source_names.extend(srcs)

    sl = None
    if local_sources_dir is None:
        from speakleash import Speakleash

        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[data] Initializing SpeakLeash with persistent cache: {cache_dir}")
        sl = Speakleash(str(cache_dir))

    # ------------------------------------------------------------------
    # 0. Parallel download / verification of all SpeakLeash archives
    # ------------------------------------------------------------------
    source_paths, source_char_est = _resolve_source_files(
        source_names=all_source_names,
        sl=sl,
        local_sources_dir=local_sources_dir,
        download_workers=download_workers,
    )

    seen_hashes: set[str] = set()
    splits: dict[str, list[dict]] = {
        "train": [],
        "val": [],
        "test_id": [],
        "test_ood": [],
    }

    # ------------------------------------------------------------------
    # 1. Parallel OOD source processing (merged in deterministic order)
    # ------------------------------------------------------------------
    ood_tasks: list[dict] = []
    for ood_domain, dcfg in ood_domains.items():
        target = int(dcfg["target_chars"] * scale)
        allowed_q = dcfg.get("allowed_qualities", default_q)
        for src in dcfg["sources"]:
            ood_tasks.append(
                {
                    "domain": ood_domain,
                    "source": src,
                    "file_path": str(source_paths[src]),
                    "target": target,
                    "allowed_qualities": allowed_q,
                    "secret_salt": secret_salt,
                    "filters": fcfg,
                    "delete_after_read": delete_source_after_read,
                }
            )

    if ood_tasks:
        print(f"[data] Processing {len(ood_tasks)} OOD sources with {min(workers, len(ood_tasks))} workers...")
        ood_results_map: dict[tuple[str, str], dict] = {}
        with ProcessPoolExecutor(max_workers=min(workers, len(ood_tasks))) as pool:
            futs = [pool.submit(_process_ood_source_worker, t) for t in ood_tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="OOD sources"):
                res = fut.result()
                ood_results_map[(res["domain"], res["source"])] = res

        for ood_domain, dcfg in ood_domains.items():
            target = int(dcfg["target_chars"] * scale)
            collected = 0
            for src in dcfg["sources"]:
                if collected >= target:
                    break
                for h, excerpt in ood_results_map[(ood_domain, src)]["kept"]:
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    splits["test_ood"].append({"text": excerpt, "domain": ood_domain})
                    collected += len(excerpt)
                    if collected >= target:
                        break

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
                for text, meta in iter_file_records(fp):
                    if not passes_filters(text, meta, fcfg["min_chars"], fcfg["max_chars"], None):
                        continue
                    h = doc_sha256(text)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    excerpt = slice_eval_excerpt(text, fcfg["eval_max_doc_chars"], secret_salt, h)
                    splits["test_ood"].append({"text": excerpt, "domain": "ood_fresh"})
                    collected += len(excerpt)
                    if collected >= fresh_target:
                        break

    # ------------------------------------------------------------------
    # 2. Parallel ID source processing (HMAC salted decoy-pool subsampling)
    # ------------------------------------------------------------------
    id_tasks: list[dict] = []
    domain_plan: list[tuple[str, list[str], dict[str, int]]] = []

    for domain, dcfg in mix_cfg["domains"].items():
        sources = dcfg["sources"]
        if max_sources_per_domain is not None:
            sources = sources[:max_sources_per_domain]
        allowed_q = dcfg.get("allowed_qualities", default_q)
        t_train = int(dcfg["target_chars"]["train"] * scale)
        t_val = int(dcfg["target_chars"]["val"] * scale)
        t_test = int(dcfg["target_chars"]["test_id"] * scale)
        targets = {"val": t_val, "test_id": t_test, "train": t_train}
        domain_plan.append((domain, sources, targets))

        pool_est = max(1, sum(source_char_est[s] for s in sources))
        eval_margin = 2.0
        train_margin = 1.5
        p_val = min(0.15, (t_val * eval_margin) / pool_est)
        p_test = min(0.15, (t_test * eval_margin) / pool_est)
        p_train = min(1.0 - p_val - p_test, (t_train * train_margin) / pool_est)

        for src in sources:
            id_tasks.append(
                {
                    "domain": domain,
                    "source": src,
                    "file_path": str(source_paths[src]),
                    "allowed_qualities": allowed_q,
                    "secret_salt": secret_salt,
                    "filters": fcfg,
                    "p_val": p_val,
                    "p_test": p_test,
                    "p_train": p_train,
                    "targets": targets,
                    "delete_after_read": delete_source_after_read,
                }
            )

    print(f"[data] Processing {len(id_tasks)} ID sources with {min(workers, len(id_tasks))} workers...")
    id_results_map: dict[tuple[str, str], dict] = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(id_tasks))) as pool:
        futs = [pool.submit(_process_id_source_worker, t) for t in id_tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="ID sources"):
            res = fut.result()
            id_results_map[(res["domain"], res["source"])] = res

    # Merge in deterministic domain/source order with cross-source dedup and char budgets
    discarded_docs = 0
    for domain, sources, targets in domain_plan:
        got = {"val": 0, "test_id": 0, "train": 0}
        for src in sources:
            res = id_results_map.pop((domain, src))
            discarded_docs += res["discarded"]
            for bucket in ("val", "test_id", "train"):
                for h, out_text in res["buckets"][bucket]:
                    if h in seen_hashes:
                        continue
                    if got[bucket] >= targets[bucket]:
                        discarded_docs += 1
                        continue
                    seen_hashes.add(h)
                    splits[bucket].append({"text": out_text, "domain": domain})
                    got[bucket] += len(out_text)

    # Free dedup hash set before decontamination
    seen_hashes.clear()

    # ------------------------------------------------------------------
    # 3. Parallel 13-gram decontamination (fork copy-on-write on Linux)
    # ------------------------------------------------------------------
    eval_texts = [
        rec["text"]
        for sname in ("val", "test_id", "test_ood")
        for rec in splits[sname]
    ]
    print(f"[data] Indexing {ngram_n}-grams for {len(eval_texts):,} eval docs with {workers} workers...")
    eval_ngrams: set[bytes] = set()
    if eval_texts:
        chunk_sz = max(1, (len(eval_texts) + workers * 4 - 1) // (workers * 4))
        eval_chunks = [
            (eval_texts[i : i + chunk_sz], ngram_n)
            for i in range(0, len(eval_texts), chunk_sz)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for g in tqdm(
                pool.map(_extract_eval_ngrams_chunk, eval_chunks),
                total=len(eval_chunks),
                desc="Eval n-grams",
            ):
                eval_ngrams.update(g)

    print(
        f"[data] Decontaminating {len(splits['train']):,} train docs against "
        f"{len(eval_ngrams):,} eval {ngram_n}-grams with {workers} workers..."
    )
    _SHARED_EVAL_NGRAMS = eval_ngrams
    _SHARED_NGRAM_N = ngram_n
    _SHARED_NGRAM_MIN = ngram_min_shared

    train_records = splits["train"]
    decontam_removed = 0
    if train_records and eval_ngrams:
        t_chunk_sz = max(500, (len(train_records) + workers * 8 - 1) // (workers * 8))
        train_text_chunks = [
            [r["text"] for r in train_records[i : i + t_chunk_sz]]
            for i in range(0, len(train_records), t_chunk_sz)
        ]
        ctx = mp.get_context("fork")
        keep_masks: list[bool] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            for mask in tqdm(
                pool.map(_decontam_train_chunk, train_text_chunks),
                total=len(train_text_chunks),
                desc="Decontaminating train",
            ):
                keep_masks.extend(mask)

        clean_train = [r for r, keep in zip(train_records, keep_masks) if keep]
        decontam_removed = len(train_records) - len(clean_train)
        splits["train"] = clean_train

    _SHARED_EVAL_NGRAMS = set()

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
        "workers": workers,
        "download_workers": download_workers,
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
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, os.cpu_count() or 4)),
        help="Number of CPU worker processes for streaming/hashing/decontamination.",
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=4,
        help="Number of concurrent SpeakLeash download threads.",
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
        workers=args.workers,
        download_workers=args.download_workers,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
