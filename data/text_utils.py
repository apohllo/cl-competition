"""Text normalization, HMAC salted hashing, quality filtering, excerpt slicing, and n-gram decontamination."""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata
from typing import Iterable

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_for_hash(text: str) -> str:
    """Normalize text for exact/near-exact deduplication (NFKC, lower, collapsed whitespace)."""
    text = unicodedata.normalize("NFKC", text).lower()
    return _WS_RE.sub(" ", text).strip()


def doc_sha256(text: str) -> str:
    """Return hex SHA-256 of normalized document text."""
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def hmac_unit_score(secret_salt: str, doc_hash: str, purpose: str = "split") -> float:
    """Map (secret_salt, purpose, doc_hash) deterministically to a uniform float in [0.0, 1.0)."""
    msg = doc_hash if purpose == "split" else f"{purpose}:{doc_hash}"
    digest = hmac.new(
        secret_salt.encode("utf-8"),
        msg.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def extract_quality(meta: dict | None) -> str | None:
    """Extract SpeakLeash quality label ('HIGH', 'MEDIUM', 'LOW').

    Prefers `quality_ai` (which is a `{label: score}` dict in SpeakLeash metadata,
    e.g. `{"HIGH": 99.56, "MEDIUM": 0.08, "LOW": 0.36}`) because the older rule-based
    `quality` heuristic falsely penalizes long novels and parliamentary transcripts via
    Heap's Law lexical density. Falls back to `quality` only when `quality_ai` is absent.
    """
    if not isinstance(meta, dict):
        return None

    q_ai = meta.get("quality_ai")
    if isinstance(q_ai, dict) and q_ai:
        best_label = max(q_ai.items(), key=lambda kv: float(kv[1] or 0.0))[0]
        if isinstance(best_label, str) and best_label.strip():
            return best_label.strip().upper()
    elif isinstance(q_ai, str) and q_ai.strip():
        return q_ai.strip().upper()

    for key in ("quality", "quality_label"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().upper()
    return None


def passes_filters(
    text: str,
    meta: dict | None,
    min_chars: int,
    max_chars: int,
    allowed_qualities: Iterable[str] | None,
    max_avg_sentence_length: float | None = 120.0,
    max_oov_ratio: float | None = 0.15,
    max_sym_ratio: float | None = 0.05,
) -> bool:
    """Check length, SpeakLeash quality_ai/quality label, and linguistic sanity guards."""
    if not isinstance(text, str):
        return False
    n = len(text)
    if n < min_chars or n > max_chars:
        return False

    if allowed_qualities:
        q = extract_quality(meta)
        if q is not None and q not in set(allowed_qualities):
            return False

    if isinstance(meta, dict):
        avg_sl = meta.get("avg_sentence_length")
        if max_avg_sentence_length is not None and isinstance(avg_sl, (int, float)):
            if avg_sl > max_avg_sentence_length:
                return False

        words = meta.get("words")
        if isinstance(words, (int, float)) and words > 0:
            oovs = meta.get("oovs")
            if max_oov_ratio is not None and isinstance(oovs, (int, float)):
                if (oovs / words) > max_oov_ratio:
                    return False
            syms = meta.get("symbols")
            if max_sym_ratio is not None and isinstance(syms, (int, float)):
                if (syms / words) > max_sym_ratio:
                    return False

    return True


def slice_eval_excerpt(
    text: str,
    max_chars: int,
    secret_salt: str,
    doc_hash: str,
) -> str:
    """Deterministically slice a paragraph-aligned ~15-page excerpt from long eval documents.

    Uses an HMAC-seeded interior offset so we don't always sample title pages/front-matter,
    and snaps start/end to paragraph boundaries (`\\n\\n` or `\\n`) when available.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    max_start = len(text) - max_chars
    u = hmac_unit_score(secret_salt, doc_hash, purpose="excerpt")
    raw_start = int(u * max_start)

    # Snap start forward to a clean paragraph/line boundary if within 2000 chars
    start = raw_start
    if raw_start > 0:
        for sep in ("\n\n", "\n", ". "):
            pos = text.find(sep, raw_start, min(len(text), raw_start + 2000))
            if pos != -1:
                start = pos + len(sep)
                break

    raw_end = min(len(text), start + max_chars)
    end = raw_end
    if raw_end < len(text):
        for sep in ("\n\n", "\n", ". "):
            pos = text.rfind(sep, max(start + max_chars // 2, raw_end - 2000), raw_end)
            if pos != -1:
                end = pos + (1 if sep == ". " else 0)
                break

    excerpt = text[start:end].strip()
    return excerpt if len(excerpt) >= 200 else text[raw_start : raw_start + max_chars].strip()


def extract_word_ngrams(text: str, n: int = 13, stride: int = 1) -> set[bytes]:
    """Return hashed word n-grams (8-byte blake2b digests) for fast decontamination."""
    words = _WORD_RE.findall(normalize_for_hash(text))
    if len(words) < n:
        return set()
    grams: set[bytes] = set()
    for i in range(0, len(words) - n + 1, stride):
        gram = " ".join(words[i : i + n]).encode("utf-8")
        grams.add(hashlib.blake2b(gram, digest_size=8).digest())
    return grams
