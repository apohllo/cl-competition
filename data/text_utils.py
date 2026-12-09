"""Text normalization, HMAC salted hashing, quality filtering, and n-gram decontamination."""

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


def hmac_unit_score(secret_salt: str, doc_hash: str) -> float:
    """Map (secret_salt, doc_hash) deterministically to a uniform float in [0.0, 1.0)."""
    digest = hmac.new(
        secret_salt.encode("utf-8"),
        doc_hash.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def extract_quality(meta: dict | None) -> str | None:
    """Extract normalized SpeakLeash quality label ('HIGH', 'MEDIUM', 'LOW') if present."""
    if not isinstance(meta, dict):
        return None
    for key in ("quality", "quality_ai", "quality_label"):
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
) -> bool:
    """Check length and optional SpeakLeash quality metadata."""
    if not isinstance(text, str):
        return False
    n = len(text)
    if n < min_chars or n > max_chars:
        return False
    if allowed_qualities:
        q = extract_quality(meta)
        # Only filter when the document actually carries a quality tag
        if q is not None and q not in set(allowed_qualities):
            return False
    return True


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
