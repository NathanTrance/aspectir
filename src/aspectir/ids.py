"""Stable identifiers: deterministic doc/query/need IDs and hashes."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from aspectir.schemas import Constraint

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip accents, keep [a-z0-9 ] single-spaced. Used only for
    grouping/dedup — never replaces the original text."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return _WS.sub(" ", text).strip()


def text_hash(text: str) -> str:
    """Stable 16-hex fingerprint of normalized text (dedup key)."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def jaccard_tokens(a: str, b: str) -> float:
    ta = set(normalize_text(a).split())
    tb = set(normalize_text(b).split())
    if not ta and not tb:
        return 1.0
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


def doc_id_for(dataset: str, split: str, ordinal: int | str) -> str:
    if isinstance(ordinal, int):
        return f"{dataset}:{split}:{ordinal:04d}"
    return f"{dataset}:{split}:{ordinal}"


def source_group_for(dataset: str, source_id: str) -> str:
    return f"{dataset}:{source_id}"


def _sig_component(aspect: str, sentiment: str | None) -> str:
    mark = {"positive": "+", "negative": "-", "neutral": "=", None: ""}[sentiment]
    return f"{aspect}{mark}"


def constraint_signature(constraints: list[Constraint]) -> str:
    """Canonical human-readable signature: `food+&service-` (sorted by aspect)."""
    ordered = sorted(constraints, key=lambda c: (c.aspect, c.sentiment or ""))
    return "&".join(_sig_component(c.aspect, c.sentiment) for c in ordered)


def need_id_for(domain: str, constraints: list[Constraint]) -> str:
    return f"{domain}:{constraint_signature(constraints)}"


def query_id_for(dataset: str, split: str, need_index: int, variant_index: int) -> str:
    return f"q:{dataset}:{split}:{need_index:04d}:{variant_index}"


def seed_from(*parts: object) -> int:
    """Deterministic 31-bit seed from arbitrary parts."""
    digest = hashlib.sha256(canonical(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def canonical(parts: tuple[object, ...]) -> str:
    import json

    def enc(p: object) -> object:
        if isinstance(p, (str, int, float, bool)) or p is None:
            return p
        if isinstance(p, (list, tuple)):
            return [enc(x) for x in p]
        if isinstance(p, dict):
            return {str(k): enc(v) for k, v in sorted(p.items())}
        return str(p)

    return json.dumps([enc(p) for p in parts], sort_keys=True, ensure_ascii=False)
