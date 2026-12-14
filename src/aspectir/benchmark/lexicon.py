"""Versioned aspect lexicons: canonical aspect <-> raw category mapping."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_LEXICON_DIR = Path(__file__).resolve().parent.parent / "lexicons"


class AspectLexicon:
    def __init__(self, domain: str, version: str, aspects: dict[str, list[str]]):
        self.domain = domain
        self.version = version
        self.aspects = aspects
        self._lookup: dict[str, str] = {}
        for canonical, aliases in aspects.items():
            self._lookup[canonical] = canonical
            for alias in aliases:
                self._lookup[alias.strip().lower()] = canonical

    @classmethod
    def load(cls, domain: str, lexicon_dir: str | Path | None = None) -> "AspectLexicon":
        base = Path(lexicon_dir) if lexicon_dir else _LEXICON_DIR / f"{domain}.json"
        if not base.exists() and not lexicon_dir:
            base = _LEXICON_DIR / f"{domain}.json"
        data = json.loads(base.read_text(encoding="utf-8"))
        return cls(domain=data["domain"], version=data["version"], aspects=data["aspects"])

    def canonical(self, category_raw: str) -> str | None:
        """Map a raw dataset category to a canonical aspect.

        Deterministic rule (v2): exact alias match, else facet before '#'.
        NO substring containment — it produced false mappings (alias 'fan'
        matched 'FANCY_FEATURE'); unmapped categories stay raw with a warning
        instead of a silent guess.
        """
        raw = category_raw.strip()
        if not raw:
            return None
        probe = raw.lower()
        if probe in self._lookup:
            return self._lookup[probe]
        facet = probe.split("#")[0].strip()
        if facet in self._lookup:
            return self._lookup[facet]
        return None

    def aliases(self, aspect: str) -> list[str]:
        base = [aspect] + list(self.aspects.get(aspect, []))
        return sorted(set(base))
