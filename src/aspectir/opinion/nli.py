"""Local NLI opinion mining scaffolding.

Label IDs are read from the model's config.json — the canonical
cross-encoder/nli-deberta-v3-small layout is ["contradiction","neutral",
"entailment"], but code MUST NOT hardcode it (other NLI models differ).
A MockScorer exists strictly for fixture plumbing; it consumes gold
annotations and is fixture-grade only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

DEFAULT_LABEL_ORDER = ["contradiction", "neutral", "entailment"]


def entailment_index(model_dir: str | Path) -> int:
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key in ("label2id", "id2label"):
            mapping = cfg.get(key)
            if isinstance(mapping, dict):
                if key == "label2id":
                    for label, idx in mapping.items():
                        if label.lower() == "entailment":
                            return int(idx)
                else:
                    for idx, label in mapping.items():
                        if str(label).lower() == "entailment":
                            return int(idx)
    # fall back ONLY with explicit default order documented above
    return DEFAULT_LABEL_ORDER.index("entailment")


def build_hypothesis(aspect: str, sentiment: str) -> str:
    """Single-hypothesis reviewer-meta form (kept for O1/global-sentiment
    comparisons; NOT the default scorer — see hypothesis_bank)."""
    return f"The reviewer expresses a {sentiment} opinion about {aspect}."


# Declarative hypothesis bank (decl-v2, dev-selected 2026-12-13 on a 120-doc
# MAMS dev sample: micro-F1 0.2475 vs 0.2036 for decl-v1): binds the ASPECT
# into the claim. Reviewer-meta phrasing leaked global sentiment — "negative
# opinion about food" scored 0.993 on "delicious food but terrible service".
# Scoring = max entailment over the bank.
_POLARITY_WORDS: dict[str, list[str]] = {
    "positive": ["good", "great", "excellent", "delicious", "friendly"],
    "negative": ["bad", "terrible", "poor", "awful", "disappointing", "rude"],
    "neutral": ["okay", "average", "so-so"],
}
HYPOTHESIS_VERSION = "decl-v2"


def hypothesis_bank(aspect: str, sentiment: str) -> list[str]:
    return [f"The {aspect} was {w}." for w in _POLARITY_WORDS.get(sentiment, (sentiment,))]


class OpinionScorer(Protocol):
    def score(self, text: str, aspect: str, sentiment: str) -> float:
        """P(entailment) for the aspect-sentiment hypothesis."""

    @property
    def fixture_grade(self) -> bool:
        ...


class MockNLI:
    """Deterministic scorer from gold annotations — FIXTURE-GRADE ONLY."""

    fixture_grade = True

    def __init__(self, annotations_by_doc_text: dict[str, set[tuple[str, str]]]):
        self._by_text = annotations_by_doc_text

    def score(self, text: str, aspect: str, sentiment: str) -> float:
        gold = self._by_text.get(text, set())
        return 0.95 if (aspect, sentiment) in gold else 0.05
