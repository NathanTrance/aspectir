"""NLI-based opinion extraction over a document × (aspect, polarity) grid.

Scoring model: local NLI cross-encoder (e.g. cross-encoder/nli-deberta-v3-small)
loaded from a LOCAL directory; entailment index is read from config.json —
never hardcoded. A MockScorer (gold-fed, fixture-grade) exists for tests only.

Caching: one score per (doc_id, aspect, sentiment) — per document, never per
query-doc pair, as the spec requires.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from aspectir.opinion.nli import (
    HYPOTHESIS_VERSION,
    MockNLI,
    build_hypothesis,
    entailment_index,
    hypothesis_bank,
)


class Scorer(Protocol):
    def score(self, text: str, aspect: str, sentiment: str) -> float:
        ...

    @property
    def fixture_grade(self) -> bool:
        ...


class LocalNLIScorer:
    """Real transformer NLI scorer. fixture_grade is always False."""

    fixture_grade = False

    def __init__(self, model_dir: str | Path, *, device: str = "cpu",
                 batch_size: int = 32, max_length: int = 256):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = str(model_dir)
        self._tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True,
        ).to(device).eval()
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.entailment_idx = entailment_index(model_dir)
        if not (0 <= self.entailment_idx < self._model.config.num_labels):
            raise ValueError(
                f"entailment index {self.entailment_idx} out of range for "
                f"{self._model.config.num_labels} labels — refusing to guess"
            )

    def score(self, text: str, aspect: str, sentiment: str) -> float:
        """Max entailment over the declarative hypothesis bank."""
        return max(self._score_pair(text, h) for h in hypothesis_bank(aspect, sentiment))

    def _score_pair(self, text: str, hypothesis: str) -> float:
        import torch

        pair = self._tok(text, hypothesis,
                         truncation=True, max_length=self.max_length,
                         return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self._model(**pair).logits, dim=-1)
        return float(probs[0, self.entailment_idx].item())

    def score_batch(self, pairs: list[tuple[str, str, str]]) -> list[float]:
        """pairs: (text, aspect, sentiment); expands the hypothesis bank and
        returns the per-pair MAX over entailment scores."""
        flat: list[tuple[int, str]] = []  # (pair_index, hypothesis)
        for i, (text, aspect, sentiment) in enumerate(pairs):
            for h in hypothesis_bank(aspect, sentiment):
                flat.append((i, h))
        scores: list[float] = [0.0] * len(pairs)
        import torch

        for start in range(0, len(flat), self.batch_size):
            chunk = flat[start : start + self.batch_size]
            enc = self._tok(
                [pairs[i][0] for i, _ in chunk],
                [h for _, h in chunk],
                truncation=True, max_length=self.max_length,
                padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1)
            for row, (i, _h) in enumerate(chunk):
                v = float(probs[row, self.entailment_idx].item())
                if v > scores[i]:
                    scores[i] = v
        return scores


@dataclass
class DocOpinionScores:
    doc_scores: dict[str, dict[tuple[str, str], float]] = field(default_factory=dict)
    fixture_grade: bool = False
    model_dir: str = ""

    def get(self, doc_id: str, aspect: str, sentiment: str) -> float | None:
        return self.doc_scores.get(doc_id, {}).get((aspect, sentiment))

    def save(self, path: str | Path) -> None:
        payload = {
            "fixture_grade": self.fixture_grade,
            "model_dir": self.model_dir,
            "scores": {
                doc: {f"{a}||{s}": v for (a, s), v in grid.items()}
                for doc, grid in self.doc_scores.items()
            },
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DocOpinionScores":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        scores = {
            doc: {tuple(k.split("||")): v for k, v in grid.items()}
            for doc, grid in payload["scores"].items()
        }
        return cls(doc_scores=scores, fixture_grade=payload["fixture_grade"],
                   model_dir=payload.get("model_dir", ""))


def score_documents(
    *,
    docs_text: dict[str, str],
    aspects: list[str],
    sentiments: list[str],
    scorer: Scorer,
) -> DocOpinionScores:
    """Score the full (doc × aspect × sentiment) grid, cached per doc."""
    fixture = bool(getattr(scorer, "fixture_grade", False))
    out = DocOpinionScores(fixture_grade=fixture,
                           model_dir=getattr(scorer, "model_dir", ""))
    work: list[tuple[str, str, str, str]] = [  # doc_id, text, aspect, sentiment
        (doc_id, text, a, s)
        for doc_id, text in docs_text.items()
        for a in aspects
        for s in sentiments
    ]
    if hasattr(scorer, "score_batch"):
        scores = scorer.score_batch([(t, a, s) for _, t, a, s in work])
        for (doc_id, _text, a, s), v in zip(work, scores):
            out.doc_scores.setdefault(doc_id, {})[(a, s)] = float(v)
    else:
        for doc_id, text, a, s in work:
            out.doc_scores.setdefault(doc_id, {})[(a, s)] = float(scorer.score(text, a, s))
    return out
