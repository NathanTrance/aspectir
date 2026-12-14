"""BM25 lexical retrieval (rank_bm25) with deterministic tie-breaking.

Tokenization contract (documented, versioned): lowercase, unicode-folded
ASCII alphanumeric tokens — ``re.findall(r"[a-z0-9]+", text.lower())``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from aspectir.schemas import Document

TOKENIZE_VERSION = "alnum-v1"
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Scored:
    doc_id: str
    score: float


class BM25Retriever:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1, self.b = k1, b
        self._ids = [d.doc_id for d in self.documents]
        self._texts = [d.text for d in self.documents]
        self._tokens = [tokenize(t) for t in self._texts]
        self._model = BM25Okapi(self._tokens) if self._tokens else None

    def score_all(self, query_text: str) -> dict[str, float]:
        if self._model is None:
            return {}
        scores = self._model.get_scores(tokenize(query_text))
        return {doc_id: float(s) for doc_id, s in zip(self._ids, scores)}

    def search(self, query_text: str, top_k: int | None = None) -> list[tuple[str, float]]:
        scored = self.score_all(query_text)
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k] if top_k else ranked

    @property
    def num_documents(self) -> int:
        return len(self.documents)
