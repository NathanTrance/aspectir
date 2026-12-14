"""Dense + hybrid retrieval (B2/B3/B4).

Encoder is a protocol: real one wraps sentence-transformers (local dirs only);
fixture one is deterministic hashing (tests, no torch). Qwen3-Embedding uses
its model-card query instruction; documents are encoded raw. Scores are
cosine; ties break by doc_id.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from aspectir.schemas import Document

QWEN_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "


class Encoder(Protocol):
    name: str
    fixture_grade: bool

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_docs(self, texts: list[str]) -> np.ndarray: ...
    @property
    def dim(self) -> int: ...


class HashingEncoder:
    """Deterministic fixture encoder (bag-of-hashed-words, L2-normalized)."""

    name = "hashing-fixture"
    fixture_grade = True

    def __init__(self, dim: int = 256):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _encode(self, texts: list[str]) -> np.ndarray:
        import hashlib

        out = np.zeros((len(texts), self._dim), dtype=np.float64)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:8], "big")
                out[i, h % self._dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class PEFTEmbedder:
    """Base + LoRA adapter embedder — same pooling/instruction protocol as the
    trainer (guarantees train/eval parity). fixture_grade always False."""

    fixture_grade = False

    def __init__(self, model_dir: str | Path, adapter_dir: str | Path, *,
                 qwen_query_instruction: bool = False, device: str = "cpu",
                 batch_size: int = 32, max_length: int = 256):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_dir = str(model_dir)
        self.adapter_dir = str(adapter_dir)
        self.name = f"{Path(model_dir).name}+{Path(adapter_dir).parent.name}/{Path(adapter_dir).name}"
        self._tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                    torch_dtype=torch.float32)
        self._model = PeftModel.from_pretrained(base, str(adapter_dir),
                                                local_files_only=True).to(device).eval()
        self.device = device
        self.qwen = qwen_query_instruction
        self.batch_size = batch_size
        self.max_length = max_length

    @property
    def dim(self) -> int:
        return int(self._model.config.hidden_size)

    def _pool_encode(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        prefix = QWEN_QUERY_PREFIX if self.qwen else ""
        rows = []
        with torch.no_grad():
            for st in range(0, len(texts), self.batch_size):
                chunk = [prefix + t for t in texts[st : st + self.batch_size]]
                enc = self._tok(chunk, return_tensors="pt", truncation=True,
                                max_length=self.max_length, padding=True,
                                padding_side="left").to(self.device)
                out = self._model(**enc, output_hidden_states=True)
                hidden = out.hidden_states[-1]
                v = hidden[:, -1, :]  # last column == last real token (left padding)
                rows.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
        return np.concatenate(rows) if rows else np.zeros((0, self.dim))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._pool_encode(texts)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._pool_encode(texts)


class SentenceTransformerEncoder:
    """Real encoder over local model dirs (MiniLM or Qwen3-Embedding)."""

    fixture_grade = False

    def __init__(self, model_dir: str | Path, *, qwen_query_instruction: bool = False,
                 device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_dir = str(model_dir)
        self.name = Path(model_dir).name
        self._model = SentenceTransformer(
            str(model_dir), device=device, local_files_only=True,
        )
        self.qwen = qwen_query_instruction
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension() or 0)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if self.qwen:
            texts = [QWEN_QUERY_PREFIX + t for t in texts]
        return self._model.encode(texts, batch_size=self.batch_size,
                                  normalize_embeddings=True,
                                  show_progress_bar=False).astype(np.float64)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=self.batch_size,
                                  normalize_embeddings=True,
                                  show_progress_bar=False).astype(np.float64)


def detect_qwen(model_dir: str | Path) -> bool:
    """Qwen3-Embedding models carry query-instruction usage in README/config."""
    p = Path(model_dir)
    name = p.name.lower()
    if "qwen3-embedding" in name:
        return True
    cfg = p / "config.json"
    if cfg.exists():
        return "qwen3" in cfg.read_text(errors="ignore").lower() and "embedding" in name
    return False


@dataclass
class DenseIndex:
    doc_ids: list[str]
    doc_vecs: np.ndarray

    def search(self, q_vec: np.ndarray, top_k: int | None = None) -> list[tuple[str, float]]:
        sims = self.doc_vecs @ q_vec
        order = sorted(range(len(self.doc_ids)), key=lambda i: (-sims[i], self.doc_ids[i]))
        if top_k:
            order = order[:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in order]

    def score_all(self, q_vec: np.ndarray) -> dict[str, float]:
        sims = self.doc_vecs @ q_vec
        return {d: float(s) for d, s in zip(self.doc_ids, sims)}


def build_dense_index(documents: Sequence[Document], encoder: Encoder) -> DenseIndex:
    vecs = encoder.encode_docs([d.text for d in documents])
    return DenseIndex(doc_ids=[d.doc_id for d in documents], doc_vecs=vecs)


def rrf_fuse(runs: list[dict[str, dict[str, float]]], *, k: int = 60) -> dict[str, dict[str, float]]:
    """Reciprocal-rank fusion across systems; deterministic ties by doc_id."""
    fused: dict[str, dict[str, float]] = {}
    all_qids = {qid for run in runs for qid in run}
    for qid in all_qids:
        scores: dict[str, float] = {}
        for run in runs:
            ranked = sorted(run.get(qid, {}).items(), key=lambda kv: (-kv[1], kv[0]))
            for rank, (doc_id, _score) in enumerate(ranked, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        fused[qid] = scores
    return fused
