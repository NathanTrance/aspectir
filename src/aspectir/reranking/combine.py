"""Score fusion for opinion-aware reranking (PROJECT_SPEC §8).

S_final = (1 - lambda) * norm(IR) + lambda * norm(C), where C aggregates per
constraint entailment scores with mean / product / min. Normalization is
min–max within the candidate pool with a constant-score guard (default), or
"raw" (scores used as they are; needed when the opinion scores are
over-confident, e.g. after NLI fine-tuning, D-027). Ties break by doc_id
deterministically.
"""

from __future__ import annotations

from typing import Iterable, Literal, Sequence

Agg = Literal["mean", "product", "min"]
Norm = Literal["minmax", "raw"]


def minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-12:
        return {k: 1.0 for k in scores}  # constant-score guard: all ties, all 1.0
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def aggregate(per_constraint: Sequence[float], agg: Agg = "mean") -> float:
    if not per_constraint:
        return 0.0
    if agg == "mean":
        return sum(per_constraint) / len(per_constraint)
    if agg == "product":
        out = 1.0
        for s in per_constraint:
            out *= s
        return out
    return min(per_constraint)


def fuse(
    ir_scores: dict[str, float],
    opinion_scores: dict[str, float],
    *,
    lam: float,
    agg: Agg = "mean",
    normalization: Norm = "minmax",
) -> dict[str, float]:
    if not (0.0 <= lam <= 1.0):
        raise ValueError("lambda must be in [0, 1]")
    if normalization not in ("minmax", "raw"):
        raise ValueError(f"unknown normalization: {normalization}")
    n_ir = ir_scores if normalization == "raw" else minmax(ir_scores)
    n_op = opinion_scores if normalization == "raw" else minmax(opinion_scores)
    fused = {
        doc: (1 - lam) * n_ir.get(doc, 0.0) + lam * n_op.get(doc, 0.0)
        for doc in set(ir_scores) | set(opinion_scores)
    }
    return fused


def rank(scores: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def candidate_pool(run: dict[str, list[tuple[str, float]]], k: int) -> dict[str, set[str]]:
    return {qid: {d for d, _ in ranked[:k]} for qid, ranked in run.items()}
