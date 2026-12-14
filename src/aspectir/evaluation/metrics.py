"""IR metrics, hand-testable, deterministic; primary: nDCG@10 (binary qrels).

Conventions:
- Ranking is sorted by (-score, doc_id) — deterministic ties.
- P@10 uses the fixed denominator 10 even when the candidate pool is smaller
  (tiny-fixture exception is reported by the caller, not redefined here).
- K values are min(K, pool) for Recall/MRR/MAP cutoffs; nDCG IDCG uses all
  relevant docs as judged.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from aspectir.ids import seed_from

Scores = dict[str, float]
Qrels = dict[str, dict[str, int]]  # query_id -> {doc_id: relevance}


def _rank(scores: Scores) -> list[str]:
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def ndcg_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    import math

    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        rel = qrels.get(doc_id, 0)
        dcg += (2**rel - 1) / math.log2(i + 1)
    ideal = sorted(qrels.values(), reverse=True)
    idcg = sum((2**r - 1) / math.log2(i + 1) for i, r in enumerate(ideal[:k], start=1))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(ranked: list[str], qrels: dict[str, int], k: int,
                   *, fixed_denominator: bool = True) -> float:
    hits = sum(1 for d in ranked[:k] if qrels.get(d, 0) > 0)
    denom = k if fixed_denominator else min(k, len(ranked))
    return hits / denom if denom > 0 else 0.0


def recall_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = sum(1 for r in qrels.values() if r > 0)
    if relevant == 0:
        return 0.0
    hits = sum(1 for d in ranked[:k] if qrels.get(d, 0) > 0)
    return hits / relevant


def average_precision_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = sum(1 for r in qrels.values() if r > 0)
    if relevant == 0:
        return 0.0
    hits, ap = 0, 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if qrels.get(d, 0) > 0:
            hits += 1
            ap += hits / i
    return ap / relevant


def mrr_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if qrels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


METRICS = {
    "ndcg": ndcg_at_k,
    "p": precision_at_k,
    "recall": recall_at_k,
    "map": average_precision_at_k,
    "mrr": mrr_at_k,
}


@dataclass
class SplitMetrics:
    per_query: dict[str, dict[str, float]]
    macro: dict[str, float]
    num_queries: int
    small_pool_queries: dict[str, int]  # query_id -> pool size (< 10)

    def as_dict(self) -> dict:
        return {
            "macro": self.macro,
            "num_queries": self.num_queries,
            "small_pool_queries": self.small_pool_queries,
            "per_query": self.per_query,
        }


def evaluate_run(
    run: dict[str, Scores],
    qrels: Qrels,
    *,
    ks: tuple[int, ...] = (10, 100),
) -> SplitMetrics:
    """Query-level macro metrics over the queries that have qrels."""
    per_query: dict[str, dict[str, float]] = {}
    small: dict[str, int] = {}
    eval_ids = [qid for qid in qrels if any(r > 0 for r in qrels[qid].values())]
    for qid in eval_ids:
        scores = run.get(qid, {})
        ranked = _rank(scores)
        row: dict[str, float] = {}
        for xk in ks:
            for name, fn in METRICS.items():
                if name in ("recall", "map") and xk != ks[-1]:
                    continue  # recall/map at deepest cutoff only
                row[f"{name}@{xk}"] = fn(ranked, qrels[qid], xk)  # type: ignore[arg-type]
        per_query[qid] = row
        if len(ranked) < 10:
            small[qid] = len(ranked)
    macro = {
        m: round(sum(row[m] for row in per_query.values()) / len(per_query), 6)
        if per_query else 0.0
        for m in (next(iter(per_query.values())) if per_query else {"mrr@10": 0.0})
    }
    return SplitMetrics(per_query=per_query, macro=macro,
                        num_queries=len(per_query), small_pool_queries=small)


def need_macro(per_query: dict[str, dict[str, float]], query_to_need: dict[str, str],
               metric: str) -> dict[str, float]:
    """Mean metric within each need, one value per need."""
    by_need: dict[str, list[float]] = {}
    for qid, row in per_query.items():
        need = query_to_need.get(qid)
        if need is None or metric not in row:
            continue
        by_need.setdefault(need, []).append(row[metric])
    return {need: sum(v) / len(v) for need, v in by_need.items() if v}


def paired_bootstrap_needs(
    per_query_a: dict[str, dict[str, float]],
    per_query_b: dict[str, dict[str, float]],
    query_to_need: dict[str, str],
    metric: str = "ndcg@10",
    *,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap over NEED groups (paraphrases are never independent
    observations). Resamples needs with replacement; returns diff mean + 95% CI.
    """
    needs = sorted({query_to_need[q] for q in per_query_a if q in query_to_need})
    a_need = need_macro(per_query_a, query_to_need, metric)
    b_need = need_macro(per_query_b, query_to_need, metric)
    diffs = [a_need[n] - b_need[n] for n in needs if n in a_need and n in b_need]
    if not diffs:
        return {"diff_mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "support": 0}
    rng = random.Random(seed if seed != 42 else seed_from("bootstrap", seed))
    means = []
    for _ in range(samples):
        sample = [diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[min(len(means) - 1, int(0.975 * len(means)))]
    return {
        "diff_mean": round(sum(diffs) / len(diffs), 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "support": len(diffs),
    }
