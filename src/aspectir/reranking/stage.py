"""Opinion-aware reranking stage (spec §8).

Pipeline: first-stage run (BM25/dense/hybrid, top-100) → per-query constraint
scores from cached doc×(aspect,polarity) NLI grid → aggregation (mean/product/
min configurable, dev-selected) → S_final = (1-λ)·norm(IR) + λ·norm(C), with
norm = min–max (default) or raw.

The natural-language track parses constraints from query text with the
deterministic parser; parse failures fall back to UNCHANGED first-stage
ranking with the failure reported (never gold constraints). The
structured-input track passes gold query constraints explicitly (analysis
only, separately labeled — isolates reranking from parsing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.benchmark.parser import ParseResult, parse_query
from aspectir.errors import ConfigError
from aspectir.evaluation.metrics import evaluate_run
from aspectir.opinion.extractor import DocOpinionScores
from aspectir.reranking.combine import aggregate, fuse
from aspectir.schemas import Query

Agg = Literal["mean", "product", "min"]


@dataclass
class RerankStageResult:
    run: dict[str, dict[str, float]]
    parse_failures: list[str] = field(default_factory=list)
    track: str = "natural_language"  # or structured_input / oracle (labeled!)
    lambda_: float = 0.5
    agg: str = "mean"
    fixture_grade: bool = False
    normalization: str = "minmax"


def constraint_scores(
    doc_id: str,
    constraints: list[tuple[str, str | None]],
    grid: DocOpinionScores,
    aspects_order: list[str],
    agg: Agg = "mean",
) -> float:
    """Aggregate NLI entailment over a query's constraints for one doc.

    Aspect-only constraints use max over polarities (presence score); the
    'global sentiment' variant is expressed by calling with aspect=None.
    """
    per_c: list[float] = []
    for aspect, sentiment in constraints:
        if sentiment is None:
            scores = [grid.get(doc_id, aspect, s) or 0.0 for s in ("positive", "negative", "neutral")]
            per_c.append(max(scores) if scores else 0.0)
        else:
            per_c.append(grid.get(doc_id, aspect, sentiment) or 0.0)
    return aggregate(per_c, agg)


def rerank_stage(
    *,
    first_stage_run: dict[str, dict[str, float]],
    queries: list[Query],
    grid: DocOpinionScores,
    lexicon: AspectLexicon,
    lam: float,
    agg: Agg = "mean",
    track: Literal["natural_language", "structured_input"] = "natural_language",
    top_k: int = 100,
    normalization: Literal["minmax", "raw"] = "minmax",
) -> RerankStageResult:
    if not (0.0 <= lam <= 1.0):
        raise ConfigError("lambda must be in [0,1]")
    result = RerankStageResult(run={}, lambda_=lam, agg=agg, track=track,
                               fixture_grade=grid.fixture_grade, normalization=normalization)
    queries_by_id = {q.query_id: q for q in queries}

    for qid, scores in first_stage_run.items():
        q = queries_by_id.get(qid)
        if q is None:
            continue
        pool = dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k])

        if track == "natural_language":
            parsed: ParseResult = parse_query(q.text, lexicon)
            if not parsed.ok:
                result.parse_failures.append(qid)
                result.run[qid] = dict(pool)  # unchanged first stage, failure recorded
                continue
            constraints = [(c.aspect, c.sentiment) for c in parsed.constraints]
        else:  # structured_input — explicit analysis track, never "deployed" results
            constraints = [(c.aspect, c.sentiment) for c in q.constraints]

        doc_op: dict[str, float] = {
            doc: constraint_scores(doc, constraints, grid, list(lexicon.aspects), agg)
            for doc in pool
        }
        result.run[qid] = fuse(pool, doc_op, lam=lam, agg=agg, normalization=normalization)
    return result


def global_sentiment_scores(doc_id: str, sentiment: str, grid: DocOpinionScores,
                            aspects: list[str]) -> float:
    """O1 baseline: overall sentiment of the doc for a single polarity."""
    per_c = [grid.get(doc_id, a, sentiment) or 0.0 for a in aspects]
    return aggregate(per_c, "mean")


def evaluate_rerank(result: RerankStageResult, qrels: dict[str, dict[str, int]],
                    ks: tuple[int, ...] = (10, 100)) -> dict[str, Any]:
    m = evaluate_run(result.run, qrels, ks=ks)
    out = m.as_dict()
    out["parse_failures"] = len(result.parse_failures)
    out["track"] = result.track
    out["lambda"] = result.lambda_
    out["aggregation"] = result.agg
    out["normalization"] = result.normalization
    out["fixture_grade"] = result.fixture_grade
    return out
