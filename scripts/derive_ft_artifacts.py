"""Derive small tracked artifacts from the fine-tuning run files (D-027, D-028).

The fine-tuned reranker runs on the GPU machine wrote TREC run files
(~2 MB each) that are not tracked. This script keeps what the analysis needs:

- ``runs_ft/eval/hybrid_dev_pool.json``: the hybrid (BM25 + Qwen3-0.6B, RRF)
  dev top-100 pool, as document ids per query. Every reranker in the B5 study
  reorders exactly this pool, so its membership can be read from either run.
- ``runs_ft/b5_ft/score_stats_dev.json``: the score distribution of the two
  fine-tuned generic rerankers on that pool (how compressed or saturated the
  P(Yes) scores are).

Usage (repository root):
    python scripts/derive_ft_artifacts.py <export-dir>
where <export-dir> holds runs_ft/b5/{pointwise_dev,pairwise_dev}/run.trec.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "raw_metrics" / "runs_ft"


def read_trec(path: Path) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        qid, _, doc, _rank, score, _tag = line.split()
        run.setdefault(qid, {})[doc] = float(score)
    return run


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def score_stats(run: dict[str, dict[str, float]]) -> dict:
    scores = [s for docs in run.values() for s in docs.values()]
    top10_all_saturated = 0
    top10_distinct: list[int] = []
    pool_spread: list[float] = []
    top10_spread: list[float] = []
    top1: list[float] = []
    for docs in run.values():
        ranked = sorted(docs.values(), reverse=True)
        top10 = ranked[:10]
        top10_spread.append(top10[0] - top10[-1])
        top1.append(top10[0])
        top10_all_saturated += all(s >= 0.999 for s in top10)
        top10_distinct.append(len({round(s, 6) for s in top10}))
        pool_spread.append(ranked[0] - ranked[-1])
    return {
        "pairs": len(scores),
        "queries": len(run),
        "quantiles": {f"p{int(q * 100):02d}": round(quantile(scores, q), 4)
                      for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "share_ge_0.99": round(sum(s >= 0.99 for s in scores) / len(scores), 4),
        "queries_top10_all_ge_0.999": top10_all_saturated,
        "median_distinct_scores_in_top10": statistics.median(top10_distinct),
        "median_pool_spread_max_minus_min": round(statistics.median(pool_spread), 4),
        "median_top10_spread": round(statistics.median(top10_spread), 4),
        "top1_score_quantiles": {f"p{int(q * 100):02d}": round(quantile(top1, q), 4)
                                 for q in (0.05, 0.5, 0.95)},
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]) / "runs_ft" / "b5"
    runs = {name: read_trec(src / f"{name}_dev" / "run.trec") for name in ("pointwise", "pairwise")}
    pools = {name: {q: sorted(d) for q, d in r.items()} for name, r in runs.items()}
    if pools["pointwise"] != pools["pairwise"]:
        sys.exit("the two runs do not rerank the same pool")
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    (OUT / "eval" / "hybrid_dev_pool.json").write_text(json.dumps({
        "description": "hybrid (BM25 + Qwen3-Embedding-0.6B, RRF) dev top-100 pool; doc ids only",
        "source": "pool of the fine-tuned Qwen3-Reranker dev runs (D-028)",
        "pool": pools["pointwise"],
    }, indent=0, sort_keys=True), encoding="utf-8")
    stats = {name: score_stats(r) for name, r in runs.items()}
    (OUT / "b5_ft" / "score_stats_dev.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
