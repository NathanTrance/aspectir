"""Evaluate the fine-tuned NLI scorer from its cached score grids (D-027).

Everything here runs on CPU in seconds: the NLI model is never called, only
its cached document x (aspect, polarity) entailment grids are read.

1. Grid statistics (how often the scorer says "entailed", also for aspects
   the sentence has no gold label for).
2. BM25 pool, fully reproducible here: for the zero-shot and the fine-tuned
   grid, choose normalization x aggregation x lambda on DEV, then run TEST
   once with the dev choice. Writes per-query rerank files that
   compute_stats.py reads.
3. Hybrid (BM25 + Qwen3-0.6B) dev pool at lambda = 1 (rank by the opinion
   score alone, which needs no first-stage scores; ties break by doc id).
4. Diagnostics on test (polarity mismatch@10, partial-constraint rate@10),
   checked against the archived BM25 values first.
5. The NLI training set rebuilt from the prepared train split (sizes only).

Usage (repository root, after `python -m aspectir prepare`):
    python scripts/eval_nli_ft.py [--prepared data/prepared]
Output: results/raw_metrics/runs_ft/eval/nli_ft_eval.json and
        results/raw_metrics/runs_ft/rerank/mams_acsa_test_BM25pool_{zs,ft}_devsel.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspectir.benchmark.lexicon import AspectLexicon  # noqa: E402
from aspectir.benchmark.parser import parse_query  # noqa: E402
from aspectir.evaluation.metrics import evaluate_run  # noqa: E402
from aspectir.opinion.extractor import DocOpinionScores  # noqa: E402
from aspectir.opinion.finetune_data import build_nli_examples  # noqa: E402
from aspectir.pipeline import load_prepared_split  # noqa: E402
from aspectir.reranking.combine import fuse  # noqa: E402
from aspectir.reranking.stage import constraint_scores  # noqa: E402
from aspectir.retrieval.bm25 import BM25Retriever  # noqa: E402

RM = ROOT / "results" / "raw_metrics"
GRIDS = {
    "zs": {s: RM / f"runs/opinion/mams_acsa_{s}_pairs_grid.json" for s in ("dev", "test")},
    "ft": {s: RM / f"runs_ft/opinion_ft/mams_acsa_{s}_pairs_grid.json" for s in ("dev", "test")},
}
LAMS = [round(i / 10, 1) for i in range(11)]
AGGS = ("mean", "product", "min")
NORMS = ("minmax", "raw")
OPPOSITE = {"positive": "negative", "negative": "positive"}
ARCHIVED_BM25_DIAG = {"polarity_mismatch@10": 0.2242, "partial_constraint_rate@10": 0.2268}


class Split:
    def __init__(self, prepared: Path, split: str, lexicon: AspectLexicon):
        docs, anns, queries, qrels = load_prepared_split(prepared, "mams_acsa", split)
        self.docs, self.queries = docs, queries
        self.qrels: dict[str, dict[str, int]] = {}
        for qid, did, rel in qrels:
            self.qrels.setdefault(qid, {})[did] = rel
        self.gold = {a.doc_id: {(o.aspect, o.sentiment) for o in a.opinions if o.aspect} for a in anns}
        self.parsed = {}
        for q in queries:
            p = parse_query(q.text, lexicon)
            self.parsed[q.query_id] = [(c.aspect, c.sentiment) for c in p.constraints] if p.ok else None


def rerank(sp: Split, pools, grid, lam: float, agg: str, norm: str, aspects) -> dict:
    run = {}
    for q in sp.queries:
        pool = pools[q.query_id]
        cons = sp.parsed[q.query_id]
        if cons is None:  # parse failure: unchanged first stage (never gold constraints)
            run[q.query_id] = dict(pool)
            continue
        op = {d: constraint_scores(d, cons, grid, aspects, agg) for d in pool}  # type: ignore[arg-type]
        run[q.query_id] = fuse(pool, op, lam=lam, agg=agg, normalization=norm)  # type: ignore[arg-type]
    return run


def macro_ndcg(run, qrels) -> float:
    return evaluate_run(run, qrels, ks=(10, 100)).macro["ndcg@10"]


def top10(scores: dict[str, float]) -> list[str]:
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]


def diagnostics(sp: Split, run) -> dict:
    """Spec definitions (PROJECT_SPEC.md; paper Section 5), gold labels only."""
    mism, part = [], []
    for q in sp.queries:
        cons = [(c.aspect, c.sentiment) for c in q.constraints]
        top = top10(run[q.query_id])
        m = p = 0
        for d in top:
            g = sp.gold.get(d, set())
            aspects_present = {a for a, _ in g}
            sat = [((a in aspects_present) if s is None else ((a, s) in g)) for a, s in cons]
            if any(s in OPPOSITE and (a, OPPOSITE[s]) in g and (a, s) not in g for a, s in cons):
                m += 1
            if any(sat) and not all(sat):
                p += 1
        mism.append(m / 10)
        part.append(p / 10)
    return {"polarity_mismatch@10": round(sum(mism) / len(mism), 4),
            "partial_constraint_rate@10": round(sum(part) / len(part), 4)}


def payload(run, qrels, *, lam, agg, norm, extra) -> dict:
    m = evaluate_run(run, qrels, ks=(10, 100)).as_dict()
    m.update({"lambda": lam, "aggregation": agg, "normalization": norm,
              "track": "natural_language", "fixture_grade": False} | extra)
    return m


def grid_stats(path: Path, sp: Split) -> dict:
    scores = json.loads(path.read_text(encoding="utf-8"))["scores"]
    vals = [v for cells in scores.values() for v in cells.values()]
    # per (sentence, aspect): does any polarity reach 0.5? split by gold label presence
    labelled, unlabelled = [], []
    for doc, cells in scores.items():
        gold_aspects = {a for a, _ in sp.gold.get(doc, set())}
        for aspect in sorted({k.split("||")[0] for k in cells} - {"drinks"}):  # MAMS has no drinks labels
            hit = any(cells[f"{aspect}||{p}"] >= 0.5 for p in ("positive", "negative", "neutral"))
            (labelled if aspect in gold_aspects else unlabelled).append(hit)
    return {"cells": len(vals),
            "share_gt_0.5": round(sum(v > 0.5 for v in vals) / len(vals), 4),
            "share_gt_0.95": round(sum(v > 0.95 for v in vals) / len(vals), 4),
            "labelled_aspects_with_a_polarity_ge_0.5": round(sum(labelled) / len(labelled), 4),
            "unlabelled_aspects_with_a_polarity_ge_0.5": round(sum(unlabelled) / len(unlabelled), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", type=Path, default=ROOT / "data" / "prepared")
    args = ap.parse_args()

    lexicon = AspectLexicon.load("restaurant")
    aspects = list(lexicon.aspects)
    splits = {s: Split(args.prepared, s, lexicon) for s in ("dev", "test")}
    grids = {k: {s: DocOpinionScores.load(p) for s, p in v.items()} for k, v in GRIDS.items()}
    out: dict = {"grid_stats_test": {k: grid_stats(v["test"], splits["test"]) for k, v in GRIDS.items()}}

    # ---- BM25 pools (identical to the archived BM25 run: checked below)
    pools = {}
    for s, sp in splits.items():
        r = BM25Retriever(sp.docs, k1=1.5, b=0.75)
        pools[s] = {q.query_id: dict(r.search(q.text)[:100]) for q in sp.queries}
    archived = json.loads((RM / "runs/bm25/test/metrics.json").read_text(encoding="utf-8"))["per_query"]
    fresh = evaluate_run(pools["test"], splits["test"].qrels, ks=(10, 100)).per_query
    worst = max(abs(fresh[q]["ndcg@10"] - archived[q]["ndcg@10"]) for q in archived)
    assert worst < 1e-9, f"BM25 pool differs from the archived run (max |diff| {worst})"
    out["bm25"] = {s: round(macro_ndcg(pools[s], splits[s].qrels), 4) for s in splits}

    out["bm25_pool"] = {}
    test_runs = {}
    for k in ("zs", "ft"):
        dev = {}
        for norm in NORMS:
            for agg in AGGS:
                for lam in LAMS:
                    dev[(norm, agg, lam)] = macro_ndcg(
                        rerank(splits["dev"], pools["dev"], grids[k]["dev"], lam, agg, norm, aspects),
                        splits["dev"].qrels)
        # dev-best; ties keep the first in (minmax, raw) x (mean, product, min) x ascending lambda
        best = max(dev, key=lambda c: round(dev[c], 6))
        norm, agg, lam = best
        run = rerank(splits["test"], pools["test"], grids[k]["test"], lam, agg, norm, aspects)
        test_runs[k] = run
        p = payload(run, splits["test"].qrels, lam=lam, agg=agg, norm=norm,
                    extra={"pool": "bm25", "scorer": {"zs": "zero-shot NLI", "ft": "fine-tuned NLI"}[k],
                           "selected_on": "dev", "dev_ndcg@10": round(dev[best], 6)})
        (RM / "runs_ft" / "rerank").mkdir(parents=True, exist_ok=True)
        (RM / "runs_ft" / "rerank" / f"mams_acsa_test_BM25pool_{k}_devsel.json").write_text(
            json.dumps(p, indent=2), encoding="utf-8")
        out["bm25_pool"][k] = {
            "dev_choice": {"normalization": norm, "aggregation": agg, "lambda": lam},
            "dev_ndcg@10": round(dev[best], 4),
            "test_ndcg@10": round(p["macro"]["ndcg@10"], 4),
            "dev_curves": {f"{n}/{a}": {str(l): round(dev[(n, a, l)], 4) for l in LAMS}
                           for n in NORMS for a in AGGS},
        }

    # ---- hybrid dev pool, lambda = 1 (opinion score alone)
    hyb = json.loads((RM / "runs_ft/eval/hybrid_dev_pool.json").read_text(encoding="utf-8"))["pool"]
    hyb = {q: {d: 0.0 for d in docs} for q, docs in hyb.items()}
    out["hybrid_dev_lambda1"] = {
        k: {agg: round(macro_ndcg(rerank(splits["dev"], hyb, grids[k]["dev"], 1.0, agg, "minmax", aspects),
                                  splits["dev"].qrels), 4) for agg in AGGS}
        for k in ("zs", "ft")}
    out["hybrid_dev_pool_recall@100"] = round(evaluate_run(hyb, splits["dev"].qrels, ks=(100,)).macro["recall@100"], 4)

    # ---- diagnostics on test
    bm25_diag = diagnostics(splits["test"], pools["test"])
    assert bm25_diag == ARCHIVED_BM25_DIAG, f"diagnostics do not reproduce the archived BM25 values: {bm25_diag}"
    out["diagnostics_test"] = {"BM25": bm25_diag,
                               "BM25 + zero-shot NLI": diagnostics(splits["test"], test_runs["zs"]),
                               "BM25 + fine-tuned NLI": diagnostics(splits["test"], test_runs["ft"])}

    # ---- NLI training set (train split only), sizes
    ex = build_nli_examples(prepared_dir=args.prepared, dataset="mams_acsa", split="train")
    out["nli_training_set"] = {"examples": len(ex),
                               "entailment": sum(e["label"] == "entailment" for e in ex),
                               "contradiction": sum(e["label"] == "contradiction" for e in ex),
                               "train_sentences": len({e["premise"] for e in ex})}
    meta = json.loads((RM / "runs_ft/nli_v1/finetune_meta.json").read_text(encoding="utf-8"))
    out["nli_training_set"]["matches_training_run"] = (
        len(ex) == meta["train_examples"] + meta["val_examples"])

    (RM / "runs_ft" / "eval" / "nli_ft_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    brief = {k: v for k, v in out.items() if k != "bm25_pool"}
    brief["bm25_pool"] = {k: {kk: vv for kk, vv in v.items() if kk != "dev_curves"}
                          for k, v in out["bm25_pool"].items()}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
