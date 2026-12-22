"""Fine-tuned NLI on the stronger candidate pools, and its transfer (D-030).

CPU only, a few seconds: no model is called. Reads cached score grids and
top-100 candidate pools (`runs_ft/pools/*.json.gz`, cut from the run files).

1. Hybrid and T1 pools: full dev sweep (normalization x aggregation x lambda)
   for both NLI scorers; the archived test runs must equal the dev choice.
2. Diagnostics on test: polarity mismatch, partial rate, paired flip. The
   five archived systems must reproduce first.
3. T1 pools of the two other training seeds with the same frozen setting.
4. Pair-F1 thresholds: the dev sweep behind the 0.95 threshold.
5. Transfer to the two ACOS test sets: pair F1, and reranking of the BM25
   pool with the settings chosen on MAMS dev (nothing is tuned on ACOS).

Usage (repository root):
    python scripts/eval_ft_pools.py                    # evaluate
    python scripts/eval_ft_pools.py --import-runs DIR  # first cut the pools from DIR
Output: results/raw_metrics/runs_ft/eval/ft_pools_eval.json and
        results/raw_metrics/runs_ft/rerank/*.json (per-query files)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "paper/aspectir/scripts")]

import eval_nli_ft as E  # noqa: E402
from compute_stats import compare  # noqa: E402

from aspectir.benchmark import satisfies_all  # noqa: E402
from aspectir.benchmark.lexicon import AspectLexicon  # noqa: E402
from aspectir.evaluation.metrics import evaluate_run  # noqa: E402
from aspectir.io_utils import read_trec_run  # noqa: E402
from aspectir.opinion.eval import evaluate_opinion_pairs  # noqa: E402
from aspectir.opinion.extractor import DocOpinionScores  # noqa: E402
from aspectir.pipeline import load_prepared_split  # noqa: E402
from aspectir.retrieval.bm25 import BM25Retriever  # noqa: E402

RM = ROOT / "results" / "raw_metrics"
POOLS = RM / "runs_ft" / "pools"
SOURCES = {
    "hybrid_dev": "runs/hybrid-Qwen__Qwen3-Embedding-0.6B/dev",
    "hybrid_test": "runs/hybrid-Qwen__Qwen3-Embedding-0.6B/test",
    "t1_dev": "runs_b/eval_m_t1_s42_dev",
    "t1_test": "runs_b/eval_m_t1_s42_test",
    "t1_s123_test": "runs_b/eval_m_t1_s123_test",
    "t1_s456_test": "runs_b/eval_m_t1_s456_test",
}
SENTS = ("positive", "negative", "neutral")


def import_runs(src: Path) -> None:
    POOLS.mkdir(parents=True, exist_ok=True)
    for name, rel in SOURCES.items():
        run = read_trec_run(src / rel / "run.trec")
        pool = {q: dict(sorted(dict(v).items(), key=lambda kv: (-kv[1], kv[0]))[:100])
                for q, v in sorted(run.items())}
        # mtime=0 keeps the file identical across runs
        (POOLS / f"{name}.json.gz").write_bytes(gzip.compress(json.dumps(pool).encode(), mtime=0))


def load_pool(name: str) -> dict[str, dict[str, float]]:
    return json.loads(gzip.decompress((POOLS / f"{name}.json.gz").read_bytes()))


class Reranker:
    """One pool with one score grid; constraint scores are computed once per aggregator."""

    def __init__(self, sp: E.Split, pool, grid, aspects):
        self.sp, self.pool, self.grid, self.aspects = sp, pool, grid, aspects
        self.op: dict = {}

    def run(self, norm: str, agg: str, lam: float) -> dict:
        if agg not in self.op:
            self.op[agg] = {q: None if c is None else
                            {d: E.constraint_scores(d, c, self.grid, self.aspects, agg) for d in self.pool[q]}
                            for q, c in self.sp.parsed.items()}
        return {q: dict(self.pool[q]) if o is None else
                E.fuse(self.pool[q], o, lam=lam, agg=agg, normalization=norm)
                for q, o in self.op[agg].items()}


def per_query(run, sp) -> dict:
    return evaluate_run(run, sp.qrels, ks=(10, 100)).per_query


def paired_flip(sp: E.Split, ann_by, run) -> dict:
    """For each pair of conflict queries with swapped polarities, every sentence
    that is relevant to exactly one of them must be in that query's top 10 and
    out of the other's. ``strict`` needs both decisions right."""
    conflict = [q for q in sp.queries if q.type == "two_aspect_conflict"]

    def key(q, swap=False):
        return {(c.aspect, E.OPPOSITE.get(c.sentiment, c.sentiment) if swap else c.sentiment)
                for c in q.constraints}

    items = strict = half = 0
    seen: set = set()
    for q in conflict:
        twin = next((t for t in conflict if t.query_id != q.query_id and key(t) == key(q, True)), None)
        if twin is None or (twin.query_id, q.query_id) in seen:
            continue
        seen.add((q.query_id, twin.query_id))
        top_q, top_t = E.top10(run[q.query_id]), E.top10(run[twin.query_id])
        for d, ann in ann_by.items():
            rel_q, rel_t = satisfies_all(ann, q.constraints), satisfies_all(ann, twin.constraints)
            if rel_q == rel_t:
                continue
            items += 1
            ok_q, ok_t = (d in top_q) == rel_q, (d in top_t) == rel_t
            strict += ok_q and ok_t
            half += ok_q != ok_t
    return {"support": items, "strict_both": round(strict / items, 4),
            "with_half_credit": round((strict + 0.5 * half) / items, 4)}


def pair_f1(gold, grid, aspects, sents, thr: float) -> dict:
    pred = {d: [(a, s) for a in aspects for s in sents if (grid.get(d, a, s) or 0.0) >= thr] for d in gold}
    r = evaluate_opinion_pairs(gold, pred)
    return {"p": r.micro_p, "r": r.micro_r, "f1": r.micro_f1, "macro_f1": r.macro_f1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-runs", type=Path)
    args = ap.parse_args()
    if args.import_runs:
        import_runs(args.import_runs)

    lex = AspectLexicon.load("restaurant")
    aspects = list(lex.aspects)
    prepared = ROOT / "data" / "prepared"
    splits = {s: E.Split(prepared, s, lex) for s in ("dev", "test")}
    test = splits["test"]
    grids = {k: {s: DocOpinionScores.load(p) for s, p in v.items()} for k, v in E.GRIDS.items()}
    pools = {k: load_pool(k) for k in SOURCES}
    ann_by = {s: {a.doc_id: a for a in load_prepared_split(prepared, "mams_acsa", s)[1]} for s in splits}
    out: dict = {"pools": {}}

    # ---- 1. dev sweeps
    test_rr = {}
    for pool in ("hybrid", "t1"):
        out["pools"][pool] = {s: {"ndcg@10": round(E.macro_ndcg(pools[f"{pool}_{s}"], splits[s].qrels), 4)}
                              for s in splits}
        for k in ("zs", "ft"):
            dev_rr = Reranker(splits["dev"], pools[f"{pool}_dev"], grids[k]["dev"], aspects)
            test_rr[pool, k] = Reranker(test, pools[f"{pool}_test"], grids[k]["test"], aspects)
            dev = {(n, a, l): E.macro_ndcg(dev_rr.run(n, a, l), splits["dev"].qrels)
                   for n in E.NORMS for a in E.AGGS for l in E.LAMS}
            best = max(dev, key=lambda c: round(dev[c], 6))
            out["pools"][pool][k] = {
                "dev_choice": dict(zip(("normalization", "aggregation", "lambda"), best)),
                "dev_ndcg@10": round(dev[best], 4),
                "test_ndcg@10": round(E.macro_ndcg(test_rr[pool, k].run(*best), test.qrels), 4),
                "dev_curves": {f"{n}/{a}": {str(l): round(dev[n, a, l], 4) for l in E.LAMS}
                               for n in E.NORMS for a in E.AGGS}}

    # ---- the archived test runs, rebuilt
    runs = {
        "BM25": {q.query_id: dict(r) for q, r in
                 ((q, bm.search(q.text)[:100]) for bm in [BM25Retriever(test.docs, k1=1.5, b=0.75)]
                  for q in test.queries)},
        "hybrid_B4": pools["hybrid_test"],
        "T1_matched": pools["t1_test"],
        "O3_hybrid": test_rr["hybrid", "zs"].run("minmax", "product", 0.5),
        "T2R_matched": test_rr["t1", "zs"].run("minmax", "product", 0.4),
        "hybrid_FT": test_rr["hybrid", "ft"].run("raw", "mean", 0.5),
        "T1_FT": test_rr["t1", "ft"].run("raw", "mean", 0.8),
        # same setting as hybrid_FT, so only the scorer differs
        "hybrid_ZS_same_setting": test_rr["hybrid", "zs"].run("raw", "mean", 0.5),
    }
    for name, setting in (("hybrid", ("raw", "mean", 0.5)), ("t1", ("raw", "mean", 0.8))):
        got = tuple(out["pools"][name]["ft"]["dev_choice"].values())
        assert got == setting, f"{name}: archived setting {setting} is not the dev choice {got}"
    for name, rel in (("hybrid_FT", "runs_ft/rerank/mams_acsa_test_O3FT_FROZEN.json"),
                      ("T1_FT", "runs_ft/rerank/mams_acsa_test_FT_t1_FROZEN.json")):
        old = json.loads((RM / rel).read_text(encoding="utf-8"))["per_query"]
        new = per_query(runs[name], test)
        assert max(abs(old[q]["ndcg@10"] - new[q]["ndcg@10"]) for q in old) < 1e-6, f"{name} does not reproduce"

    # ---- 2. diagnostics, archived systems first
    diag = {n: E.diagnostics(test, r) | {"paired_flip": paired_flip(test, ann_by["test"], r)}
            for n, r in runs.items()}
    archived = json.loads((RM / "runs/diagnostics/secondary_metrics_test.json").read_text(encoding="utf-8"))
    for n, v in archived.items():
        assert diag[n] == v, f"diagnostics for {n} do not reproduce: {diag[n]} vs {v}"
    out["diagnostics_test"] = diag

    # ---- 3. other seeds of the T1 retriever, same setting, no selection
    hyb_pq = per_query(runs["hybrid_FT"], test)
    out["t1_seeds"] = {"s42": round(E.macro_ndcg(runs["T1_FT"], test.qrels), 4)}
    for s in ("s123", "s456"):
        r = Reranker(test, pools[f"t1_{s}_test"], grids["ft"]["test"], aspects).run("raw", "mean", 0.8)
        out["t1_seeds"][s] = round(E.macro_ndcg(r, test.qrels), 4)
        out["t1_seeds"][f"{s}_minus_hybrid_ft"] = compare(s, per_query(r, test), hyb_pq)

    # ---- 4. pair-F1 threshold sweep on dev ("drinks" is in the lexicon but never labelled in MAMS)
    mams = [a for a in aspects if a != "drinks"]
    thr = [round(i / 20, 2) for i in range(6, 20)]
    out["pair_f1_mams"] = {"aspects": "the 8 MAMS aspects"}
    for k in ("zs", "ft"):
        dev = {t: pair_f1(ann_by["dev"], grids[k]["dev"], mams, SENTS, t)["f1"] for t in thr}
        best = max(thr, key=lambda t: dev[t])
        out["pair_f1_mams"][k] = {
            "dev_curve": {str(t): v for t, v in dev.items()}, "dev_choice": best,
            "test_at_dev_choice": pair_f1(ann_by["test"], grids[k]["test"], mams, SENTS, best),
            "test_at_0.5": pair_f1(ann_by["test"], grids[k]["test"], mams, SENTS, 0.5),
            "test_at_0.95": pair_f1(ann_by["test"], grids[k]["test"], mams, SENTS, 0.95)}

    # ---- 5. transfer to ACOS
    bm25_choice = json.loads((RM / "runs_ft/eval/nli_ft_eval.json").read_text(encoding="utf-8"))["bm25_pool"]
    out["acos"] = {}
    for ds, dom, short in (("acos_restaurant", "restaurant", "rest16"), ("acos_laptop", "laptop", "laptop")):
        lx = AspectLexicon.load(dom)
        asp = list(lx.aspects)
        sp = E.Split.__new__(E.Split)
        docs, anns, queries, qrels = load_prepared_split(ROOT / "data/prepared_acos", ds, "test")
        sp.docs, sp.queries, sp.qrels = docs, queries, {}
        for qid, did, rel in qrels:
            sp.qrels.setdefault(qid, {})[did] = rel
        sp.parsed = {}
        for q in queries:
            p = E.parse_query(q.text, lx)
            sp.parsed[q.query_id] = [(c.aspect, c.sentiment) for c in p.constraints] if p.ok else None
        gold = {a.doc_id: a for a in anns}
        polar = {d: a.model_copy(update={"opinions": [o for o in a.opinions if o.sentiment != "neutral"]})
                 for d, a in gold.items()}
        labelled = [a for a in asp if a in {o.aspect for x in anns for o in x.opinions}]
        bm = BM25Retriever(docs, k1=1.5, b=0.75)
        pool = {q.query_id: dict(bm.search(q.text)[:100]) for q in queries}
        old = json.loads((RM / f"runs_acos/bm25/{ds}/test/metrics.json").read_text(encoding="utf-8"))["macro"]
        first = E.macro_ndcg(pool, sp.qrels)
        assert abs(first - old["ndcg@10"]) < 1e-5, f"{ds}: BM25 {first} differs from archived {old['ndcg@10']}"
        row: dict = {"needs": len({q.need_id for q in queries}), "queries": len(queries), "docs": len(docs),
                     "bm25_ndcg@10": round(first, 4), "pair_f1": {}, "rerank_ndcg@10": {},
                     "aspects_never_labelled": sorted(set(asp) - set(labelled))}
        pq = {"bm25": per_query(pool, sp)}
        for k, tag in (("zs", "zeroshot"), ("ft", "nli_v1")):
            grid = DocOpinionScores.load(RM / f"runs_ft/opinion_acos/acos_{short}_test_{tag}_grid.json")
            row["pair_f1"][k] = {f"{n}@{t}": pair_f1(g, grid, a, s, t) for t in (0.5, 0.95)
                                 for n, g, a, s in (("all", gold, asp, SENTS),
                                                    ("polar_labelled", polar, labelled, SENTS[:2]))}
            c = bm25_choice[k]["dev_choice"]
            r = Reranker(sp, pool, grid, asp).run(c["normalization"], c["aggregation"], c["lambda"])
            pq[k] = per_query(r, sp)
            row["rerank_ndcg@10"][k] = round(E.macro_ndcg(r, sp.qrels), 4)
        row["comparisons"] = [compare("ft - zs", pq["ft"], pq["zs"]), compare("zs - bm25", pq["zs"], pq["bm25"]),
                              compare("ft - bm25", pq["ft"], pq["bm25"])]
        out["acos"][ds] = row

    (RM / "runs_ft/eval/ft_pools_eval.json").write_text(json.dumps(out, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
    for v in out["pools"].values():
        for k in ("zs", "ft"):
            del v[k]["dev_curves"]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
