"""Seen/unseen-signature slice and qrel-density statistics.

Needs the prepared MAMS benchmark (queries.jsonl, qrels.tsv per split), which
`python -m aspectir prepare --config configs/baseline.yaml` rebuilds
deterministically from the public MAMS-ACSA files. Before computing anything,
the script checks that the rebuilt benchmark is the one the runs used: identical
query ids per split and identical per-query BM25 nDCG@10 against the archived run.

A test need is "seen" if its signature (need_id) also occurs among the dev needs.
Slice scores are means over the slice's queries, taken from the archived per-query
run files; they therefore average back exactly to the all-query numbers.

Usage (repository root):
    python paper/aspectir/scripts/signature_slices.py --prepared data/prepared [--runs runs]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RM = ROOT / "results" / "raw_metrics"
OUT = Path(__file__).resolve().parents[1] / "generated"

SYSTEMS = {
    "BM25": "runs/bm25/test/metrics.json",
    "Qwen3-0.6B": "runs/dense-Qwen__Qwen3-Embedding-0.6B/test/metrics.json",
    "Qwen3-4B": "runs_b/eval_base4b_test/metrics.json",
    "Hybrid B4": "runs/hybrid-Qwen__Qwen3-Embedding-0.6B/test/metrics.json",
    "T1 (s42)": "runs_b/eval_m_t1_s42_test/metrics.json",
    "NLI on B4": "runs/rerank/mams_acsa_test_FROZEN_hybrid_lam0.5_product.json",
    "T2R": "runs/rerank/mams_acsa_test_MATCHED_T2R_lam0.4_product.json",
    "NLI-FT on B4": "runs_ft/rerank/mams_acsa_test_O3FT_FROZEN.json",
    "NLI-FT on T1": "runs_ft/rerank/mams_acsa_test_FT_t1_FROZEN.json",
    "NLI-FT on BM25": "runs_ft/rerank/mams_acsa_test_BM25pool_ft_devsel.json",
    "NLI on BM25 (dev-sel.)": "runs_ft/rerank/mams_acsa_test_BM25pool_zs_devsel.json",
}


def load_queries(prepared: Path, split: str) -> list[dict]:
    path = prepared / "mams_acsa" / split / "queries.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_qrels(prepared: Path, split: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in (prepared / "mams_acsa" / split / "qrels.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")  # TREC format: qid, iteration, doc_id, relevance
        if len(parts) == 4 and parts[3].strip().isdigit() and int(parts[3]) > 0:
            counts[parts[0]] = counts.get(parts[0], 0) + 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--runs", type=Path, default=None,
                    help="runs dir of a fresh BM25 retrieve on the rebuilt benchmark (optional check)")
    args = ap.parse_args()

    dev_q, test_q = load_queries(args.prepared, "dev"), load_queries(args.prepared, "test")
    archived = json.loads((RM / SYSTEMS["BM25"]).read_text(encoding="utf-8"))["per_query"]

    # ---- identity checks: same query ids, same BM25 per-query scores
    test_ids = sorted(q["query_id"] for q in test_q)
    assert test_ids == sorted(archived), "rebuilt test query ids differ from the archived runs"
    if args.runs is not None:
        fresh = json.loads((args.runs / "bm25" / "test" / "metrics.json").read_text(encoding="utf-8"))["per_query"]
        worst = max(abs(fresh[q]["ndcg@10"] - archived[q]["ndcg@10"]) for q in archived)
        assert worst < 1e-9, f"rebuilt BM25 per-query nDCG differs (max |diff| {worst})"

    dev_needs = {q["need_id"] for q in dev_q}
    need_of = {q["query_id"]: q["need_id"] for q in test_q}
    unseen_q = sorted(q for q, n in need_of.items() if n not in dev_needs)
    seen_q = sorted(q for q, n in need_of.items() if n in dev_needs)
    pos = load_qrels(args.prepared, "test")

    out = {
        "test_needs": len(set(need_of.values())),
        "unseen_needs": len({need_of[q] for q in unseen_q}),
        "unseen_queries": len(unseen_q),
        "seen_queries": len(seen_q),
        "positives_per_query_all": round(statistics.mean(pos[q] for q in need_of), 2),
        "positives_per_query_max": max(pos[q] for q in need_of),
        "positives_per_query_unseen": round(statistics.mean(pos[q] for q in unseen_q), 2),
        "positives_per_query_seen": round(statistics.mean(pos[q] for q in seen_q), 2),
        "identical_query_strings_test_in_dev": len({q["text"] for q in test_q} & {q["text"] for q in dev_q}),
        "distinct_test_query_strings": len({q["text"] for q in test_q}),
        "unseen_signatures": sorted({need_of[q] for q in unseen_q}),
        "slices": {},
    }
    for name, rel in SYSTEMS.items():
        pq = json.loads((RM / rel).read_text(encoding="utf-8"))["per_query"]
        row = {}
        for metric in ("ndcg@10", "recall@100"):
            row[metric] = {
                "all": round(statistics.mean(pq[q][metric] for q in need_of), 4),
                "unseen": round(statistics.mean(pq[q][metric] for q in unseen_q), 4),
                "seen": round(statistics.mean(pq[q][metric] for q in seen_q), 4),
            }
        out["slices"][name] = row

    # ---- paired comparisons inside each slice (need-level bootstrap + sign-flip test)
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from aspectir.evaluation.metrics import paired_bootstrap_needs
    from compute_stats import randomization_p, need_scores, wtl

    def per_query(name: str) -> dict:
        return json.loads((RM / SYSTEMS[name]).read_text(encoding="utf-8"))["per_query"]

    pairs = [("NLI on B4", "Hybrid B4"), ("T2R", "T1 (s42)"), ("T2R", "Qwen3-4B"),
             ("T1 (s42)", "Qwen3-0.6B"), ("T2R", "BM25"), ("NLI on B4", "Qwen3-4B"),
             ("NLI-FT on B4", "NLI on B4"), ("NLI-FT on B4", "Qwen3-4B"),
             ("NLI-FT on BM25", "NLI on BM25 (dev-sel.)"),
             ("NLI-FT on T1", "T2R"), ("NLI-FT on T1", "Qwen3-4B"),
             ("NLI-FT on T1", "NLI-FT on B4")]
    out["slice_comparisons"] = []
    for a_name, b_name in pairs:
        pa, pb = per_query(a_name), per_query(b_name)
        for slice_name, qs in (("unseen", unseen_q), ("seen", seen_q)):
            sa = {q: pa[q] for q in qs}
            sb = {q: pb[q] for q in qs}
            q2n = {q: need_of[q] for q in qs}
            boot = paired_bootstrap_needs(sa, sb, q2n, "ndcg@10", samples=2000, seed=42)
            na = {need_of[q]: 0.0 for q in qs}
            nb = dict(na)
            cnt = {n: 0 for n in na}
            for q in qs:
                na[need_of[q]] += pa[q]["ndcg@10"]; nb[need_of[q]] += pb[q]["ndcg@10"]; cnt[need_of[q]] += 1
            na = {n: v / cnt[n] for n, v in na.items()}
            nb = {n: v / cnt[n] for n, v in nb.items()}
            out["slice_comparisons"].append({
                "a": a_name, "b": b_name, "slice": slice_name,
                "diff": round(boot["diff_mean"], 4),
                "ci": [round(boot["ci_lo"], 4), round(boot["ci_hi"], 4)],
                "p_perm": round(randomization_p(na, nb), 4),
                "win_tie_loss": list(wtl(na, nb)),
                "needs": boot["support"],
            })

    # ---- template defect: the second template of the two-aspect same-polarity kind
    # always says "praising", so for negative/neutral needs the wording contradicts
    # the qrels (and the parser reads it as positive). Re-evaluate without them.
    def contradicts(q: dict) -> bool:
        return (q["type"] == "two_aspect_same" and q["variant"] == "template_2"
                and any(c["sentiment"] != "positive" for c in q["constraints"]))
    defect = sorted(q["query_id"] for q in test_q if contradicts(q))
    clean = sorted(q for q in need_of if q not in set(defect))
    out["template_defect"] = {
        "test_queries": len(defect),
        "needs_affected": len({need_of[q] for q in defect}),
        "per_split": {sp: sum(contradicts(q) for q in load_queries(args.prepared, sp))
                      for sp in ("train", "dev", "test")},
        "clean_ndcg@10": {},
        "clean_comparisons": [],
    }
    for name in SYSTEMS:
        pq = per_query(name)
        out["template_defect"]["clean_ndcg@10"][name] = round(
            statistics.mean(pq[q]["ndcg@10"] for q in clean), 4)
    for a_name, b_name in [("NLI on B4", "Hybrid B4"), ("T2R", "T1 (s42)"),
                           ("T2R", "Qwen3-4B"), ("T2R", "BM25"),
                           ("NLI-FT on B4", "NLI on B4"), ("NLI-FT on B4", "Qwen3-4B"),
                           ("NLI-FT on BM25", "NLI on BM25 (dev-sel.)"),
                           ("NLI-FT on T1", "T2R"), ("NLI-FT on T1", "NLI-FT on B4")]:
        pa, pb = per_query(a_name), per_query(b_name)
        sa, sb = {q: pa[q] for q in clean}, {q: pb[q] for q in clean}
        boot = paired_bootstrap_needs(sa, sb, {q: need_of[q] for q in clean},
                                      "ndcg@10", samples=2000, seed=42)
        out["template_defect"]["clean_comparisons"].append({
            "a": a_name, "b": b_name, "diff": round(boot["diff_mean"], 4),
            "ci": [round(boot["ci_lo"], 4), round(boot["ci_hi"], 4)], "needs": boot["support"]})
    # T1 - T2 (3-seed average) on the clean subset
    seeds = {arm: [json.loads((RM / f"runs_b/eval_m_{arm}_s{s}_test/metrics.json").read_text(
        encoding="utf-8"))["per_query"] for s in (42, 123, 456)] for arm in ("t1", "t2")}
    avg = {arm: {q: {"ndcg@10": sum(r[q]["ndcg@10"] for r in rs) / 3} for q in clean}
           for arm, rs in seeds.items()}
    boot = paired_bootstrap_needs(avg["t1"], avg["t2"], {q: need_of[q] for q in clean},
                                  "ndcg@10", samples=2000, seed=42)
    out["template_defect"]["clean_comparisons"].append({
        "a": "T1 (3-seed avg)", "b": "T2 (3-seed avg)", "diff": round(boot["diff_mean"], 4),
        "ci": [round(boot["ci_lo"], 4), round(boot["ci_hi"], 4)], "needs": boot["support"]})
    pr = json.loads((RM / "runs_b/qwen_rerank/Qwen__Qwen3-Reranker-4B/test/metrics.json").read_text(
        encoding="utf-8"))["per_query"]
    ph = per_query("Hybrid B4")
    boot = paired_bootstrap_needs({q: pr[q] for q in clean}, {q: ph[q] for q in clean},
                                  {q: need_of[q] for q in clean}, "ndcg@10", samples=2000, seed=42)
    out["template_defect"]["clean_comparisons"].append({
        "a": "Reranker-4B", "b": "Hybrid B4", "diff": round(boot["diff_mean"], 4),
        "ci": [round(boot["ci_lo"], 4), round(boot["ci_hi"], 4)], "needs": boot["support"]})
    out["test_signatures_in_train"] = len(set(need_of.values()) & {
        q["need_id"] for q in load_queries(args.prepared, "train")})

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signature_slices.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "unseen_signatures"}, indent=2))
    print("unseen signatures:", out["unseen_signatures"])


if __name__ == "__main__":
    main()
