"""Recompute every number the paper reports from the run artifacts.

Reads only results/raw_metrics/** (per-query metrics written by the runs) and
results/figures/lambda_curve_dev.json. Writes generated/stats.json and a
human-readable generated/stats.md. Nothing here is tuned or invented: every
value is a deterministic function of the artifact files.

Usage (from the repository root):
    python paper/aspectir/scripts/compute_stats.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from aspectir.evaluation.metrics import paired_bootstrap_needs  # noqa: E402

RM = ROOT / "results" / "raw_metrics"
OUT = Path(__file__).resolve().parents[1] / "generated"

RUNS = {
    # first stage (test)
    "bm25": "runs/bm25/test/metrics.json",
    "minilm": "runs/dense-sentence-transformers__all-MiniLM-L6-v2/test/metrics.json",
    "qwen06": "runs/dense-Qwen__Qwen3-Embedding-0.6B/test/metrics.json",
    "qwen4b": "runs_b/eval_base4b_test/metrics.json",
    "hybrid": "runs/hybrid-Qwen__Qwen3-Embedding-0.6B/test/metrics.json",
    # generic reranker (test, hybrid pool)
    "rr4b": "runs_b/qwen_rerank/Qwen__Qwen3-Reranker-4B/test/metrics.json",
    # trained retrievers (test, matched 1000-group masks, K=4, 64 steps)
    "t1_s42": "runs_b/eval_m_t1_s42_test/metrics.json",
    "t1_s123": "runs_b/eval_m_t1_s123_test/metrics.json",
    "t1_s456": "runs_b/eval_m_t1_s456_test/metrics.json",
    "t2_s42": "runs_b/eval_m_t2_s42_test/metrics.json",
    "t2_s123": "runs_b/eval_m_t2_s123_test/metrics.json",
    "t2_s456": "runs_b/eval_m_t2_s456_test/metrics.json",
    "a1_s42": "runs_b/eval_m_a1_s42_test/metrics.json",
    "a2_s42": "runs_b/eval_m_a2_s42_test/metrics.json",
    "a3_s42": "runs_b/eval_m_a3_s42_test/metrics.json",
    "t1_conv": "runs_b/eval_m_t1_conv_test/metrics.json",   # 256 steps (4x)
    "t2_conv": "runs_b/eval_m_t2_conv_test/metrics.json",
    "t1_4b": "runs_b/eval_b4_t1_test/metrics.json",
    "t2_4b": "runs_b/eval_b4_t2_test/metrics.json",
    "r16_t1": "runs_b/eval_r16v2_t1_test/metrics.json",
    "r16_t2": "runs_b/eval_r16v2_t2_test/metrics.json",
    # NLI reranking, one dev-frozen config per pool (test, single pass)
    "o3_bm25": "runs/rerank/mams_acsa_test_FROZEN_lam0.8_product.json",
    "o3_dense": "runs/rerank/mams_acsa_test_FROZEN_dense_lam0.4_product.json",
    "o3_hybrid": "runs/rerank/mams_acsa_test_FROZEN_hybrid_lam0.5_product.json",
    "t2r": "runs/rerank/mams_acsa_test_MATCHED_T2R_lam0.4_product.json",
    # fine-tuned NLI scorer (D-027): hybrid pool (raw fusion, mean, lambda 0.5) and the
    # BM25 pool with every choice made on dev (scripts/eval_nli_ft.py), zero-shot alongside
    "o3ft_hybrid": "runs_ft/rerank/mams_acsa_test_O3FT_FROZEN.json",
    # the same scorer on the T1 pool (D-030): setting = dev choice, re-derived by scripts/eval_ft_pools.py
    "t1ft": "runs_ft/rerank/mams_acsa_test_FT_t1_FROZEN.json",
    "bm25_ft": "runs_ft/rerank/mams_acsa_test_BM25pool_ft_devsel.json",
    "bm25_zs": "runs_ft/rerank/mams_acsa_test_BM25pool_zs_devsel.json",
    # dev-side references
    "hybrid_dev": "runs/hybrid-Qwen__Qwen3-Embedding-0.6B/dev/metrics.json",
    "rr06_dev": "runs/qwen_rerank/Qwen__Qwen3-Reranker-0.6B/dev/metrics.json",
    "rr4b_dev": "runs_b/qwen_rerank/Qwen__Qwen3-Reranker-4B/dev/metrics.json",
    "rr06ft_pointwise_dev": "runs_ft/b5_ft/pointwise_dev/metrics.json",   # D-028
    "rr06ft_pairwise_dev": "runs_ft/b5_ft/pairwise_dev/metrics.json",
}

METRICS = ["ndcg@10", "mrr@10", "p@10", "recall@100", "map@100"]


def load(key: str) -> dict:
    return json.loads((RM / RUNS[key]).read_text(encoding="utf-8"))


def need_of(qid: str) -> str:
    # q:<dataset>:<split>:<need_index>:<variant>
    parts = qid.split(":")
    return ":".join(parts[:4])


def per_query(key: str) -> dict[str, dict[str, float]]:
    return load(key)["per_query"]


def need_scores(pq: dict[str, dict[str, float]], metric: str = "ndcg@10") -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for qid, row in pq.items():
        by.setdefault(need_of(qid), []).append(row[metric])
    return {n: sum(v) / len(v) for n, v in by.items()}


def average_runs(keys: list[str]) -> dict[str, dict[str, float]]:
    """Seed-average per query (used for pooled-seed comparisons)."""
    runs = [per_query(k) for k in keys]
    out: dict[str, dict[str, float]] = {}
    for qid in runs[0]:
        out[qid] = {m: sum(r[qid][m] for r in runs) / len(runs) for m in runs[0][qid]}
    return out


def randomization_p(a: dict[str, float], b: dict[str, float], *, n: int = 10000,
                    seed: int = 20261214) -> float:
    """Two-sided paired sign-flip randomization test over needs."""
    needs = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in needs]
    obs = abs(sum(d))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        if abs(s) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def wtl(a: dict[str, float], b: dict[str, float], eps: float = 1e-9) -> tuple[int, int, int]:
    needs = sorted(set(a) & set(b))
    w = sum(1 for k in needs if a[k] - b[k] > eps)
    l = sum(1 for k in needs if b[k] - a[k] > eps)
    return w, len(needs) - w - l, l


def compare(name: str, pa: dict, pb: dict) -> dict:
    q2n = {q: need_of(q) for q in pa}
    boot = paired_bootstrap_needs(pa, pb, q2n, "ndcg@10", samples=2000, seed=42)
    na, nb = need_scores(pa), need_scores(pb)
    w, t, l = wtl(na, nb)
    return {
        "name": name,
        "a": round(statistics.mean(na.values()), 4),
        "b": round(statistics.mean(nb.values()), 4),
        "diff": round(boot["diff_mean"], 4),
        "ci": [round(boot["ci_lo"], 4), round(boot["ci_hi"], 4)],
        "p_perm": randomization_p(na, nb),
        "win_tie_loss": [w, t, l],
        "needs": boot["support"],
    }


def holm(results: list[dict]) -> None:
    order = sorted(range(len(results)), key=lambda i: results[i]["p_perm"])
    m = len(results)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * results[i]["p_perm"])
        running = max(running, adj)
        results[i]["p_holm"] = running


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats: dict = {"macro": {}, "comparisons": {}, "seeds": {}}

    for key in RUNS:
        m = load(key)["macro"]
        stats["macro"][key] = {k: round(m[k], 4) for k in METRICS if k in m}
        stats["macro"][key]["num_queries"] = load(key)["num_queries"]

    # seed summaries
    for arm in ("t1", "t2"):
        vals = [load(f"{arm}_s{s}")["macro"]["ndcg@10"] for s in (42, 123, 456)]
        stats["seeds"][arm] = {"values": [round(v, 4) for v in vals],
                               "mean": round(statistics.mean(vals), 4),
                               "std": round(statistics.stdev(vals), 4)}
    for arm in ("t1", "t2"):
        avg = average_runs([f"{arm}_s{s}" for s in (42, 123, 456)])
        stats["macro"][f"{arm}_avg"] = {
            m: round(statistics.mean(r[m] for r in avg.values()), 4) for m in METRICS}

    pq = {k: per_query(k) for k in RUNS if "dev" not in k}
    t1avg = average_runs(["t1_s42", "t1_s123", "t1_s456"])
    t2avg = average_runs(["t2_s42", "t2_s123", "t2_s456"])

    # preregistered family (Holm-adjusted together)
    family = [
        compare("O3(hybrid) - hybrid", pq["o3_hybrid"], pq["hybrid"]),
        compare("T2R - T1(s42)", pq["t2r"], pq["t1_s42"]),
        compare("T2R - frozen 4B", pq["t2r"], pq["qwen4b"]),
        compare("T1 - T2 (3-seed avg)", t1avg, t2avg),
        compare("Reranker-4B - hybrid", pq["rr4b"], pq["hybrid"]),
    ]
    holm(family)
    stats["comparisons"]["family"] = family

    descriptive = [
        compare("O3(BM25) - BM25", pq["o3_bm25"], pq["bm25"]),
        compare("O3(dense) - Qwen0.6B", pq["o3_dense"], pq["qwen06"]),
        compare("hybrid - BM25", pq["hybrid"], pq["bm25"]),
        compare("T2R - BM25", pq["t2r"], pq["bm25"]),
        compare("O3(hybrid) - frozen 4B", pq["o3_hybrid"], pq["qwen4b"]),
        compare("T1(s42) - frozen 0.6B", pq["t1_s42"], pq["qwen06"]),
        compare("T1 - T2 s42", pq["t1_s42"], pq["t2_s42"]),
        compare("T1 - T2 s123", pq["t1_s123"], pq["t2_s123"]),
        compare("T1 - T2 s456", pq["t1_s456"], pq["t2_s456"]),
        compare("T1 - T2 (256 steps)", pq["t1_conv"], pq["t2_conv"]),
        compare("T1 - T2 (4B)", pq["t1_4b"], pq["t2_4b"]),
        compare("A1 - T2 s42", pq["a1_s42"], pq["t2_s42"]),
        compare("A2 - T2 s42", pq["a2_s42"], pq["t2_s42"]),
        compare("A3 - T2 s42", pq["a3_s42"], pq["t2_s42"]),
        compare("T1 - T2 (rest16)", pq["r16_t1"], pq["r16_t2"]),
    ]
    stats["comparisons"]["descriptive"] = descriptive

    # fine-tuned NLI scorer (D-027): added after the primary analysis, so it is its
    # own family, Holm-adjusted within itself
    nli_ft = [
        compare("NLI-FT(hybrid) - NLI(hybrid)", pq["o3ft_hybrid"], pq["o3_hybrid"]),
        compare("NLI-FT(hybrid) - frozen 4B", pq["o3ft_hybrid"], pq["qwen4b"]),
        compare("NLI-FT(BM25) - NLI(BM25), both dev-selected", pq["bm25_ft"], pq["bm25_zs"]),
        # added with the T1-pool run (D-030)
        compare("NLI-FT(T1) - T2R", pq["t1ft"], pq["t2r"]),
        compare("NLI-FT(T1) - frozen 4B", pq["t1ft"], pq["qwen4b"]),
        compare("NLI-FT(T1) - NLI-FT(hybrid)", pq["t1ft"], pq["o3ft_hybrid"]),
    ]
    holm(nli_ft)
    stats["comparisons"]["nli_ft"] = nli_ft
    stats["comparisons"]["nli_ft_descriptive"] = [
        compare("NLI-FT(hybrid) - hybrid", pq["o3ft_hybrid"], pq["hybrid"]),
        compare("NLI-FT(hybrid) - T2R", pq["o3ft_hybrid"], pq["t2r"]),
        compare("NLI-FT(hybrid) - BM25", pq["o3ft_hybrid"], pq["bm25"]),
        compare("NLI-FT(BM25) - BM25", pq["bm25_ft"], pq["bm25"]),
        compare("NLI-FT(T1) - T1(s42)", pq["t1ft"], pq["t1_s42"]),
        compare("NLI-FT(T1) - BM25", pq["t1ft"], pq["bm25"]),
        compare("NLI(BM25, dev-selected) - BM25", pq["bm25_zs"], pq["bm25"]),
    ]

    # minimum detectable effect (paired, 80% power, two-sided alpha .05)
    def mde(pa: dict, pb: dict) -> float:
        na, nb = need_scores(pa), need_scores(pb)
        d = [na[k] - nb[k] for k in na]
        return round((1.96 + 0.8416) * statistics.stdev(d) / len(d) ** 0.5, 4)
    stats["mde"] = {
        "T2R - T1(s42)": mde(pq["t2r"], pq["t1_s42"]),
        "O3(hybrid) - hybrid": mde(pq["o3_hybrid"], pq["hybrid"]),
        "T1 - T2 (3-seed avg)": mde(t1avg, t2avg),
    }

    stats["lambda_curve_dev_bm25_product"] = json.loads(
        (ROOT / "results" / "figures" / "lambda_curve_dev.json").read_text())
    stats["dev_grid"] = {
        k: round(json.loads((RM / "runs/rerank" / f).read_text())["macro"]["ndcg@10"], 4)
        for k, f in [("t1pool_lam0.4_product", "mams_acsa_dev_lam0.4_product.json"),
                     ("t1pool_lam0.5_product", "mams_acsa_dev_lam0.5_product.json"),
                     ("t1pool_lam0.6_product", "mams_acsa_dev_lam0.6_product.json")]}
    stats["diagnostics"] = json.loads(
        (RM / "runs/diagnostics/secondary_metrics_test.json").read_text())
    op = json.loads((RM / "runs/opinion/mams_acsa_test_pairs.json").read_text())
    stats["opinion_test"] = {k: op[k] for k in ("micro", "macro_f1", "gold_pairs",
                                                "pred_pairs", "coverage", "per_label")}
    for key, rel in (("opinion_ft_test", "mams_acsa_test_pairs.json"),
                     ("opinion_ft_test_t095", "mams_acsa_test_pairs_t095.json"),
                     ("opinion_ft_dev", "mams_acsa_dev_pairs.json")):
        o = json.loads((RM / "runs_ft/opinion_ft" / rel).read_text())
        stats[key] = {k: o[k] for k in ("micro", "macro_f1", "gold_pairs", "pred_pairs",
                                        "coverage", "threshold") if k in o}
    stats["nli_ft_eval"] = json.loads((RM / "runs_ft/eval/nli_ft_eval.json").read_text())
    stats["lambda_curve_dev_bm25_ft_mean"] = stats["nli_ft_eval"]["bm25_pool"]["ft"]["dev_curves"]["minmax/mean"]
    stats["nli_ft_eval"]["bm25_pool"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "dev_curves"}
        for k, v in stats["nli_ft_eval"]["bm25_pool"].items()}
    stats["ft_pools_eval"] = json.loads((RM / "runs_ft/eval/ft_pools_eval.json").read_text())
    stats["nli_ft_training"] = json.loads((RM / "runs_ft/nli_v1/finetune_meta.json").read_text())
    stats["rr06ft_score_stats_dev"] = json.loads((RM / "runs_ft/b5_ft/score_stats_dev.json").read_text())

    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    lines = ["# Generated statistics (do not edit; rerun compute_stats.py)", ""]
    lines.append("## Macro metrics (test unless key says dev)")
    for k, v in stats["macro"].items():
        lines.append(f"- {k}: " + ", ".join(f"{m}={v.get(m)}" for m in METRICS if m in v))
    lines += ["", "## Seeds", json.dumps(stats["seeds"]), ""]
    for fam in ("family", "descriptive", "nli_ft", "nli_ft_descriptive"):
        lines.append(f"## Comparisons ({fam})")
        for c in stats["comparisons"][fam]:
            extra = f" p_holm={c['p_holm']:.4f}" if "p_holm" in c else ""
            lines.append(f"- {c['name']}: {c['a']} vs {c['b']}  diff={c['diff']} "
                         f"CI={c['ci']} p_perm={c['p_perm']:.4f}{extra} "
                         f"W/T/L={c['win_tie_loss']} n={c['needs']}")
        lines.append("")
    lines += ["## MDE", json.dumps(stats["mde"]), "", "## dev grid", json.dumps(stats["dev_grid"])]
    lines += ["", "## Fine-tuned NLI (D-027)",
              "opinion F1 test @0.5: " + json.dumps(stats["opinion_ft_test"]["micro"]),
              "opinion F1 test @0.95 (dev-chosen): " + json.dumps(stats["opinion_ft_test_t095"]["micro"]),
              "eval: " + json.dumps({k: v for k, v in stats["nli_ft_eval"].items()
                                     if k in ("bm25_pool", "hybrid_dev_lambda1", "diagnostics_test",
                                              "grid_stats_test", "nli_training_set")})]
    fp = stats["ft_pools_eval"]
    lines += ["", "## Stronger pools and transfer (D-030)",
              "dev choices: " + json.dumps({p: {k: {kk: vv for kk, vv in fp["pools"][p][k].items() if kk != "dev_curves"}
                                               for k in ("zs", "ft")} for p in fp["pools"]}),
              "diagnostics: " + json.dumps(fp["diagnostics_test"]),
              "T1 seeds: " + json.dumps(fp["t1_seeds"]),
              "ACOS: " + json.dumps(fp["acos"])]
    (OUT / "stats.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
