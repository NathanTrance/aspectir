"""Apache Solr demo: keyword AND vs BM25 vs BM25 + constraint-level opinion re-ranking.

The opinion scores are cached NLI entailment grids: one probability per
(sentence, aspect, sentiment), stored in Solr as float fields. Two scorers are
indexed side by side:
  zs  the original, zero-shot NLI model   (fields nli_<aspect>_<sentiment>;
      results/raw_metrics/runs/opinion/mams_acsa_{split}_pairs_grid.json)
  ft  the NLI model fine-tuned on MAMS train labels, D-027 (fields nlift_...;
      results/raw_metrics/runs_ft/opinion_ft/mams_acsa_{split}_pairs_grid.json)
Re-ranking runs inside Solr with the rerank query parser (rq) and a function
query that combines the per-constraint fields (product, mean or min).

Subcommands (run from the repository root):
  setup     add the demo fields to the Solr core (idempotent)
  index     index MAMS dev + test sentences with gold labels and both NLI scorers
  search    run one query in all modes and print the top results
  evaluate  choose aggregation + lambda on dev per scorer, run test once,
            write results/raw_metrics/runs/solr/solr_eval_test_v2.json
  serve     local web page for live demos (http://127.0.0.1:8000)
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aspectir.benchmark.lexicon import AspectLexicon  # noqa: E402
from aspectir.benchmark.parser import parse_query  # noqa: E402
from aspectir.evaluation.metrics import ndcg_at_k, paired_bootstrap_needs, recall_at_k  # noqa: E402
from aspectir.reranking.combine import aggregate, fuse, rank  # noqa: E402

POLS = ("positive", "negative", "neutral")
SIGN = {"positive": "+", "negative": "−", "neutral": "~"}
POOL = 100
LAMBDA_GRID = [round(0.1 * i, 1) for i in range(11)]
AGGS = ("product", "mean", "min")
RM = ROOT / "results" / "raw_metrics"
SCORERS = {
    "zs": {"label": "original NLI", "prefix": "nli", "grid": RM / "runs" / "opinion"},
    "ft": {"label": "fine-tuned NLI", "prefix": "nlift", "grid": RM / "runs_ft" / "opinion_ft"},
}
EVAL_V2 = RM / "runs" / "solr" / "solr_eval_test_v2.json"


# ---------------------------------------------------------------- data
def data_dir(split: str) -> Path:
    return ROOT / "data" / "prepared" / "mams_acsa" / split


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_grid(split: str, scorer: str = "zs") -> dict[str, dict[str, float]]:
    path = SCORERS[scorer]["grid"] / f"mams_acsa_{split}_pairs_grid.json"
    return json.loads(path.read_text(encoding="utf-8"))["scores"]


def load_gold(split: str) -> dict[str, set[tuple[str, str]]]:
    gold: dict[str, set[tuple[str, str]]] = {}
    for rec in load_jsonl(data_dir(split) / "annotations.jsonl"):
        gold[rec["doc_id"]] = {(o["aspect"], o["sentiment"]) for o in rec["opinions"] if o["aspect"]}
    return gold


def load_qrels(split: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for line in (data_dir(split) / "qrels.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4:
            qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])
    return qrels


def satisfies(gold: set[tuple[str, str]], constraints: list[tuple[str, str | None]]) -> bool:
    """The benchmark's AND rule (benchmark/build.py: satisfies_all)."""
    for aspect, sentiment in constraints:
        pols = {s for a, s in gold if a == aspect}
        if sentiment is None:
            if not pols:
                return False
        elif sentiment not in pols:
            return False
    return True


# ---------------------------------------------------------------- solr http
class Solr:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def _open(self, req: urllib.request.Request) -> dict:
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"Solr HTTP {e.code}: {body[:500]}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"Cannot reach Solr at {self.base}: {e.reason}. Is it running?") from None

    def get(self, path: str, params: list[tuple[str, str]]) -> dict:
        url = f"{self.base}{path}?" + urllib.parse.urlencode(params + [("wt", "json")])
        return self._open(urllib.request.Request(url))

    def post(self, path: str, payload) -> dict:
        req = urllib.request.Request(f"{self.base}{path}", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        return self._open(req)

    def url(self, path: str, params: list[tuple[str, str]]) -> str:
        return f"{self.base}{path}?" + urllib.parse.urlencode(params)


def field_name(aspect: str, sentiment: str, scorer: str = "zs") -> str:
    return f"{SCORERS[scorer]['prefix']}_{aspect}_{sentiment}"


# ---------------------------------------------------------------- setup + index
def cmd_setup(solr: Solr, _args) -> None:
    have = {f["name"] for f in solr.get("/schema/fields", [])["fields"]}
    aspects = sorted({k.split("||")[0] for k in next(iter(load_grid("test").values()))})
    wanted = [
        {"name": "text", "type": "text_en", "stored": True, "indexed": True},
        {"name": "split", "type": "string", "stored": True, "indexed": True},
        {"name": "gold", "type": "string", "stored": True, "indexed": True, "multiValued": True},
    ] + [{"name": field_name(a, p, sc), "type": "pfloat", "stored": True, "indexed": True,
          "docValues": True} for sc in SCORERS for a in aspects for p in POLS]
    missing = [f for f in wanted if f["name"] not in have]
    if missing:
        solr.post("/schema", {"add-field": missing})
    print(f"schema ok: {len(wanted)} demo fields ({len(missing)} added)")


def cmd_index(solr: Solr, args) -> None:
    solr.post("/update?commit=true", {"delete": {"query": "*:*"}})
    total = 0
    for split in args.splits:
        grids = {sc: load_grid(split, sc) for sc in SCORERS}
        gold = load_gold(split)
        docs = []
        for rec in load_jsonl(data_dir(split) / "corpus.jsonl"):
            did = rec["doc_id"]
            doc = {"id": did, "text": rec["text"], "split": split,
                   "gold": sorted(f"{a}{SIGN[s]}" for a, s in gold.get(did, set()))}
            for sc, grid in grids.items():
                for key, val in grid[did].items():
                    a, p = key.split("||")
                    doc[field_name(a, p, sc)] = float(val)
            docs.append(doc)
        for i in range(0, len(docs), 500):
            solr.post("/update", docs[i:i + 500])
        total += len(docs)
        print(f"{split}: {len(docs)} sentences")
    solr.post("/update?commit=true", {"commit": {}})
    print(f"indexed {total} sentences")


# ---------------------------------------------------------------- search modes
_UNSAFE = re.compile(r"[^\w\s']", re.UNICODE)


def keyword_params(text: str, split: str, rows: int, op: str) -> list[tuple[str, str]]:
    clean = _UNSAFE.sub(" ", text)  # user text, not query syntax
    params = [("q", clean), ("defType", "edismax"), ("qf", "text"), ("fq", f"split:{split}"),
              ("fl", "id,text,gold,score"), ("rows", str(rows))]
    params.append(("mm", "100%") if op == "AND" else ("q.op", "OR"))
    return params


def opinion_function(constraints: list[tuple[str, str | None]], scorer: str = "zs",
                     agg: str = "product") -> str:
    parts = []
    for a, s in constraints:
        if s is None:  # aspect only: strongest polarity, as in reranking/stage.py
            parts.append(f"max(max({field_name(a, 'positive', scorer)},{field_name(a, 'negative', scorer)}),"
                         f"{field_name(a, 'neutral', scorer)})")
        else:
            parts.append(field_name(a, s, scorer))
    if len(parts) == 1:
        return parts[0]
    if agg == "mean":
        return f"div(sum({','.join(parts)}),{len(parts)})"
    if agg == "min":
        return "min(" + ",".join(parts) + ")"
    return "product(" + ",".join(parts) + ")"


def rerank_params(text: str, split: str, rows: int, constraints, lam: float,
                  scorer: str = "zs", agg: str = "product") -> list[tuple[str, str]]:
    """(1-λ)·minmax(BM25) + λ·minmax(C) inside Solr: both scaled to [0,1] over the
    top-100 pool, so weight λ/(1-λ) gives the same order."""
    weight = 1e6 if lam >= 1.0 else lam / (1.0 - lam)
    return keyword_params(text, split, rows, "OR") + [
        ("rq", f"{{!rerank reRankQuery=$rqq reRankDocs={POOL} reRankWeight={weight:g} "
               f"reRankScale=0-1 reRankMainScale=0-1}}"),
        ("rqq", "{!func}" + opinion_function(constraints, scorer, agg)),
    ]


def parse(text: str, lexicon: AspectLexicon):
    res = parse_query(text, lexicon)
    if not res.ok or not res.constraints:
        return None
    return [(c.aspect, c.sentiment) for c in res.constraints]


def client_rerank(ir: dict[str, float], constraints, lam: float,
                  grid: dict[str, dict[str, float]], agg: str = "product") -> list[str]:
    """The paper's fusion code (reranking/combine.fuse) over Solr's BM25 pool `ir`."""
    op = {}
    for did in ir:
        per = [max(grid[did][f"{a}||{p}"] for p in POLS) if s is None else grid[did][f"{a}||{s}"]
               for a, s in constraints]
        op[did] = aggregate(per, agg)  # type: ignore[arg-type]
    return [d for d, _ in rank(fuse(ir, op, lam=lam, agg=agg))]  # type: ignore[arg-type]


# ---------------------------------------------------------------- evaluate
def run_split(solr: Solr, split: str, lexicon: AspectLexicon,
              configs: list[tuple[str, str, float]]) -> dict:
    """BM25 pools are fetched once per query; each (scorer, agg, lambda) re-ranks them."""
    queries = load_jsonl(data_dir(split) / "queries.jsonl")
    grids = {sc: load_grid(split, sc) for sc in {c[0] for c in configs}}
    out: dict = {"and": {}, "or": {}}
    for cfg in configs:
        out[cfg] = {}
    failures = []
    for q in queries:
        qid, text = q["query_id"], q["text"]
        out["and"][qid] = [d["id"] for d in solr.get("/select", keyword_params(text, split, POOL, "AND"))["response"]["docs"]]
        pool = solr.get("/select", keyword_params(text, split, POOL, "OR"))["response"]["docs"]
        ir = {d["id"]: float(d["score"]) for d in pool}
        bm25 = [d["id"] for d in pool]
        out["or"][qid] = bm25
        cons = parse(text, lexicon)
        if cons is None:
            failures.append(qid)
        for sc, agg, lam in configs:
            out[(sc, agg, lam)][qid] = bm25 if cons is None else client_rerank(ir, cons, lam, grids[sc], agg)
    return {"runs": out, "parse_failures": failures, "queries": queries}


def score_runs(runs: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    return {qid: {"ndcg@10": ndcg_at_k(r, qrels.get(qid, {}), 10),
                  "recall@100": recall_at_k(r, qrels.get(qid, {}), 100)} for qid, r in runs.items()}


def macro(per_query: dict[str, dict[str, float]], metric: str) -> float:
    return round(sum(v[metric] for v in per_query.values()) / max(1, len(per_query)), 4)


def cmd_evaluate(solr: Solr, args) -> None:
    lexicon = AspectLexicon.load("restaurant")
    EVAL_V2.parent.mkdir(parents=True, exist_ok=True)
    version = Solr(solr.base.rsplit("/", 1)[0]).get("/admin/info/system", [])["lucene"]["solr-spec-version"]

    grid_cfgs = [(sc, agg, lam) for sc in SCORERS for agg in AGGS for lam in LAMBDA_GRID]
    dev = run_split(solr, "dev", lexicon, grid_cfgs)
    dev_qrels = load_qrels("dev")
    dev_ndcg = {c: macro(score_runs(dev["runs"][c], dev_qrels), "ndcg@10") for c in grid_cfgs}
    chosen = {}
    for sc in SCORERS:
        # dev-best; ties keep the first in AGGS order and the smaller lambda
        best = max((c for c in grid_cfgs if c[0] == sc), key=lambda c: dev_ndcg[c])
        chosen[sc] = best
        print(f"{sc}: dev-best agg={best[1]} lambda={best[2]} (dev nDCG@10 {dev_ndcg[best]})")

    test = run_split(solr, "test", lexicon, list(chosen.values()))
    qrels = load_qrels("test")
    q2n = {q["query_id"]: q["need_id"] for q in test["queries"]}
    per = {"and": score_runs(test["runs"]["and"], qrels), "or": score_runs(test["runs"]["or"], qrels)}
    for sc, cfg in chosen.items():
        per[f"opinion_{sc}"] = score_runs(test["runs"][cfg], qrels)
    summary = {m: {"ndcg@10": macro(per[m], "ndcg@10"), "recall@100": macro(per[m], "recall@100")} for m in per}
    summary["and"]["queries_with_no_result"] = sum(1 for r in test["runs"]["and"].values() if not r)
    boots = {f"opinion_{sc}_minus_bm25": paired_bootstrap_needs(per[f"opinion_{sc}"], per["or"], q2n, "ndcg@10")
             for sc in SCORERS}
    boots["opinion_ft_minus_opinion_zs"] = paired_bootstrap_needs(per["opinion_ft"], per["opinion_zs"], q2n, "ndcg@10")

    # agreement of the native Solr rerank (rq) with the paper's fusion code
    agree = {}
    for sc, (_, agg, lam) in chosen.items():
        same = 0
        for q in test["queries"]:
            cons = parse(q["text"], lexicon)
            if cons is None:
                same += 1
                continue
            native = [d["id"] for d in solr.get("/select", rerank_params(q["text"], "test", 10, cons, lam, sc, agg))
                      ["response"]["docs"]]
            same += native == test["runs"][chosen[sc]][q["query_id"]][:10]
        agree[sc] = f"{same}/{len(test['queries'])}"

    record = {"solr_version": version, "pool": POOL, "normalization": "minmax (reRankScale/reRankMainScale 0-1)",
              "scorers": {sc: {"label": SCORERS[sc]["label"], "aggregation": cfg[1], "lambda": cfg[2],
                               "dev_ndcg@10": dev_ndcg[cfg],
                               "dev_ndcg10_by_agg_lambda": {f"{agg}@{lam}": dev_ndcg[(sc, agg, lam)]
                                                            for agg in AGGS for lam in LAMBDA_GRID},
                               "native_rq_matches_fusion_top10": agree[sc]}
                          for sc, cfg in chosen.items()},
              "test": summary, "bootstrap": boots,
              "parse_failures_test": len(test["parse_failures"]),
              "per_query": per}
    EVAL_V2.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "per_query"}, indent=1))


# ---------------------------------------------------------------- search + serve
def search_all(solr: Solr, text: str, split: str, k: int, config: dict[str, tuple[str, float]],
               lexicon: AspectLexicon, gold: dict[str, set[tuple[str, str]]]) -> dict:
    """config: scorer -> (aggregation, lambda)."""
    cons = parse(text, lexicon)
    modes = {"and": keyword_params(text, split, k, "AND"), "or": keyword_params(text, split, k, "OR")}
    for sc, (agg, lam) in config.items():
        modes[f"opinion_{sc}"] = rerank_params(text, split, k, cons, lam, sc, agg) if cons else modes["or"]
    result = {"query": text, "constraints": [[a, s] for a, s in cons] if cons else None,
              "n_relevant": sum(satisfies(g, cons) for g in gold.values()) if cons else None,
              "config": {sc: {"aggregation": a, "lambda": l} for sc, (a, l) in config.items()},
              "modes": {}}
    for name, params in modes.items():
        data = solr.get("/select", params)
        docs = data["response"]["docs"]
        result["modes"][name] = {
            "num_found": data["response"]["numFound"],
            "request": solr.url("/select", params),
            "docs": [{"text": d["text"], "gold": d.get("gold", []), "score": round(float(d["score"]), 3),
                      "relevant": satisfies(gold.get(d["id"], set()), cons) if cons else None}
                     for d in docs],
        }
    return result


def cmd_search(solr: Solr, args) -> None:
    res = search_all(solr, args.query, args.split, args.k, args.config, AspectLexicon.load("restaurant"),
                     load_gold(args.split))
    print("constraints:", res["constraints"], "| relevant in collection:", res["n_relevant"])
    for name, m in res["modes"].items():
        print(f"\n== {name} (numFound={m['num_found']})")
        for i, d in enumerate(m["docs"], 1):
            mark = {True: "✓", False: "✗", None: " "}[d["relevant"]]
            print(f"{i:2d} {mark} {d['text'][:100]}  [{', '.join(d['gold'])}]")


PAGE = Path(__file__).with_name("index.html")


def cmd_serve(solr: Solr, args) -> None:
    lexicon = AspectLexicon.load("restaurant")
    gold = {s: load_gold(s) for s in ("dev", "test")}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            url = urllib.parse.urlparse(self.path)
            if url.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/search":
                qs = urllib.parse.parse_qs(url.query)
                text = qs.get("q", [""])[0].strip()
                split = qs.get("split", ["test"])[0]
                if not text or split not in gold:
                    return self._send(400, b'{"error":"missing q or bad split"}', "application/json")
                try:
                    res = search_all(solr, text, split, 10, args.config, lexicon, gold[split])
                    return self._send(200, json.dumps(res).encode("utf-8"), "application/json")
                except RuntimeError as e:
                    return self._send(502, json.dumps({"error": html.escape(str(e))}).encode("utf-8"),
                                      "application/json")
            return self._send(404, b"not found", "text/plain")

        def log_message(self, *a):  # quiet console
            pass

    # Windows reserves port ranges that change between restarts and can cover 8000
    # (WinError 10013), so try a few ports and let the system choose as a last resort.
    server = None
    for port in (args.port, 8080, 8888, 9000, 0):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError as e:
            print(f"port {port} is not available ({e.strerror}); trying another one")
    if server is None:
        raise SystemExit("no free port for the demo page")
    print(f"\n  Demo page: http://127.0.0.1:{server.server_address[1]}  (Ctrl+C to stop)\n"
          f"  Solr: {solr.base}, config={args.config}", flush=True)
    server.serve_forever()


def default_config(lam: float | None = None) -> dict[str, tuple[str, float]]:
    """Per scorer (aggregation, lambda) chosen on dev by `evaluate`; before any
    evaluation, the BM25-pool dev choices of scripts/eval_nli_ft.py (both lambda 1)."""
    cfg = {"zs": ("product", 1.0), "ft": ("mean", 1.0)}
    if EVAL_V2.exists():
        rec = json.loads(EVAL_V2.read_text(encoding="utf-8"))["scorers"]
        cfg = {sc: (v["aggregation"], float(v["lambda"])) for sc, v in rec.items()}
    if lam is not None:  # --lam overrides lambda for both scorers
        cfg = {sc: (agg, lam) for sc, (agg, _) in cfg.items()}
    return cfg


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ✓/✗ on Windows consoles
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first (~2 s per request)
    ap.add_argument("--solr", default="http://127.0.0.1:8983/solr/reviews")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    p = sub.add_parser("index"); p.add_argument("--splits", nargs="+", default=["dev", "test"])
    p = sub.add_parser("search"); p.add_argument("query"); p.add_argument("--split", default="test")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--lam", type=float, default=None, help="override the dev-chosen lambda")
    sub.add_parser("evaluate")
    p = sub.add_parser("serve"); p.add_argument("--port", type=int, default=8000)
    p.add_argument("--lam", type=float, default=None, help="override the dev-chosen lambda")
    args = ap.parse_args()
    if args.cmd in ("search", "serve"):
        args.config = default_config(args.lam)
    solr = Solr(args.solr)
    try:
        {"setup": cmd_setup, "index": cmd_index, "search": cmd_search,
         "evaluate": cmd_evaluate, "serve": cmd_serve}[args.cmd](solr, args)
    except RuntimeError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
