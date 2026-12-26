# Apache Solr demo: opinion search vs keyword search

Indexes the MAMS dev and test sentences in Apache Solr and shows four ways to search
them side by side:

| Column | Solr request | What it does |
|---|---|---|
| Keyword AND | `defType=edismax&qf=text&mm=100%` | every query word must appear |
| BM25 | `defType=edismax&qf=text&q.op=OR` | standard ranked keyword search |
| BM25 + original NLI | `… &rq={!rerank reRankQuery=$rqq reRankDocs=100 …}&rqq={!func}div(sum(nli_food_positive,nli_service_negative),2)` | the top 100 are re-scored by the zero-shot NLI scores |
| BM25 + fine-tuned NLI | same, with the `nlift_*` fields | the top 100 are re-scored by the fine-tuned NLI scores (D-027) |

Each sentence is stored with 2 × 27 float fields such as `nli_food_positive` and
`nlift_food_positive`. They are cached NLI entailment probabilities: the zero-shot model
(`results/raw_metrics/runs/opinion/mams_acsa_{dev,test}_pairs_grid.json`) and the model
fine-tuned on MAMS train labels (`results/raw_metrics/runs_ft/opinion_ft/…`). The demo
runs no model. The query is turned into constraints by the project's parser
(`src/aspectir/benchmark/parser.py`). The re-rank blends the two scores as in the paper:
`(1−λ)·minmax(BM25) + λ·minmax(opinion)` over the top 100 (`reRankScale` and
`reRankMainScale` scale both to [0, 1]; the weight is `λ/(1−λ)`). The constraint scores
are combined with the aggregation chosen on dev (`product`, `mean` or `min`).

## Requirements

- Java 21 and Apache Solr 10.x (tested with 10.1.0; unzipped anywhere). Solr 9.x also works.
- The prepared benchmark in `data/prepared/mams_acsa/{dev,test}/` (git-ignored; build it
  with the project pipeline).
- Python with this repository's dependencies (`pip install -e .`).

## Run (Windows)

One command starts Solr, creates and fills the core on the first run, and serves the page:

```powershell
powershell -ExecutionPolicy Bypass -File demo\solr\start_demo.ps1 -SolrDir C:\path\to\solr-10.1.0
```

Then open the address it prints, normally http://127.0.0.1:8000 or another port if Windows has reserved 8000 (a query can be put in the link:
http://127.0.0.1:8000/?q=The%20waiter%20was%20rude.). Stop the page with Ctrl+C and Solr with
`<SolrDir>\bin\solr.cmd stop -p 8983` from cmd.exe or PowerShell. In a shell where Git's
`find` comes before Windows' `find` on the PATH, `solr.cmd stop` wrongly reports that no
Solr is running; end the `java` process listening on port 8983 instead. A core built before
the fine-tuned fields existed is upgraded (fields added, re-indexed) on the next start.

The same steps by hand:

```bat
<SolrDir>\bin\solr.cmd start --user-managed -p 8983   :: standalone mode (Solr 10 defaults to SolrCloud)
<SolrDir>\bin\solr.cmd create -c reviews
python demo/solr/solr_demo.py setup        :: add the demo fields
python demo/solr/solr_demo.py index        :: 800 sentences (dev + test)
python demo/solr/solr_demo.py evaluate     :: choose aggregation + λ on dev, run test once (~20 s)
python demo/solr/solr_demo.py serve        :: http://127.0.0.1:8000
```

`python demo/solr/solr_demo.py search "Great food but poor service."` prints the same
comparison in the terminal. Use `127.0.0.1`, not `localhost`: on Windows `localhost`
tries IPv6 first and costs about 2 s per request.

## Evaluation (Solr 10.1.0, MAMS test, 198 queries)

`evaluate` follows the paper's protocol: for each scorer, the aggregation and λ are chosen
on dev (aggregation in {product, mean, min}, λ in {0, 0.1, …, 1}), then test is run once.
Output: `results/raw_metrics/runs/solr/solr_eval_test_v2.json`.

| Mode | nDCG@10 | Recall@100 |
|---|---|---|
| Keyword AND (`mm=100%`) | 0.000 (no result for any query) | 0.000 |
| BM25 (`q.op=OR`) | 0.141 | 0.548 |
| BM25 + original NLI (`rq`) | 0.301 | 0.548 |
| BM25 + fine-tuned NLI (`rq`) | **0.423** | 0.548 |

- Fine-tuned minus original: +0.122, 95% CI [0.072, 0.174]; original minus BM25: +0.159
  [0.105, 0.219] (paired bootstrap over 99 needs).
- Dev chose mean aggregation and λ = 1 for both scorers: the top 100 from BM25 are
  ordered by the opinion score alone (dev nDCG@10 0.285 original, 0.441 fine-tuned).
- Solr's native `rq` re-rank returns the same top 10 as the paper's fusion code
  (`reranking/combine.fuse`) on 198 of 198 test queries, for both scorers.
- Keyword AND finds nothing because every word of the query, including words such as
  "find", "reviews" or "opinions", must appear in one sentence.
- The first evaluation (D-026, zero-shot scorer only, product aggregation) is kept in
  `solr_eval_test.json`: re-rank 0.298, +0.156 [0.103, 0.214] over BM25.

Good queries for showing the difference: "The waiter was rude." (top 10 relevant: BM25 4,
original 7, fine-tuned 10) and "bad service" (4, 9, 10).

Solr's BM25 (Lucene defaults, `text_en` analyzer) is not the paper's BM25 run
(`rank-bm25`, k1 = 1.5; 0.167), so these numbers are a separate, Solr-backed measurement.

## Known parser limitation (visible in the demo)

The parser binds each aspect to the nearest sentiment word by character distance. In
"delicious food but terrible service", "terrible" is closer to "food" than "delicious"
is, so the query is read as food negative, service positive. The page always shows the
parsed constraints, so a misparse is visible.
