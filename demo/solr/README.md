# Apache Solr demo: opinion search vs keyword search

Indexes the MAMS dev and test sentences in Apache Solr and shows three ways to search
them side by side:

| Column | Solr request | What it does |
|---|---|---|
| Keyword AND | `defType=edismax&qf=text&mm=100%` | every query word must appear |
| BM25 | `defType=edismax&qf=text&q.op=OR` | standard ranked keyword search |
| BM25 + opinion re-rank | `… &rq={!rerank reRankQuery=$rqq reRankDocs=100 …}&rqq={!func}product(nli_food_positive,nli_service_negative)` | the top 100 are re-scored by the per-aspect opinion scores |

Each sentence is stored with 27 float fields such as `nli_food_positive`. They are the
cached NLI entailment probabilities from the paper
(`results/raw_metrics/runs/opinion/mams_acsa_{dev,test}_pairs_grid.json`), so the demo runs
no model. The query is turned into constraints by the project's parser
(`src/aspectir/benchmark/parser.py`). The re-rank blends the two scores as in the paper:
`(1−λ)·minmax(BM25) + λ·minmax(opinion)` over the top 100 (`reRankScale` and
`reRankMainScale` scale both to [0, 1]; the weight is `λ/(1−λ)`).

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

Then open http://127.0.0.1:8000. Stop the page with Ctrl+C and Solr with
`<SolrDir>\bin\solr.cmd stop -p 8983`.

The same steps by hand:

```bat
<SolrDir>\bin\solr.cmd start --user-managed -p 8983   :: standalone mode (Solr 10 defaults to SolrCloud)
<SolrDir>\bin\solr.cmd create -c reviews
python demo/solr/solr_demo.py setup        :: add the demo fields
python demo/solr/solr_demo.py index        :: 800 sentences (dev + test)
python demo/solr/solr_demo.py evaluate     :: choose λ on dev, run test once (~15 s)
python demo/solr/solr_demo.py serve        :: http://127.0.0.1:8000
```

`python demo/solr/solr_demo.py search "Great food but poor service."` prints the same
comparison in the terminal. Use `127.0.0.1`, not `localhost`: on Windows `localhost`
tries IPv6 first and costs about 2 s per request.

## Evaluation (Solr 10.1.0, MAMS test, 198 queries)

`evaluate` follows the paper's protocol: λ is chosen on dev from {0, 0.1, …, 1}, then test
is run once. Output: `results/raw_metrics/runs/solr/solr_eval_test.json`.

| Mode | nDCG@10 | Recall@100 |
|---|---|---|
| Keyword AND (`mm=100%`) | 0.000 (no result for any query) | 0.000 |
| BM25 (`q.op=OR`) | 0.141 | 0.548 |
| BM25 + opinion re-rank (`rq`) | **0.298** | 0.548 |

- Re-rank minus BM25: +0.156, 95% CI [0.103, 0.214] (paired bootstrap over 99 needs).
- λ chosen on dev = 1.0: dev nDCG@10 rises with the opinion weight, from 0.148 at λ = 0
  to 0.282 at λ = 1. At λ = 1 the top 100 from BM25 are ordered by the opinion score alone.
- Solr's native `rq` re-rank returns the same top 10 as the paper's fusion code
  (`reranking/combine.fuse`) on 198 of 198 test queries.
- Keyword AND finds nothing because every word of the query, including words such as
  "find", "reviews" or "opinions", must appear in one sentence.

Solr's BM25 (Lucene defaults, `text_en` analyzer) is not the paper's BM25 run
(`rank-bm25`, k1 = 1.5; 0.167), so these numbers are a separate, Solr-backed measurement.

## Known parser limitation (visible in the demo)

The parser binds each aspect to the nearest sentiment word by character distance. In
"delicious food but terrible service", "terrible" is closer to "food" than "delicious"
is, so the query is read as food negative, service positive. The page always shows the
parsed constraints, so a misparse is visible.
