# aspectir — aspect–sentiment constrained review retrieval

Web Mining course project (master's). A query such as *"great food but poor
service"* should return review sentences that satisfy **every** aspect–polarity
constraint (food positive **and** service negative), not just sentences about
food and service.

- **Report:** `paper/aspectir/` (ACL format, `bash compile.sh`); 10 pages; `docs/report.md` is the longer technical version.
- **Slides:** `Progress_Report_AspectIR.pptx` (22-slide final presentation, `scripts/build_slides.py`) and
  `Progress_Update_5min.pptx` (short version, `scripts/build_slides_short.py`); outline and likely
  questions in `docs/slides_outline.md`.
- **Demo:** `demo/solr/` serves the pipeline from Apache Solr: keyword AND, BM25, and BM25
  re-ranked by the original and the fine-tuned NLI scores, side by side.

## Main results (MAMS-ACSA test, nDCG@10)

| System | nDCG@10 |
|---|---|
| BM25 | 0.167 |
| MiniLM dense | 0.212 |
| Qwen3-Embedding-0.6B (frozen) | 0.222 |
| BM25 + Qwen3 hybrid (RRF) | 0.252 |
| Qwen3-Embedding-4B (frozen) | 0.269 |
| Hybrid + constraint-level NLI rerank | 0.299 |
| Fine-tuned 0.6B (topical negatives) + NLI rerank | 0.310 |
| Hybrid + NLI rerank, NLI model fine-tuned on MAMS train labels | 0.462 |
| Fine-tuned 0.6B + the same fine-tuned NLI rerank | **0.495** |

- Scoring each constraint with a small NLI model (0.14B) is the component that
  carries the gain. Off the shelf, its margin over the frozen 4B retriever
  (+0.042, 95% CI [0.004, 0.077]) holds on constraint signatures seen during tuning.
- Fine-tuning that NLI model on the training split's labels adds +0.163
  [0.115, 0.214] on the hybrid pool and +0.185 [0.139, 0.234] on the fine-tuned
  retriever's pool, and also leads on unseen signatures. Dev does not separate the
  two pools (0.475 vs 0.470), so the 0.495 is a test-set finding.
- On two other corpora (ACOS), with nothing tuned there, the off-the-shelf NLI
  reranker still improves BM25 (0.175 to 0.461 and 0.211 to 0.320); the fine-tuned
  one is no better than it.
- Fine-tuning the generic Qwen3-Reranker instead makes it worse (dev).
- Hard negatives typed by the violated constraint train worse than topical
  negatives (0.157 vs 0.238 over three seeds).
- Full tables, statistics and limitations are in the report.

## Repository layout

| Path | Contents |
|---|---|
| `src/aspectir/` | benchmark builder, BM25/dense retrieval and RRF, NLI opinion scorer, reranking, negative mining, LoRA training, metrics |
| `configs/` | experiment configs |
| `scripts/` | data and model preparation, run launchers, slide builders |
| `results/raw_metrics/` | per-query run files behind every reported number |
| `paper/aspectir/` | report source, statistics and figure scripts |
| `docs/` | specification notes, decision log (`docs/decisions.md`), journals, data card |
| `tests/` | CPU-only unit tests |

## Quick start (CPU)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
python -m aspectir smoke --offline
```

GPU extras: `pip install -e ".[gpu]"`. The datasets (MAMS, ACOS) are not
included; `docs/data_card.md` lists their sources.
