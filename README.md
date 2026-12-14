# aspectir — aspect–sentiment constrained review retrieval

Web Mining course project (master's). A query such as *"great food but poor
service"* should return review sentences that satisfy **every** aspect–polarity
constraint (food positive **and** service negative), not just sentences about
food and service.

- **Report:** `paper/aspectir/` (ACL format, `bash compile.sh`); markdown mirror in `docs/report.md`.
- **Slides:** `Progress_Report_AspectIR.pptx` (full progress report, `scripts/build_slides.py`) and
  `Progress_Update_5min.pptx` (5-minute update, `scripts/build_slides_short.py`).

## Main results (MAMS-ACSA test, nDCG@10)

| System | nDCG@10 |
|---|---|
| BM25 | 0.167 |
| MiniLM dense | 0.212 |
| Qwen3-Embedding-0.6B (frozen) | 0.222 |
| BM25 + Qwen3 hybrid (RRF) | 0.252 |
| Qwen3-Embedding-4B (frozen) | 0.269 |
| Hybrid + constraint-level NLI rerank | 0.299 |
| Fine-tuned 0.6B (topical negatives) + NLI rerank | **0.310** |

- Scoring each constraint with a small NLI model (0.14B) is the component that
  carries the gain. Its margin over the frozen 4B retriever (+0.042, 95% CI
  [0.004, 0.077]) holds on constraint signatures seen during tuning.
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
