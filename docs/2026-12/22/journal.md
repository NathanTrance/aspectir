# Journal — 2026-12-22

## Done
- **Imported the fine-tuning results from machine B** (D-027, D-028): code (`opinion/finetune*.py`, `reranking/finetune_b5.py`, `normalization` option in `fuse`/`rerank_stage`/`rerank` CLI, adapter/dtype options for `rerank-qwen`), tests, and run artifacts under `results/raw_metrics/runs_ft/`. The export archive itself held infrastructure details and pre-audit docs; neither was copied.
- **Re-verified on A** with `scripts/eval_nli_ft.py`: BM25-pool protocol fully dev-selected (0.414 vs 0.286 test), hybrid dev at λ = 1 (0.460 vs 0.266), diagnostics reproduce the archived BM25 values, training-set size matches the run.
- `paper/aspectir/scripts/compute_stats.py` and `signature_slices.py` cover the new runs; earlier values unchanged.

## Open
- Paper, report and both decks: add the fine-tuned scorer.
- ~~Solr demo: index the fine-tuned scores~~ done (D-029): test AND 0.000, BM25 0.141, original NLI 0.301, fine-tuned NLI 0.423.
