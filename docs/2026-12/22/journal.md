# Journal — 2026-12-22

## Done
- **Imported the fine-tuning results from machine B** (D-027, D-028): code (`opinion/finetune*.py`, `reranking/finetune_b5.py`, `normalization` option in `fuse`/`rerank_stage`/`rerank` CLI, adapter/dtype options for `rerank-qwen`), tests, and run artifacts under `results/raw_metrics/runs_ft/`. The export archive itself held infrastructure details and pre-audit docs; neither was copied.
- **Re-verified on A** with `scripts/eval_nli_ft.py`: BM25-pool protocol fully dev-selected (0.414 vs 0.286 test), hybrid dev at λ = 1 (0.460 vs 0.266), diagnostics reproduce the archived BM25 values, training-set size matches the run.
- `paper/aspectir/scripts/compute_stats.py` and `signature_slices.py` cover the new runs; earlier values unchanged.

- **Paper and report** (`paper/aspectir/`, `docs/report.md`): new §6.3 and Table 3 (fine-tuned scorer, generic-reranker study), second Holm family, updated main/unseen/clean/significance tables, both figures; 17 pages, references resolved.
- **Decks.** `Progress_Report_AspectIR.pptx` (19 slides, final presentation): new slides on the query parser, fine-tuning the NLI reranker, what fine-tuning changed, and the Solr demo; results, limits, takeaways and next steps updated; title keeps the user's hyphen. `Progress_Update_5min.pptx` (short version): fine-tuned bar, Solr demo slide, done/next. Script and slide outline updated. PowerPoint could not render (out of memory), so the decks were checked by validator plus a font-metric fit check and a geometry check only.
- Found: some MAMS gold labels are reversed in the raw file (e.g. "The staff were friendly, but the food just wasn't that great." → staff −, food +); recorded as label noise, not a pipeline bug.
- Found: the fine-tuned scorer asserts some polarity for 98% of aspects without a gold label (zero-shot 16%), because training never shows an absent aspect.

## Open
- Visual check of both decks in PowerPoint (needs more free memory).
- Human qrel audit (kappa): the only planned number still missing.
- Push: GitHub login expired (`gh auth login -h github.com`).
- ~~Solr demo: index the fine-tuned scores~~ done (D-029): test AND 0.000, BM25 0.141, original NLI 0.301, fine-tuned NLI 0.423.

## Later the same day: remaining numbers (D-030)
- Pulled run files, ACOS grids and the diagnostics definition from the experiment working copy; recomputed everything with the new `scripts/eval_ft_pools.py`.
- New best 0.4955 (T1 retriever + fine-tuned NLI); full dev sweeps confirm both settings; paired flip reproduces; ACOS transfer measured for both scorers.
- Paper, `docs/report.md`, README, STATUS, both decks, script and outline updated.
