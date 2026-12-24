# STATUS

**Last updated:** 2026-12-24 (report shortened, D-031); 2026-12-22 (fine-tuned NLI scorer imported + re-verified, D-027; generic reranker fine-tuning, D-028; Solr demo with both scorers, D-029; T1 pool, paired flip and ACOS transfer, D-030)
**Milestone:** Core complete + robustness upgrades in. Ready for presentation.

## FINAL TEST LEADERBOARD (MAMS-ACSA; dev-frozen single passes)

| ID | Method | nDCG@10 |
|---|---|---|
| B1 | BM25 | 0.1670 |
| B2 | MiniLM dense | 0.2117 |
| B3 | Qwen3-Embedding-0.6B frozen | 0.2215 |
| T2 | typed negatives (matched, 3 seeds) | 0.1572 ± 0.0062 |
| T1 | topical negatives (matched, 3 seeds) | 0.2377 ± 0.0039 |
| B4 | BM25+Qwen3 hybrid | 0.2516 |
| B5-4B | Qwen3-Reranker-4B on B4 pool | **0.1580 — degrades its own pool at 4B too** |
| frozen 4B | Qwen3-Embedding-4B | 0.2685 |
| O3 | hybrid + NLI opinion rerank (λ.5) | 0.2986 |
| T2R | T1 retriever + NLI rerank (λ.4) | 0.3102 |
| O3-FT (BM25) | BM25 + fine-tuned NLI (all choices on dev) | 0.4144 |
| O3-FT | hybrid + fine-tuned NLI (raw fusion, mean, λ.5) | 0.4615 |
| **T2R-FT** | **T1 retriever + fine-tuned NLI (raw fusion, mean, λ.8)** | **0.4955** |

## KEY FINDINGS (details: docs/report.md; short report: paper/aspectir/main.pdf; corrections in D-024)

1. **NLI reranking carries the gains.** It improves all four pools (+0.047 to +0.120). T2R beats frozen 4B by +0.042 [0.004, 0.077] (Holm p = 0.033), but only on seen signatures (+0.053 seen vs −0.001 unseen).
2. **RQ2 is negative.** Typed negatives lose to topical ones: +0.081 [0.049, 0.113] over 3 seeds, holding at 4× budget and on 4B. On rest16 the sign flips but n.s. (p = 0.18). T2 collapses R@100 to 0.508.
3. **Paired flip.** Hybrid 0.028 < BM25 0.056; T2R reaches 0.206, T2R-FT 0.667.
4. **Parser.** 42% exact on LLM paraphrases. It also silently misreads 27/198 test queries hit by the "praising" template defect; all primary results hold without them.
5. **Negative transfer.** The adapter loses −0.061 on both laptop and rest16. T1 vs frozen 0.6B is +0.020, n.s.
6. **Fine-tuned NLI scorer (D-027).** +0.163 [0.115, 0.214] over the zero-shot scorer on the hybrid pool; BM25 pool fully dev-selected 0.414 vs 0.286; holds on unseen signatures (+0.146 [0.031, 0.274]). Caveats: in-domain labels, asserts a polarity for 98% of unlabelled aspects, one run.
7. **Generic reranker fine-tuning (D-028, dev only).** Qwen3-Reranker-0.6B LoRA: pointwise 0.194, pairwise 0.137 < untrained 0.214 < pool 0.227.
8. **Stronger pools and transfer (D-030).** T2R-FT 0.495: +0.034 [0.012, 0.058] over the hybrid pool, but dev prefers the hybrid (0.475 vs 0.470). On ACOS the zero-shot NLI beats BM25 (0.461 vs 0.175; 0.320 vs 0.211); the fine-tuned one adds nothing (0.409; 0.319).

## Packaging handoff

- `paper/aspectir/` — ACL-format report, 11 pages, plain system names (D-031); `docs/report.md` is the longer technical version; the 19-page paper is at commit 8a19cd7
- `docs/slides_outline.md` — map of the 22-slide deck (paper refs + likely questions)
- `Progress_Update_5min.pptx` — 5-minute update (`scripts/build_slides_short.py`)
- `demo/solr/` — Apache Solr demo + Solr-backed evaluation (D-026, D-029: both NLI scorers; test AND 0.000, BM25 0.141, original 0.301, fine-tuned 0.423); start with `demo/solr/start_demo.ps1 -SolrDir <solr-10.1.0>`
- `scripts/eval_nli_ft.py` — re-verifies the fine-tuned scorer from its cached grids (`results/raw_metrics/runs_ft/`); `scripts/eval_ft_pools.py` does the same for the hybrid and T1 pools, paired flip and ACOS
- `results/figures/*.png` + `results/raw_metrics/**` (62 files: every metrics/curve/meta, no TREC dumps)
- `docs/review/qrel_audit_sheet.csv` — your 30-min human audit → `python scripts/audit_kappa.py`
- Zip: `WebMining-export-<date>.zip` (git tree + results/), GitHub-ready (`opencode.jsonc` & infra docs excluded; secret-scan clean)

## Blockers

None. All GPU queues COMPLETE (logs/p4_queue.log, logs/p5_r16.log on B).

T2R verified deterministically cross-machine (A recompute = B run = 0.333492).


None. All GPU queues COMPLETE (logs/p4_queue.log, logs/p5_r16.log on B).
