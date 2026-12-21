# STATUS

**Last updated:** 2026-12-14 (ACL report in paper/aspectir; audit corrections D-024; public repo NathanTrance/aspectir, D-025)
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
| **T2R** | **T1 retriever + NLI rerank (λ.4)** | **0.3102** |

## KEY FINDINGS (authoritative: paper/aspectir/main.pdf; corrections in D-024)

1. **NLI reranking carries the gains.** It improves all four pools (+0.047 to +0.120). T2R beats frozen 4B by +0.042 [0.004, 0.077] (Holm p = 0.033), but only on seen signatures (+0.053 seen vs −0.001 unseen).
2. **RQ2 is negative.** Typed negatives lose to topical ones: +0.081 [0.049, 0.113] over 3 seeds, holding at 4× budget and on 4B. On rest16 the sign flips but n.s. (p = 0.18). T2 collapses R@100 to 0.508.
3. **Paired flip.** Hybrid 0.028 < BM25 0.056; T2R reaches 0.206.
4. **Parser.** 42% exact on LLM paraphrases. It also silently misreads 27/198 test queries hit by the "praising" template defect; all primary results hold without them.
5. **Negative transfer.** The adapter loses −0.061 on both laptop and rest16. T1 vs frozen 0.6B is +0.020, n.s.

## Packaging handoff

- `paper/aspectir/` — ACL-format report (authoritative); `docs/report.md` mirrors it
- `docs/slides_outline.md` — map of the 15-slide deck (paper refs + likely questions)
- `Progress_Update_5min.pptx` — 6-slide, 5-minute update (`scripts/build_slides_short.py`)
- `demo/solr/` — Apache Solr demo + Solr-backed evaluation (D-026); start with `demo/solr/start_demo.ps1 -SolrDir <solr-10.1.0>`
- `results/figures/*.png` + `results/raw_metrics/**` (62 files: every metrics/curve/meta, no TREC dumps)
- `docs/review/qrel_audit_sheet.csv` — your 30-min human audit → `python scripts/audit_kappa.py`
- Zip: `WebMining-export-<date>.zip` (git tree + results/), GitHub-ready (`opencode.jsonc` & infra docs excluded; secret-scan clean)

## Blockers

None. All GPU queues COMPLETE (logs/p4_queue.log, logs/p5_r16.log on B).

T2R verified deterministically cross-machine (A recompute = B run = 0.333492).


None. All GPU queues COMPLETE (logs/p4_queue.log, logs/p5_r16.log on B).
