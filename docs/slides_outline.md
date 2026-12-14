# Presentation outline (15 slides, ~20–25 min)

Map of `Progress_Report_AspectIR.pptx` (built by `scripts/build_slides.py`).
The paper in `paper/aspectir/` is authoritative: every number below matches it,
and the full speaker notes (Vietnamese) are in the deck itself.

| # | Slide | One message | Number to say | Source |
|---|---|---|---|---|
| 1 | Title | Opinion-constrained review retrieval | — | — |
| 2 | Contents | Problem → system → results → limits → next steps | — | — |
| 3 | The problem | Relevant only if **every** (aspect, polarity) constraint holds; five preregistered RQs | — | paper §1, §3 |
| 4 | Benchmark | Built deterministically from MAMS-ACSA gold labels; frozen before test | 99 test needs / 198 queries / 400 docs | paper Table 1 |
| 5 | System | Retrieve by topic (BM25 + dense, RRF top-100), rerank by opinion (NLI), fuse with λ | — | paper Fig. 2 |
| 6 | Key design fix | Bind the hypothesis to the aspect: “The food was bad.” | 0.993 → 0.006 | paper §4.2, D-012 |
| 7 | Main result | NLI reranking carries the gain; generic 4B reranker hurts its own pool | 0.167 → 0.310 (+86%); +0.042 vs frozen 4B, CI [0.004, 0.077], seen signatures only | paper Table 2 |
| 8 | RQ2 (negative result) | Typed negatives lose to topical ones at matched budget | +0.081 [0.049, 0.113], 3 seeds; rest16 reversed, n.s. (p = 0.18) | paper Table 3 |
| 9 | What nDCG hides | Hybrid halves polarity sensitivity; NLI reranking nearly quadruples it | paired-flip 0.056 / 0.028 / 0.206 | paper Table 4 |
| 10 | Transfer + parsing | Adapter transfers negatively; reranker needs no training; parser is the bottleneck | −0.061 on both ACOS sets; 42% exact parse on paraphrases | paper Table 5, D-016, D-020 |
| 11 | Evaluation design | Sizes are normal (99 topics vs TREC ~50); topic overlap is the weakness | 78/99 shared signatures; −0.001 unseen vs +0.053 seen | paper §3, Table 6 |
| 12 | Honest limits | The 4B margin holds only on seen signatures; template defect disclosed | 27/198 defective queries, results hold without them | paper Table 6, Table 10 |
| 13 | Takeaways | Right signal > big model; topical > typed; reranking robust, training brittle | 0.310 vs 0.269 | paper §7 |
| 14 | Progress | Core done; remaining: qrel audit, template fix, signature-disjoint CV | — | STATUS.md |
| 15 | Thank you | — | — | — |

## Likely questions

| Question | Answer |
|---|---|
| Isn't the test set small? | 99 topics is above TREC's typical 50; 400 docs is small but is MAMS's official split. The real issue is that 98/99 test signatures appear in training, and the slice on slide 12 measures it. |
| Relevance comes from labels, not humans? | Yes, a proxy; the human qrel audit (Cohen's κ) is the next step. |
| Does the template defect invalidate results? | No: all five primary comparisons hold on the 171 clean queries (paper Table 10). |
| Why do typed negatives lose? | They collapse Recall@100 (0.51 vs frozen 0.64); a typed negative is often relevant to a neighbouring need. |
| Why not use a big reranker? | Qwen3-Reranker-4B scores 0.094 below its own hybrid pool; it scores topical relevance, not constraint satisfaction. |

**If asked “where is that number from”:** every number maps to a run file;
`paper/aspectir/generated/stats.md` and Appendix F of the paper list the sources.
