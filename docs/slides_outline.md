# Presentation outline (22 slides, ~25–30 min)

Map of `Progress_Report_AspectIR.pptx` (built by `scripts/build_slides.py`), updated for the
final presentation on 2026-12-23. Slides 1–5 are the intro, 18–19 the demo, 20–22 the outro (one
speaker). Paper table and section numbers below refer to the long paper (commit 8a19cd7).
Speaker notes, all in English, are in the deck itself.

| # | Slide | One message | Number to say | Source |
|---|---|---|---|---|
| 1 | Title | Opinion-constrained review retrieval | — | — |
| 2 | **The web is full of opinions, but search looks for topics** (new) | General topic: opinion search sits between information retrieval and opinion mining | — | paper §2 |
| 3 | **Keyword search finds the words, not the opinion** (new) | Real BM25 results for “Great food but poor service”: right words, wrong opinions | 1 of 10 right in BM25's top 10; 10 right answers exist | `demo/solr/` |
| 4 | Contents | Problem → benchmark, system, parser → results → limits → Solr demo → takeaways | — | — |
| 5 | The problem | Relevant only if **every** (aspect, polarity) constraint holds; five preregistered RQs | — | paper §1, §3 |
| 6 | Benchmark | Built deterministically from MAMS-ACSA gold labels; frozen before test | 99 test needs / 198 queries / 400 docs | paper Table 1 |
| 7 | System | Retrieve by topic (BM25 + dense, RRF top-100), rerank by opinion (NLI), fuse with λ | — | paper Fig. 2 |
| 8 | Key design fix | Bind the hypothesis to the aspect: “The food was bad.” | 0.993 → 0.006 | paper §4.2, D-012 |
| 9 | **Query parser** (new) | Rules, no model: aspect aliases, sentiment word lists, nearest word within 40 characters, fallback | 171/198 test queries exact; 42% on LLM paraphrases; gold constraints +0.044 | paper §4.2, §6.6 |
| 10 | Main result | NLI reranking carries the gain; generic 4B reranker hurts its own pool; fine-tuned NLI 0.462 (hybrid) and 0.495 (T1) | 0.167 → 0.310 (+86%) → 0.495 | paper Table 2 |
| 11 | **Fine-tuning the NLI reranker** (new) | Pairs from train gold labels (entail / contradict / never unlabelled aspects); only the NLI model changes | 99,260 pairs; T1 0.310 → 0.495 (+0.185 [0.139, 0.234]); hybrid 0.299 → 0.462; BM25 0.286 → 0.414; unseen +0.198 | paper §6.3, D-027, D-030 |
| 12 | **What fine-tuning changed** (new) | Finds far more opinions but asserts unmentioned aspects; fewer wrong-polarity results, more partial ones; fine-tuning the generic reranker fails | recall 22% → 85%; unmentioned aspects 16% → 98%; mismatch 0.149 → 0.086; Qwen3-Reranker LoRA 0.194 / 0.137 vs 0.214 (dev) | paper Table 3, D-028 |
| 13 | RQ2 (negative result) | Typed negatives lose to topical ones at matched budget | +0.081 [0.049, 0.113], 3 seeds; rest16 reversed, n.s. (p = 0.18) | paper Table 4 |
| 14 | What nDCG hides | Hybrid halves polarity sensitivity; the fine-tuned NLI raises it 12×; partial matches are what is left | paired-flip 0.056 / 0.028 / 0.206 / 0.667 | paper Table 5 |
| 15 | Transfer + parsing | Adapter transfers negatively; off-the-shelf reranker transfers well; fine-tuned one adds nothing outside MAMS; parser is the bottleneck | −0.061 on both ACOS sets; NLI on BM25 0.461 / 0.320 vs fine-tuned 0.409 / 0.319; 42% exact parse on paraphrases | paper Table 6, D-016, D-020 |
| 16 | Evaluation design | Sizes are normal (99 topics vs TREC ~50); topic overlap is the weakness | 78/99 shared signatures; −0.001 unseen vs +0.053 seen | paper §3, Table 7 |
| 17 | Honest limits | Zero-shot margins are signature-bound; the fine-tuned NLI holds on unseen needs; template defect, label noise | T2R − 4B −0.001 unseen; fine-tuned on T1 − 4B +0.196 unseen | paper Table 7, Table 11 |
| 18 | **Live demo guide** (new) | The four columns and the two queries to show | — | `demo/solr/` |
| 19 | **Apache Solr demo** (new) | Same pipeline inside Solr: BM25 + `rq={!rerank}` over stored NLI score fields; no model at query time | test AND 0.000 / BM25 0.141 / original 0.301 / fine-tuned 0.423; 198/198 same top 10 | `demo/solr/`, D-026, D-029 |
| 20 | Takeaways | Right signal > big model; topical > typed; train the checker, not the retriever | 0.495 vs 0.310 vs 0.269; checker +0.185 vs retriever +0.020 | paper §7 |
| 21 | What we did / next | Done incl. fine-tuned NLI, its ACOS test and the Solr demo; next: learned parser, absent-aspect training, multi-domain fine-tuning, qrel audit | — | STATUS.md |
| 22 | Thank you | — | — | — |

## Running the demo during the talk

```powershell
powershell -ExecutionPolicy Bypass -File demo\solr\start_demo.ps1 -SolrDir C:\path\to\solr-10.1.0
```

Open http://127.0.0.1:8000/?q=The%20waiter%20was%20rude. (BM25 4, original 7, fine-tuned 10
relevant in the top 10), then "bad service" (4, 9, 10) and "Great food but poor service."
(1, 6, 6; keyword AND finds nothing). The first start after this update re-indexes once (~10 s).
Avoid "delicious food but terrible service" (parser misreads it) and "The prices were too high."
(no aspect found), unless you want to show the parser's limits.

## Likely questions

| Question | Answer |
|---|---|
| Did you train the NLI model? Did you change the reranker? | Only the NLI model was fine-tuned; the fusion formula and parser are unchanged. Training pairs come from the training split's gold labels: each labelled opinion gives entailment pairs ("The food was good.") and contradiction pairs ("The food was bad.", "The food was okay."); aspects without a label are never used. 99,260 pairs, one epoch, held-out accuracy 0.936, no dev or test labels (slide 11). |
| How was the parser built? | Rules, no model (slide 9): lexicon aliases, three sentiment word lists, nearest sentiment word within 40 characters, a "both X and Y" rule, and a logged fallback to BM25 order when no aspect is found. |
| Isn't fine-tuning on the gold labels cheating? | Train split only; test sentences are different. But it is in-domain supervision: the model learns the same kind of labels that define relevance, so we report it as such. We tested transfer: on ACOS it is no better than the off-the-shelf NLI (0.409 vs 0.461 restaurants, 0.319 vs 0.320 laptops; neither difference significant), while both beat BM25 (0.175, 0.211). The gain also holds on the 21 needs never seen in dev. |
| Was the 0.495 or 0.462 configuration tuned on test? | No: normalization, aggregation and λ are the best of a full dev sweep on each pool (`scripts/eval_ft_pools.py`). The choice of pool is different: dev puts the hybrid slightly ahead (0.475 vs 0.470), so a single dev-selected system would be the hybrid at 0.462. T1 being better (0.495) is a test-set finding; the other two T1 seeds agree (0.494, 0.491). |
| Why does the fine-tuned model assert unmentioned aspects? | Training never showed it a sentence without the aspect (we refuse to treat a missing label as absence). As an extractor its precision stays at 0.20; for ranking it matters less. Teaching "absent" safely is a next step. |
| Isn't the test set small? | 99 topics is above TREC's typical 50; 400 docs is small but is MAMS's official split. The real issue is that 98/99 test signatures appear in training, and the slice on slide 17 measures it. |
| Relevance comes from labels, not humans? | Yes, a proxy, and MAMS has some reversed labels (e.g. "The staff were friendly, but the food just wasn't that great." is labelled staff −, food +). The human qrel audit (Cohen's κ) is the next step. |
| Does the template defect invalidate results? | No: all primary comparisons hold on the 171 clean queries (paper Table 11), and the fine-tuned gain is +0.178 there. |
| Why do typed negatives lose? | They collapse Recall@100 (0.51 vs frozen 0.64); a typed negative is often relevant to a neighbouring need. |
| Why not use a big reranker? | Qwen3-Reranker-4B scores 0.094 below its own hybrid pool; it scores topical relevance, not constraint satisfaction. Fine-tuning the 0.6B version made it worse still (dev). |
| How is this different from AND in Solr? | Solr's AND is on words (slide 19: it finds nothing for template queries). Our AND is on opinions about aspects, checked per constraint by the NLI model; in the demo it runs inside Solr as a re-rank query. |

**If asked “where is that number from”:** every number maps to a run file;
`paper/aspectir/generated/stats.md`, `results/raw_metrics/runs_ft/eval/nli_ft_eval.json`
and the paper's reproducibility appendix list the sources.
