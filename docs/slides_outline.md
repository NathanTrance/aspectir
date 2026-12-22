# Presentation outline (19 slides, ~25–30 min)

Map of `Progress_Report_AspectIR.pptx` (built by `scripts/build_slides.py`), updated for the
final presentation on 2026-12-22 (fine-tuned NLI reranker, query parser, Solr demo).
The paper in `paper/aspectir/` is authoritative: every number below matches it. Speaker
notes are in the deck itself: English on the new and changed slides (1, 2, 7–10, 15–18),
Vietnamese on the unchanged ones.

| # | Slide | One message | Number to say | Source |
|---|---|---|---|---|
| 1 | Title | Opinion-constrained review retrieval | — | — |
| 2 | Contents | Problem → system and parser → results → fine-tuning → Solr demo → limits | — | — |
| 3 | The problem | Relevant only if **every** (aspect, polarity) constraint holds; five preregistered RQs | — | paper §1, §3 |
| 4 | Benchmark | Built deterministically from MAMS-ACSA gold labels; frozen before test | 99 test needs / 198 queries / 400 docs | paper Table 1 |
| 5 | System | Retrieve by topic (BM25 + dense, RRF top-100), rerank by opinion (NLI), fuse with λ | — | paper Fig. 2 |
| 6 | Key design fix | Bind the hypothesis to the aspect: “The food was bad.” | 0.993 → 0.006 | paper §4.2, D-012 |
| 7 | **Query parser** (new) | Rules, no model: aspect aliases, sentiment word lists, nearest word within 40 characters, fallback | 171/198 test queries exact; 42% on LLM paraphrases; gold constraints +0.044 | paper §4.2, §6.6 |
| 8 | Main result | NLI reranking carries the gain; generic 4B reranker hurts its own pool; fine-tuned NLI 0.462 | 0.167 → 0.310 (+86%) → 0.462 | paper Table 2 |
| 9 | **Fine-tuning the NLI reranker** (new) | Pairs from train gold labels (entail / contradict / never unlabelled aspects); only the NLI model changes | 99,260 pairs; 0.299 → 0.462 (+0.163 [0.115, 0.214]); BM25 pool, all on dev, 0.286 → 0.414; unseen +0.146 | paper §6.3, D-027 |
| 10 | **What fine-tuning changed** (new) | Finds far more opinions but asserts unmentioned aspects; fewer wrong-polarity results, more partial ones; fine-tuning the generic reranker fails | recall 22% → 85%; unmentioned aspects 16% → 98%; mismatch 0.149 → 0.086; Qwen3-Reranker LoRA 0.194 / 0.137 vs 0.214 (dev) | paper Table 3, D-028 |
| 11 | RQ2 (negative result) | Typed negatives lose to topical ones at matched budget | +0.081 [0.049, 0.113], 3 seeds; rest16 reversed, n.s. (p = 0.18) | paper Table 4 |
| 12 | What nDCG hides | Hybrid halves polarity sensitivity; NLI reranking nearly quadruples it | paired-flip 0.056 / 0.028 / 0.206 | paper Table 5 |
| 13 | Transfer + parsing | Adapter transfers negatively; off-the-shelf reranker needs no training; parser is the bottleneck | −0.061 on both ACOS sets; 42% exact parse on paraphrases | paper Table 6, D-016, D-020 |
| 14 | Evaluation design | Sizes are normal (99 topics vs TREC ~50); topic overlap is the weakness | 78/99 shared signatures; −0.001 unseen vs +0.053 seen | paper §3, Table 7 |
| 15 | Honest limits | Zero-shot margins are signature-bound; the fine-tuned NLI holds on unseen needs; template defect, label noise | T2R − 4B −0.001 unseen; fine-tuned − 4B +0.179 unseen | paper Table 7, Table 11 |
| 16 | **Apache Solr demo** (new) | Same pipeline inside Solr: BM25 + `rq={!rerank}` over stored NLI score fields; no model at query time | test AND 0.000 / BM25 0.141 / original 0.301 / fine-tuned 0.423; 198/198 same top 10 | `demo/solr/`, D-026, D-029 |
| 17 | Takeaways | Right signal > big model; topical > typed; train the checker, not the retriever | 0.310 vs 0.269; +0.163 vs +0.020 | paper §7 |
| 18 | What we did / next | Done incl. fine-tuned NLI and Solr demo; next: learned parser, absent-aspect training, transfer test, qrel audit | — | STATUS.md |
| 19 | Thank you | — | — | — |

## Running the demo during the talk

```powershell
powershell -ExecutionPolicy Bypass -File demo\solr\start_demo.ps1 -SolrDir C:\path\to\solr-10.1.0
```

Open http://127.0.0.1:8000/?q=The%20waiter%20was%20rude. (BM25 4, original 7, fine-tuned 10
relevant in the top 10), then "bad service" (4, 9, 10) and "Great food but poor service."
(keyword AND finds nothing). The first start after this update re-indexes once (~10 s).
Avoid "delicious food but terrible service" (parser misreads it) and "The prices were too high."
(no aspect found), unless you want to show the parser's limits.

## Likely questions

| Question | Answer |
|---|---|
| Did you train the NLI model? Did you change the reranker? | Only the NLI model was fine-tuned; the fusion formula and parser are unchanged. Training pairs come from the training split's gold labels: each labelled opinion gives entailment pairs ("The food was good.") and contradiction pairs ("The food was bad.", "The food was okay."); aspects without a label are never used. 99,260 pairs, one epoch, held-out accuracy 0.936, no dev or test labels (slide 9). |
| How was the parser built? | Rules, no model (slide 7): lexicon aliases, three sentiment word lists, nearest sentiment word within 40 characters, a "both X and Y" rule, and a logged fallback to BM25 order when no aspect is found. |
| Isn't fine-tuning on the gold labels cheating? | Train split only; test sentences are different. But it is in-domain supervision: the model learns the same kind of labels that define relevance, so we report it as such and claim no transfer. The gain also holds on the 21 needs never seen in dev. |
| Was the 0.462 configuration tuned on test? | Its hybrid configuration was fixed without an archived dev sweep. On the BM25 pool we re-ran the full protocol with every choice on dev: 0.414 vs 0.286. On the hybrid dev pool, ranking by the fine-tuned score alone gives 0.460 vs 0.266. |
| Why does the fine-tuned model assert unmentioned aspects? | Training never showed it a sentence without the aspect (we refuse to treat a missing label as absence). As an extractor its precision stays at 0.20; for ranking it matters less. Teaching "absent" safely is a next step. |
| Isn't the test set small? | 99 topics is above TREC's typical 50; 400 docs is small but is MAMS's official split. The real issue is that 98/99 test signatures appear in training, and the slice on slide 15 measures it. |
| Relevance comes from labels, not humans? | Yes, a proxy, and MAMS has some reversed labels (e.g. "The staff were friendly, but the food just wasn't that great." is labelled staff −, food +). The human qrel audit (Cohen's κ) is the next step. |
| Does the template defect invalidate results? | No: all primary comparisons hold on the 171 clean queries (paper Table 11), and the fine-tuned gain is +0.178 there. |
| Why do typed negatives lose? | They collapse Recall@100 (0.51 vs frozen 0.64); a typed negative is often relevant to a neighbouring need. |
| Why not use a big reranker? | Qwen3-Reranker-4B scores 0.094 below its own hybrid pool; it scores topical relevance, not constraint satisfaction. Fine-tuning the 0.6B version made it worse still (dev). |
| How is this different from AND in Solr? | Solr's AND is on words (slide 16: it finds nothing for template queries). Our AND is on opinions about aspects, checked per constraint by the NLI model; in the demo it runs inside Solr as a re-rank query. |

**If asked “where is that number from”:** every number maps to a run file;
`paper/aspectir/generated/stats.md`, `results/raw_metrics/runs_ft/eval/nli_ft_eval.json`
and the paper's reproducibility appendix list the sources.
