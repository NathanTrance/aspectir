# Score the Constraint, Not the Topic: Aspect-Bound NLI Reranking for Opinion-Constrained Review Retrieval

*Nhat Hong Tran*

> This markdown report mirrors the ACL-format paper in `paper/aspectir/` (`main.pdf`), which is authoritative.
> `paper/aspectir/scripts/` recomputes every number from the per-query run files in `results/raw_metrics/`. The exceptions are a few values from runs whose per-query files were not exported; they are taken from `docs/decisions.md` (see §9).
> Implementation, experiment orchestration and drafting were assisted by an AI coding agent.

---

## Abstract

A user who searches reviews for "great food but poor service" wants sentences that praise the food *and* criticise the service, not just sentences about food and service. We study this task, opinion-constrained review retrieval, and make three contributions.

1. We build a benchmark from the gold aspect–sentiment labels of MAMS, in which a sentence is relevant only if it satisfies every constraint in the query.
2. We show that what matters is checking each constraint separately. A small off-the-shelf NLI model asks whether a statement such as "The service was bad." follows from the review. This reranker improves every retriever we test, and on top of a small fine-tuned retriever it beats a frozen embedding model with more than five times as many parameters, while a generic reranker of that size makes the ranking worse.
3. We report two negative results. Training with hard negatives chosen by the constraint they violate works worse than training with sentences that mention none of the requested aspects, and fine-tuned retrievers become worse than their untrained versions on other review collections.

The advantage over the larger model comes from constraint combinations already seen during tuning, so unseen combinations remain the main open problem.

---

## 1. Introduction

Opinion retrieval has a long history (TREC Blog track; Eguchi & Lavrenko 2006; Zhang et al. 2007; Ganesan & Zhai 2012), but it mostly treats opinion as one document-level property layered on topical relevance. ABSA labels (Hu & Liu 2004; SemEval-2014; MAMS) make aspect-level relevance definable. We use them to build a retrieval task in which relevance means that **every** constraint holds.

Standard rankers are not built for this. BM25 matches words, dense bi-encoders are trained for topical relevance, and cross-encoder rerankers learn a single notion of "relevant". Benchmarks for negation, instructions and set operations show that such models ignore explicit conditions (NevIR, FollowIR, InstructIR, QUEST).

We ask two questions:
1. What should a reranker compute for a query made of aspect–polarity constraints?
2. Can a retriever learn the constraints if its hard negatives are chosen by the constraint they violate?

**Contributions**
- A deterministic, audited benchmark for multi-constraint aspect–sentiment retrieval. Its diagnostics separate polarity sensitivity from topical relevance: polarity mismatch, partial-constraint rate and paired-flip accuracy.
- Constraint-level NLI reranking with declarative, aspect-bound hypotheses. It needs no training, documents a hypothesis-binding confound, and improves all four candidate pools.
- A matched-budget study of negative composition for contrastive retriever training: three seeds, quota ablations, a 4× budget, a 4B backbone and a second corpus. It reports a negative result and its scope.
- An evaluation that states its own limits. It uses need-level paired bootstrap and randomization tests with Holm correction, minimum detectable effects, a held-out-signature analysis, and an artifact behind every number.

## 2. Related work

- **Opinion retrieval and ABSA.** Blog-track opinion retrieval combines topical ranking with an opinion score. ABSA benchmarks (SemEval-2014/2016, MAMS, ACOS) supply aspect-level polarities, which we use as a source of relevance judgments.
- **Constraint-following retrieval.** NevIR, FollowIR, InstructIR and QUEST show that retrievers ignore negation, instructions and set operations. Our generic-reranker result agrees.
- **Hard negatives.** Score-based mining (ANCE, Zhan et al. 2021) and denoising of false negatives (RocketQA) dominate. We test label-typed negatives at a matched budget.
- **Entailment as a scorer.** Zero-shot classification via NLI (Yin et al. 2019) with a DeBERTa-v3 cross-encoder. We show that the hypothesis wording decides whether the score is bound to the aspect.

## 3. Task and benchmark

**Constraint signatures and AND relevance.** Every sentence *d* has a gold set G(d) of (aspect, polarity) pairs. A constraint is (a, p), or an aspect-only (a, \*). A need is a conjunction of one or two constraints. rel(d, C) = 1 iff every constraint is satisfied, so partial matches are non-relevant.

There are four signature kinds:
- aspect-only;
- single aspect–polarity;
- two aspects with the same polarity;
- two aspects with opposite polarities ("great X but poor Y").

We exclude two polarities on the same aspect, and two-aspect signatures that pair neutral with a positive or negative polarity.

**Queries and collections.** Each signature has two deterministic templates. Every signature with at least one relevant sentence in a split becomes a need, and systems rank the whole split collection.

| Corpus | Split | Sentences | Needs | Queries | Qrels |
|---|---|---|---|---|---|
| MAMS-ACSA | train | 3,149 | 160 | 320 | 31,220 |
| | dev | 400 | 99 | 198 | 3,884 |
| | test | 400 | 99 | 198 | 3,958 |
| Restaurant-ACOS | train / test | 1,512 / 580 | 53 / 45 | 106 / 90 | 8,192 / 3,004 |
| Laptop-ACOS | train / test | 2,894 / 814 | 149 / 93 | 298 / 186 | 13,662 / 3,794 |

**Audits.**
- Ids are derived from hashed text.
- Exact duplicates across splits are removed from the train side; near duplicates (Jaccard ≥ 0.90) are flagged.
- Dev and test share no sentence.
- The benchmark is frozen with a manifest and SHA-256 checksums before any test run.

**Properties worth knowing.**
- Relevance is dense: a test query has 20 relevant sentences on average and up to 291.
- Dev and test share **78 of 99 needs**, and 151 of 182 distinct test query strings occur verbatim in dev. The 21 unseen needs form a held-out slice (§6.6).
- Relevance derived from labels is a proxy judgment.

**Template defect.** The second template of the two-aspect same-polarity kind always reads "Reviews praising both a₁ and a₂", also for negative and neutral needs. So **27 of the 198 test queries** (11 negative and 16 neutral needs) contradict their own labels; 53 train and 24 dev queries share the defect. It was found during the audit for this report, after all runs were complete. The archived runs are unchanged, and every primary result holds without these queries (§6.1).

## 4. Method

**First stage.**
- B1: BM25 (k1 = 1.5, b = 0.75).
- B2: MiniLM-L6-v2.
- B3: Qwen3-Embedding 0.6B and 4B (last-token pooling, model-card query instruction).
- B4: BM25 + Qwen3-0.6B fused by RRF (k = 60).

All rankings break ties by document id.

**Constraint-level NLI reranking.**
- *Hypothesis bank.* For a constraint (a, p), the bank holds "The *a* was *w*." for each polarity word: 5 positive (good, great, excellent, delicious, friendly), 6 negative (bad, terrible, poor, awful, disappointing, rude) and 3 neutral (okay, average, so-so).
- *Constraint score.* s(d, c) = max over the bank of P(entail); an aspect-only constraint takes the max over polarities.
- *Scorer.* `cross-encoder/nli-deberta-v3-small` (~0.14B parameters). Scores are cached per sentence.
- *Aggregation.* Product, the dev choice: C(d, q) = ∏ s(d, c).
- *Fusion.* Within the top-100 pool, S = (1 − λ)·mm(IR) + λ·mm(C).
- *Naming.* **O3** is the reranker applied to an untrained pool; **T2R** is the reranker applied to the fine-tuned T1 retriever.

**Binding the hypothesis to the aspect.** On "The food was delicious but the service was terrible":
- "The reviewer expresses a negative opinion about food." is entailed with probability **0.993**;
- "The food was bad." is entailed with probability **0.006**.

The declarative bank decl-v2 was chosen on 120 dev sentences, where it raised pair micro-F1 from 0.204 to 0.248, and was then frozen.

**Constraints at inference.** A deterministic parser matches lexicon aliases and binds each sentiment word to the nearest aspect. On parse failure it falls back to the first stage and records the failure. Gold constraints are used only in a labeled analysis track.

On test the parser recovers the gold constraints for 171 of the 198 queries. It reads the 27 defective template queries as positive and does not report a failure.

**Contrastive fine-tuning.**
- *Objective.* Grouped InfoNCE with one positive and K = 4 explicit negatives, τ = 0.05, no in-batch negatives.
- *Adapter.* LoRA r32/α64/dropout 0.05 on attention and MLP projections, learning rate 2e-5. At 0.6B that is 20.2M trainable parameters (3.3%).
- *Candidates.* BM25 top-100 over train, after removing every sentence relevant to any variant of the same need (2,235 exclusions).
- *Taxonomy.* Candidates are classified in precedence order: polarity reversal > partial satisfaction > aspect substitution > annotation missing > topical (no requested aspect annotated).

The training arms:
- **T1 (topical).** The four highest-scored candidates of the topical class. The preregistered protocol said "top-scored, no quota"; the implementation restricts the quota to the topical class, and that is what the numbers measure.
- **T2 (typed).** One candidate per class in score order, keeping the first K = 4.
- **Fallback.** Both arms add up to two of the highest-scored remaining candidates when a quota cannot be filled.
- **A1–A3.** Each drops one typed quota (reversal, partial, substitution) and gives the slot to the topical class.

**Matched design.** The 1,000 group positions that admit four negatives in every arm give identical queries, positives, budgets (64 steps of 32 groups) and K. Central runs use seeds 42, 123 and 456. The comparison is repeated at 4× budget, on 4B, and on rest16 (500 groups, seed 42).

## 5. Experimental setup

**Metrics.**
- Primary: nDCG@10 (binary).
- Secondary: MRR@10, P@10, Recall@100 and MAP@100.
- Diagnostics: polarity mismatch@10, partial-constraint rate@10, and paired-flip accuracy (180 sentence–pair items).

**Selection protocol.** Everything is chosen on dev, and each frozen configuration gets one test pass. That yields one NLI configuration per pool, all with the product aggregator, and all four are reported:

| Pool | λ |
|---|---|
| BM25 | 0.8 |
| Qwen3-0.6B | 0.4 |
| Hybrid | 0.5 |
| T1 | 0.4 |

**Statistics.**
- The need is the unit; its two queries are averaged.
- Each comparison gets a paired bootstrap (2,000 resamples), a sign-flip randomization test (10,000 permutations) and win/tie/loss counts.
- Holm correction covers the five primary comparisons: NLI on hybrid vs hybrid, T2R vs T1, T2R vs frozen 4B, T1 vs T2, and generic 4B reranker vs hybrid.
- With 99 needs the minimum detectable effect is ≈ 0.05 nDCG@10.

**Paraphrase track.**
- DeepSeek-V4.1-Flash wrote two paraphrases per dev need. It saw constraints and aliases only, never review text or relevance labels.
- 99 requests at concurrency 1.
- 150 paraphrases accepted and 48 rejected.

**Implementation.**
- A CPU machine with network access prepares data and calls the teacher.
- An offline A100-40GB machine trains and evaluates.
- A checksummed bundle is the only bridge between them.
- Metrics recomputed on both machines are identical.

## 6. Results

### 6.1 Main results (MAMS-ACSA test)

| ID | System | nDCG@10 | MRR@10 | P@10 | R@100 | MAP@100 |
|---|---|---|---|---|---|---|
| B1 | BM25 | .167 | .211 | .125 | .576 | .111 |
| B2 | MiniLM-L6-v2 | .212 | .290 | .141 | .612 | .144 |
| B3 | Qwen3-Emb-0.6B frozen | .222 | .280 | .152 | .638 | .159 |
| B3 | Qwen3-Emb-4B frozen | .269 | .325 | .175 | .673 | .185 |
| B4 | Hybrid BM25 + Qwen3-0.6B (RRF) | .252 | .316 | .165 | .668 | .175 |
| B5 | Qwen3-Reranker-4B on B4 | .158 | .203 | .122 | .668 | .108 |
| T1 | Topical negatives (3 seeds) | .238 | .293 | .175 | .716 | .172 |
| T2 | Typed negatives (3 seeds) | .157 | .241 | .123 | .508 | .093 |
| O3 | NLI on B1 (λ = 0.8) | .287 | .372 | .176 | .576 | .198 |
| O3 | NLI on B3-0.6B (λ = 0.4) | .272 | .351 | .159 | .638 | .205 |
| O3 | NLI on B4 (λ = 0.5) | .299 | .373 | .179 | .668 | .221 |
| **T2R** | **NLI on T1, seed 42 (λ = 0.4)** | **.310** | **.390** | **.197** | **.718** | **.231** |

- On nDCG@10, every run with the NLI reranker is above every run without it. NLI on the 0.6B dense pool clears the frozen 4B retriever by only 0.004.
- T2R is best on nDCG@10, MRR@10, P@10 and MAP@100; its Recall@100 is its pool's. It is **+86%** over BM25.
- T2R beats the frozen 4B retriever: +0.042 [0.004, 0.077], Holm-adjusted p = 0.033. This margin comes from signatures seen in dev (§6.6).
- NLI on the hybrid pool beats the frozen 4B model by only +0.030, with a CI that includes zero ([−0.002, 0.065]).

**Robustness to the template defect.** Excluding the 27 defective test queries leaves all 99 needs and changes no conclusion:

| Comparison | All 198 q | Clean 171 q |
|---|---|---|
| NLI on B4 − B4 | +.047 | +.050 [.011, .090] |
| T2R − T1 (s42) | +.069 | +.071 [.033, .113] |
| T2R − Qwen3-4B | +.042 | +.040 [.002, .080] |
| T1 − T2 (3 seeds) | +.081 | +.082 [.050, .118] |
| Reranker-4B − B4 | −.094 | −.096 [−.145, −.054] |

### 6.2 NLI reranking helps every pool; generic reranking hurts

| Reranked run − its own pool | Δ nDCG@10 | 95% CI |
|---|---|---|
| NLI on BM25 | +0.120 | [0.067, 0.174] |
| NLI on Qwen3-0.6B | +0.051 | [0.019, 0.085] |
| NLI on hybrid | +0.047 | [0.010, 0.087] |
| NLI on T1 (T2R) | +0.069 | [0.030, 0.109] |
| Qwen3-Reranker-4B on hybrid | −0.094 | [−0.136, −0.050] |

On the hybrid pool, the NLI reranker wins on 35 needs, ties on 39 and loses on 25.

The generic Qwen3-Reranker makes its identical hybrid pool worse, and the larger model is worse:
- test: −0.094 at 4B;
- dev: −0.013 at 0.6B and −0.080 at 4B.

A sentence about the right aspects with the wrong polarity looks highly "relevant" to a generic reranker. On the BM25 pool, dev nDCG@10 rises monotonically with the weight on the NLI score, from 0.162 at λ = 0 to 0.268 at λ = 1.

### 6.3 Typed hard negatives hurt the retriever (RQ2/RQ3)

| Condition | Frozen | T1 | T2 | Δ (T1 − T2) [95% CI] |
|---|---|---|---|---|
| 0.6B, 3 seeds | .222 | .238 ± .004 | .157 ± .006 | +.081 [.049, .113] |
| 0.6B, 4× steps | .222 | .236 | .155 | +.080 [.044, .119] |
| 4B | .269 | .253 | .170 | +.083 [.042, .123] |
| rest16, seed 42 | .426 | .385 | .404 | −.019 [−.045, .008], p = 0.18 |

| Ablation (0.6B, seed 42) | nDCG@10 | R@100 | Δ vs T2 |
|---|---|---|---|
| T2 (all types) | .162 | .519 | — |
| A1 (−reversal) | .180 | .563 | +.018 [.006, .033] |
| A2 (−partial) | .180 | .582 | +.018 [.008, .028] |
| A3 (−substitution) | .170 | .536 | +.008 [.000, .017] |
| T1 (topical only) | .242 | .718 | +.080 [.047, .113] |

- **Typed negatives damage recall, not only ranking.** T2 drops Recall@100 to 0.508, below the frozen model (0.638) and BM25 (0.576).
- **Typed negatives are not easier by score.** Restricting typed picks to BM25's top 10 produced a byte-identical adapter (D-019).
- **The likely explanation**, which is not proven: a typed negative is relevant to a neighbouring need whose query differs by a word or two. For example, a partial match for "food+ & service−" is relevant to "food+". Contrastive pressure then asks one vector per sentence to encode polarity and conjunction.
- **The effect is corpus-dependent.** On rest16 the sign flips but the difference is not significant, and both adapters stay below the frozen base. We claim only that typed quotas hurt substantially on MAMS.

### 6.4 What nDCG hides: polarity sensitivity

| System | nDCG@10 | Mismatch@10 ↓ | Partial@10 ↓ | Paired flip ↑ |
|---|---|---|---|---|
| BM25 | .167 | .224 | **.227** | .056 |
| Hybrid (B4) | .252 | .259 | .274 | .028 |
| T1 (seed 42) | .242 | .270 | .282 | .083 |
| NLI on B4 | .299 | **.192** | .288 | .106 |
| T2R | **.310** | .224 | .297 | **.206** |

- **Flip accuracy.** The hybrid beats BM25 by 0.085 nDCG@10 yet scores below it on flip accuracy. NLI reranking raises flip accuracy to 0.206 on the T1 pool, almost four times BM25.
- **Partial matches.** The partial-constraint rate stays at 0.23–0.30 for every system; partial matches are everyone's residual error.
- **The NLI scorer as an extractor.** Its pair micro-F1 is 0.214 on test: strong on explicit polarities, weak on neutral ones (Appendix table in the paper).

### 6.5 Transfer and parsing

| MAMS T1 adapter, zero-shot (test) | Frozen 0.6B | Adapted | Δ |
|---|---|---|---|
| Laptop-ACOS | .317 | .256 | −.061 |
| Restaurant-ACOS | .426 | .365 | −.061 |

| LLM paraphrases (dev, BM25 pool) | nDCG@10 |
|---|---|
| BM25 | .166 |
| NLI, parsed constraints | .221 |
| NLI, gold constraints (analysis only) | .264 |

- **Transfer.** The adapter transfers negatively, even within the restaurant domain. The NLI reranker needs no training, but it was not evaluated on ACOS.
- **Parsing.** The parser matches only 42% of LLM paraphrases exactly. Twelve of the 150 fall back to the first stage, and the silent misparses cost more.
- **The gold gap.** Gold constraints would add +0.044 more, nearly as much as reranking gains with parsed constraints (+0.055).

### 6.6 Seen and unseen constraint signatures

| System | All | Seen (78 needs) | Unseen (21 needs) |
|---|---|---|---|
| BM25 | .167 | .179 | .122 |
| Qwen3-Emb-0.6B | .222 | .248 | .121 |
| Qwen3-Emb-4B | .269 | .290 | .190 |
| Hybrid (B4) | .252 | .273 | .173 |
| T1 (seed 42) | .242 | .273 | .125 |
| NLI on B4 | .299 | .319 | **.224** |
| T2R | **.310** | **.343** | .189 |
| *NLI on B4 − B4* | +.047 | +.046 [.003, .089] | +.051 [−.013, .121] |
| *T2R − Qwen3-4B* | +.042 | +.053 [.006, .096] | −.001 [−.057, .056] |
| *T1 − Qwen3-0.6B* | +.020 | +.025 [−.028, .076] | +.004 [−.066, .060] |

Unseen needs have 1.4 relevant sentences per query, against 25.0 for seen needs. The hybrid pool's Recall@100 on unseen queries is 0.77, so coverage is not the problem.

- **The 4B margin.** T2R's margin over the frozen 4B model comes entirely from seen signatures.
- **Fine-tuning.** The fine-tuned retriever's advantage disappears on unseen signatures.
- **The reranker.** Its gain keeps its size on unseen needs (+0.051 vs +0.046), but with 21 needs the interval includes zero (5 wins, 13 ties, 3 losses).

## 7. Discussion and conclusion

**Training buys recall; reranking buys precision.** Fine-tuning barely changes nDCG@10 over the frozen 0.6B model (+0.020 [−0.023, 0.064]), but it raises Recall@100 from 0.638 to 0.718. The NLI reranker then moves constraint-satisfying sentences into the top 10. T2R combines the pool with the highest recall and the precision step.

**What the reranker should compute.** A generic reranker, even at 4B, degrades its pool. A 0.14B NLI model that answers one aspect-bound yes/no question per constraint improves every pool.

**Conclusion.** Constraint-level NLI reranking carries the gains:
- alone, it lifts BM25 from 0.167 to 0.287;
- on a fine-tuned 0.6B retriever it reaches 0.310;
- its margin over a frozen 4B retriever, which has more than five times the parameters of the whole pipeline, is significant on covered signatures.

Label-typed hard negatives hurt on the primary corpus, and fine-tuned adapters transfer negatively. On unseen signatures only the reranker's gain keeps its size, without significance at 21 needs.

**Next steps.**
- A signature-disjoint cross-validated evaluation over a pooled collection.
- Fixing the "praising" template and re-running.
- A learned constraint parser.
- A human audit of the label-derived relevance.

## 8. Limitations

- **Topic overlap and size.**
  - Dev and test share 78/99 needs, so λ was tuned on queries that also occur in test.
  - 98 of the 99 test signatures also occur among the training needs.
  - With 99 needs, differences of about 0.05 nDCG@10 are detectable. TREC tracks typically use about 50 topics.
- **Template defect and baseline protocol.**
  - 27 test queries, and 53 train queries, carry the "praising" defect.
  - The frozen Qwen3 baselines ran through a sentence-transformers loader that may add the query instruction on top of ours (D-021).
- **Label-derived relevance.** No human agreement figure yet; the audit sheet is `docs/review/qrel_audit_sheet.csv`.
- **Replication breadth.**
  - One primary corpus.
  - The rest16 replication is single-seed.
  - Training budgets are small (64 steps).
  - Transfer and paraphrase numbers come from single runs.
- **Scope of the reranker.**
  - It needs an aspect lexicon and a parser.
  - Its neutral-polarity scores are weak.
  - It was not evaluated on ACOS.
  - Latency was not optimized.

## 9. Reproducibility and audit trail

```bash
# numbers and figures (repository root)
python paper/aspectir/scripts/compute_stats.py
python -m aspectir prepare --config configs/baseline.yaml       # rebuilds data/prepared from public MAMS files
python paper/aspectir/scripts/signature_slices.py --prepared data/prepared
python paper/aspectir/scripts/make_figures.py
cd paper/aspectir && bash compile.sh                             # builds main.pdf
```

`signature_slices.py` refuses to run unless the rebuilt query ids and per-query BM25 scores match the archived runs.

**Values from the decision log** (runs without exported per-query files):

| Value | Source |
|---|---|
| Transfer numbers and the frozen rest16 base | D-020 |
| Paraphrase track | D-016 |
| 0.993/0.006 binding example; decl-v2 selection; BM25-pool aggregator comparison | D-012 |
| Dev score of the dense pool | D-013 |

**Invalidated runs, never reported.**
- D-015: a pooling bug.
- D-018: K silently collapsed to 1.

Further entries:
- D-019: T2-hard was degenerate (byte-identical adapter).
- D-022: a misconfigured rest16 run was caught and fixed.

**Corrections relative to the previous version of this file** (the authoritative paper describes the current state):
- T1 is topical-class negatives, not unrestricted top-scored negatives.
- The per-label opinion F1 values quoted before were dev numbers.
- The previous held-out-slice table did not average back to the full-test numbers. The slices are recomputed after an exact rebuild of the benchmark.
- The parser is not exact on templates: it misreads the 27 defective queries.
- References to the MAMS and ANCE papers are corrected in `paper/aspectir/refs.bib`.
