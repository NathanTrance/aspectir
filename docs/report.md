# Score the Constraint, Not the Topic: Aspect-Bound NLI Reranking for Opinion-Constrained Review Retrieval

*Nhat Hong Tran, Luong Tung Nguyen, Duy Xuan Ta, Anh Duc Nguyen (SOICT, HUST)*

> This is the longer technical version of the course report in `paper/aspectir/` (`main.pdf`), with all ablations and tests.
> It uses system codes; the short report calls O3 "hybrid + NLI", T2R "fine-tuned retriever + NLI", T1 "simple negatives" and T2 "tricky negatives".
> `paper/aspectir/scripts/` recomputes every number from the per-query run files in `results/raw_metrics/`. The exceptions are a few values from runs whose per-query files were not exported; they are taken from `docs/decisions.md` (see §9).
> Implementation, experiment orchestration and drafting were assisted by an AI coding agent.

---

## Abstract

A user who searches reviews for "great food but poor service" wants sentences that praise the food *and* criticise the service, not just sentences about food and service. We study this task, opinion-constrained review retrieval, and make three contributions.

1. We build a benchmark from the gold aspect–sentiment labels of MAMS, in which a sentence is relevant only if it satisfies every constraint in the query.
2. We show that what matters is checking each constraint separately. A small NLI model asks whether a statement such as "The service was bad." follows from the review. Used off the shelf, this reranker improves every retriever we test, and on top of a small fine-tuned retriever it beats a frozen embedding model with more than five times as many parameters, while a generic reranker of that size makes the ranking worse. Fine-tuning the small checker on the benchmark's training labels raises its gain far more, also on constraint combinations never seen during tuning, whereas fine-tuning a generic reranker does not help. On two other review collections the off-the-shelf checker still improves the ranking, but the fine-tuned one is no better than it.
3. We report two negative results. Training with hard negatives chosen by the constraint they violate works worse than training with sentences that mention none of the requested aspects, and fine-tuned retrievers become worse than their untrained versions on other review collections.

---

## 1. Introduction

Opinion retrieval has a long history (TREC Blog track; Eguchi & Lavrenko 2006; Zhang et al. 2007; Ganesan & Zhai 2012), but it mostly treats opinion as one document-level property layered on topical relevance. ABSA labels (Hu & Liu 2004; SemEval-2014; MAMS) make aspect-level relevance definable. We use them to build a retrieval task in which relevance means that **every** constraint holds.

Standard rankers are not built for this. BM25 matches words, dense bi-encoders are trained for topical relevance, and cross-encoder rerankers learn a single notion of "relevant". Benchmarks for negation, instructions and set operations show that such models ignore explicit conditions (NevIR, FollowIR, InstructIR, QUEST).

We ask two questions:
1. What should a reranker compute for a query made of aspect–polarity constraints?
2. Can a retriever learn the constraints if its hard negatives are chosen by the constraint they violate?

**Contributions**
- A deterministic, audited benchmark for multi-constraint aspect–sentiment retrieval. Its diagnostics separate polarity sensitivity from topical relevance: polarity mismatch, partial-constraint rate and paired-flip accuracy.
- Constraint-level NLI reranking with declarative, aspect-bound hypotheses. It needs no training, documents a hypothesis-binding confound, and improves all four candidate pools. Fine-tuned on the training labels, the same 0.14B scorer lifts the best pipeline to 0.495 nDCG@10, while a fine-tuned generic reranker still degrades its pool.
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
- *Aggregation.* For the zero-shot scorer, product, the dev choice: C(d, q) = ∏ s(d, c).
- *Fusion.* Within the top-100 pool, S = (1 − λ)·mm(IR) + λ·mm(C).
- *Naming.* **O3** is the reranker applied to an untrained pool; **T2R** is the reranker applied to the fine-tuned T1 retriever; **O3-FT** uses the fine-tuned scorer below.

**Fine-tuning the scorer (O3-FT, D-027).**
- *Pairs.* From the training split's gold labels only. For every gold (sentence, aspect, polarity), each hypothesis of that polarity is an entailment pair; the hypotheses of the two other polarities of the same aspect are contradiction pairs. Aspects without a gold label are never used (a missing annotation is not a verified absence). 3,149 sentences give 99,260 pairs (31,380 entailment, 67,880 contradiction).
- *Training.* All weights, one epoch, batch 64, learning rate 2e-5, 6% warm-up, 5% of the pairs held out (held-out accuracy 0.936). No dev or test label is used.
- *Over-confidence.* 35% of test grid cells score above 0.5 (9% zero-shot). On the hybrid pool the run fuses raw scores with the mean aggregator at λ = 0.5; since RRF scores stay below 0.033, this ranks by the opinion score and lets retrieval break near-ties. That configuration was fixed without an archived dev sweep, so the BM25 pool is also reported with every choice made on dev.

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

**Selection protocol.** Everything is chosen on dev, and each frozen configuration gets one test pass. (The fine-tuned scorer was added later: on the BM25 pool its normalization, aggregator and λ are chosen on dev; its hybrid run used a fixed configuration, checked against the hybrid dev pool. Its three comparisons form a second Holm family.) That yields one NLI configuration per pool, all with the product aggregator, and all four are reported:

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
- 99 requests; outputs cached.
- 150 paraphrases accepted and 48 rejected.

**Implementation.**
- Training and evaluation run on a single GPU; LoRA training fits at both model sizes.
- Almost every number is recomputed from per-query run files by a released script (§9 lists the exceptions).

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
| T2R | NLI on T1, seed 42 (λ = 0.4) | .310 | .390 | .197 | **.718** | .231 |
| O3-FT | Fine-tuned NLI on B1 (all choices on dev, λ = 1) | .414 | .513 | .218 | .576 | .306 |
| O3-FT | Fine-tuned NLI on B4 (raw fusion, λ = 0.5) | .462 | .533 | .259 | .668 | .342 |
| **T2R-FT** | **Fine-tuned NLI on T1, seed 42 (raw fusion, λ = 0.8)** | **.495** | **.563** | **.280** | **.718** | **.385** |

- On nDCG@10, every run with the NLI reranker is above every run without it. NLI on the 0.6B dense pool clears the frozen 4B retriever by only 0.004.
- Among the systems of the primary analysis, T2R is best on nDCG@10, MRR@10, P@10 and MAP@100; its Recall@100 is its pool's. It is **+86%** over BM25.
- The fine-tuned scorer (added later, §6.3) lifts the hybrid pool to 0.462 (+0.163 over the zero-shot scorer) and the T1 pool to **0.495** (+0.185), the best result.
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
| NLI-FT − NLI on B4 | +.163 | +.178 [.128, .227] |
| NLI-FT on T1 − T2R | +.185 | +.204 [.156, .256] |

### 6.2 NLI reranking helps every pool; generic reranking hurts

| Reranked run − its own pool | Δ nDCG@10 | 95% CI |
|---|---|---|
| NLI on BM25 | +0.120 | [0.067, 0.174] |
| NLI on Qwen3-0.6B | +0.051 | [0.019, 0.085] |
| NLI on hybrid | +0.047 | [0.010, 0.087] |
| NLI on T1 (T2R) | +0.069 | [0.030, 0.109] |
| Fine-tuned NLI on BM25 | +0.247 | [0.186, 0.307] |
| Fine-tuned NLI on hybrid | +0.210 | [0.157, 0.265] |
| Fine-tuned NLI on T1 | +0.254 | [0.196, 0.311] |
| Qwen3-Reranker-4B on hybrid | −0.094 | [−0.136, −0.050] |

On the hybrid pool, the NLI reranker wins on 35 needs, ties on 39 and loses on 25.

The generic Qwen3-Reranker makes its identical hybrid pool worse, and the larger model is worse:
- test: −0.094 at 4B;
- dev: −0.013 at 0.6B and −0.080 at 4B.

A sentence about the right aspects with the wrong polarity looks highly "relevant" to a generic reranker. On the BM25 pool, dev nDCG@10 rises monotonically with the weight on the NLI score, from 0.162 at λ = 0 to 0.268 at λ = 1.

### 6.3 Fine-tuning the rerankers: the NLI scorer gains, the generic reranker does not

**(a) NLI scorer, test nDCG@10.**

| Pool | Zero-shot | Fine-tuned | Δ [95% CI] |
|---|---|---|---|
| BM25, all choices on dev | .286 | .414 | +.129 [.076, .183] |
| Hybrid B4 | .299 | .462 | +.163 [.115, .214] |
| T1 (seed 42) | .310 | .495 | +.185 [.139, .234] |

- On the hybrid pool: Holm-adjusted p < 0.001, 61 needs won and 14 lost; +0.193 [0.140, 0.251] over the frozen 4B retriever.
- Hybrid **dev** pool, ranking by the opinion score alone: 0.460 against 0.266 (best mixture 0.475), so the gain comes from the scores, not from the fusion.
- Normalization, aggregator and λ are the best of a full dev sweep on every pool (`scripts/eval_ft_pools.py`).
- **T1 against the hybrid pool:** +0.034 [0.012, 0.058], Holm-adjusted p = 0.004; +0.227 [0.172, 0.286] over the frozen 4B retriever. T1 has the higher Recall@100 (0.718 against 0.668). The other two T1 seeds give 0.494 and 0.491 with the same setting.
- **Dev does not predict that order:** hybrid 0.475, T1 0.470. A single dev-selected system would be O3-FT at 0.462; the T1 advantage is a test-set finding.

**(b) What changed (test).**

| | Zero-shot | Fine-tuned |
|---|---|---|
| Pair recall / precision (threshold 0.5) | .22 / .21 | .85 / .20 |
| Aspects without a gold label that get a polarity ≥ 0.5 | .16 | .98 |
| Polarity mismatch@10, BM25 pool (BM25 alone .224) | .149 | .086 |
| Partial-constraint rate@10, BM25 pool (BM25 alone .227) | .286 | .369 |

The fine-tuned scorer never saw an unmentioned aspect in training, so it asserts some polarity for almost every aspect. Ranking tolerates this: within a pool, a sentence that states the requested polarity still scores above one that states the opposite. The remaining errors are sentences that satisfy one constraint strongly.

**(c) The generic reranker does not benefit** (Qwen3-Reranker-0.6B, LoRA r32/α64 on the matched T1 training groups, hybrid dev pool, D-028):

| Reranker | dev nDCG@10 |
|---|---|
| no reranking (pool) | .227 |
| untrained | .214 |
| LoRA, pointwise yes/no loss | .194 |
| LoRA, pairwise group softmax | .137 |

- Pairwise training saturates the scores: 60% of all candidates get P(yes) ≥ 0.99, and on 197 of 198 queries the whole top 10 does.
- The supervision differs: T1 groups contain topical negatives only, so the generic reranker never saw a wrong-polarity sentence, while the NLI scorer was trained on such contradictions. The contrast does not isolate the model format from the training signal. Not run on test.

### 6.4 Typed hard negatives hurt the retriever (RQ2/RQ3)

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

### 6.5 What nDCG hides: polarity sensitivity

| System | nDCG@10 | Mismatch@10 ↓ | Partial@10 ↓ | Paired flip ↑ |
|---|---|---|---|---|
| BM25 | .167 | .224 | **.227** | .056 |
| Hybrid (B4) | .252 | .259 | .274 | .028 |
| T1 (seed 42) | .242 | .270 | .282 | .083 |
| NLI on B4 | .299 | .192 | .288 | .106 |
| T2R | .310 | .224 | .297 | .206 |
| NLI-FT on B4 | .462 | **.087** | .356 | .622 |
| NLI-FT on T1 | **.495** | .088 | .387 | **.667** |

- **Flip accuracy.** The hybrid beats BM25 by 0.085 nDCG@10 yet scores below it on flip accuracy. Zero-shot NLI reranking raises flip accuracy to 0.206 on the T1 pool, almost four times BM25; the fine-tuned scorer reaches 0.622 and 0.667. Part of that comes from the setting: with the same raw fusion and mean aggregator, the zero-shot scorer reaches 0.300 on the hybrid pool (nDCG@10 0.290).
- **Partial matches.** The partial-constraint rate rises from 0.23 for BM25 to 0.39 for the best system. With most polarity errors gone, partial matches are the main residual error.
- **The NLI scorer as an extractor.** Its pair micro-F1 is 0.214 on test: strong on explicit polarities, weak on neutral ones (Appendix table in the paper).

### 6.6 Transfer and parsing

| MAMS T1 adapter, zero-shot (test) | Frozen 0.6B | Adapted | Δ |
|---|---|---|---|
| Laptop-ACOS | .317 | .256 | −.061 |
| Restaurant-ACOS | .426 | .365 | −.061 |

| NLI reranking of BM25, tuned on MAMS only (test) | BM25 | NLI | NLI-FT | NLI-FT − NLI |
|---|---|---|---|---|
| Laptop-ACOS (93 needs) | .211 | **.320** | .319 | −.001 [−.034, .037] |
| Restaurant-ACOS (45 needs) | .175 | **.461** | .409 | −.052 [−.109, .002] |

| LLM paraphrases (dev, BM25 pool) | nDCG@10 |
|---|---|
| BM25 | .166 |
| NLI, parsed constraints | .221 |
| NLI, gold constraints (analysis only) | .264 |

- **Transfer.** The adapter transfers negatively, even within the restaurant domain. The zero-shot NLI reranker transfers: +0.286 [0.206, 0.372] over BM25 on Restaurant-ACOS and +0.108 [0.064, 0.160] on Laptop-ACOS, with nothing tuned there. The fine-tuned scorer also beats BM25 but not the zero-shot scorer, so its extra gain is specific to MAMS.
- **The fine-tuned scorer as an extractor on ACOS.** Over all pairs (threshold 0.95) its micro-F1 falls below the zero-shot scorer: 0.196 against 0.317 (Restaurant), 0.124 against 0.239 (Laptop). Most of the loss is asserted neutral opinions and aspects ACOS never labels; on positive and negative pairs of labelled aspects it is 0.507 against 0.401 and 0.281 against 0.298.
- **Parsing.** The parser matches only 42% of LLM paraphrases exactly. Twelve of the 150 fall back to the first stage, and the silent misparses cost more.
- **The gold gap.** Gold constraints would add +0.044 more, nearly as much as reranking gains with parsed constraints (+0.055).

### 6.7 Seen and unseen constraint signatures

| System | All | Seen (78 needs) | Unseen (21 needs) |
|---|---|---|---|
| BM25 | .167 | .179 | .122 |
| Qwen3-Emb-0.6B | .222 | .248 | .121 |
| Qwen3-Emb-4B | .269 | .290 | .190 |
| Hybrid (B4) | .252 | .273 | .173 |
| T1 (seed 42) | .242 | .273 | .125 |
| NLI on B4 | .299 | .319 | .224 |
| T2R | .310 | .343 | .189 |
| NLI-FT on B4 | .462 | .486 | .369 |
| **NLI-FT on T1** | **.495** | **.525** | **.386** |
| *NLI on B4 − B4* | +.047 | +.046 [.003, .089] | +.051 [−.013, .121] |
| *T2R − Qwen3-4B* | +.042 | +.053 [.006, .096] | −.001 [−.057, .056] |
| *T1 − Qwen3-0.6B* | +.020 | +.025 [−.028, .076] | +.004 [−.066, .060] |
| *NLI-FT − NLI on B4* | +.163 | +.168 [.121, .218] | +.146 [.031, .274] |
| *NLI-FT on B4 − Qwen3-4B* | +.193 | +.197 [.137, .255] | +.179 [.037, .333] |
| *NLI-FT on T1 − T2R* | +.185 | +.182 [.134, .232] | +.198 [.075, .338] |
| *NLI-FT, T1 − B4 pool* | +.034 | +.038 [.012, .068] | +.017 [−.014, .059] |

Unseen needs have 1.4 relevant sentences per query, against 25.0 for seen needs. The hybrid pool's Recall@100 on unseen queries is 0.77, so coverage is not the problem.

- **The 4B margin.** T2R's margin over the frozen 4B model comes entirely from seen signatures.
- **Fine-tuning.** The fine-tuned retriever's advantage disappears on unseen signatures.
- **The reranker.** Its gain keeps its size on unseen needs (+0.051 vs +0.046), but with 21 needs the interval includes zero (5 wins, 13 ties, 3 losses).
- **The fine-tuned scorer.** It keeps its lead on unseen signatures, over the zero-shot scorer and over the frozen 4B retriever, with both intervals above zero. Its training pairs are per aspect and polarity, not per signature, so an unseen combination of seen aspect–polarity pairs is not new to it.

## 7. Discussion and conclusion

**Training buys recall; reranking buys precision.** Fine-tuning barely changes nDCG@10 over the frozen 0.6B model (+0.020 [−0.023, 0.064]), but it raises Recall@100 from 0.638 to 0.718. The NLI reranker then moves constraint-satisfying sentences into the top 10. T2R combines the pool with the highest recall and the precision step. Training the reranker's scorer paid off most: the fine-tuned NLI scorer adds +0.163 on the hybrid pool and +0.185 on the T1 pool, where retriever fine-tuning changed nDCG@10 by +0.020.

**What the reranker should compute.** A generic reranker, even at 4B, degrades its pool. A 0.14B NLI model that answers one aspect-bound yes/no question per constraint improves every pool. Fine-tuning sharpens the contrast: trained on per-constraint labels, the per-constraint scorer gains much more; trained on the retriever's groups, the generic reranker gets worse (that comparison also differs in supervision).

**Conclusion.** Constraint-level NLI reranking carries the gains:
- alone, it lifts BM25 from 0.167 to 0.287;
- on a fine-tuned 0.6B retriever it reaches 0.310;
- its margin over a frozen 4B retriever, which has more than five times the parameters of the whole pipeline, is significant on covered signatures;
- fine-tuned on the training labels, the same 0.14B scorer reaches 0.462 on the hybrid pool and 0.495 on the T1 pool, and also leads on unseen signatures;
- that extra gain is specific to MAMS: on two other corpora the zero-shot scorer still improves BM25, and the fine-tuned one is no better than it.

Label-typed hard negatives hurt on the primary corpus, and fine-tuned adapters transfer negatively. With the zero-shot scorer, the margin over the larger retriever disappears on unseen signatures; the fine-tuned scorer keeps it.

**Next steps.**
- A learned constraint parser.
- Training pairs that teach the scorer when an aspect is absent.
- Fine-tuning the scorer on several corpora at once.
- A signature-disjoint cross-validated evaluation over a pooled collection.
- Fixing the "praising" template and re-running.
- A human audit of the label-derived relevance.

## 8. Limitations

- **Topic overlap and size.**
  - Dev and test share 78/99 needs, so λ was tuned on queries that also occur in test.
  - 98 of the 99 test signatures also occur among the training needs.
  - With 99 needs, differences of about 0.05 nDCG@10 are detectable. TREC tracks typically use about 50 topics.
- **Template defect and baseline protocol.**
  - 27 test queries, and 53 train queries, carry the "praising" defect.
  - The frozen Qwen3 baselines ran through a sentence-transformers loader that may add the query instruction on top of ours (D-021).
- **Label-derived relevance.** No human agreement figure yet; the audit sheet is `docs/review/qrel_audit_sheet.csv`. The labels also contain errors: MAMS marks "The staff were friendly, but the food just wasn't that great." as staff negative and food positive.
- **Replication breadth.**
  - One primary corpus.
  - The rest16 replication is single-seed.
  - Training budgets are small (64 steps).
  - Transfer and paraphrase numbers come from single runs.
- **Scope of the reranker.**
  - It needs an aspect lexicon and a parser.
  - Its neutral-polarity scores are weak.
  - On ACOS it was evaluated only on the BM25 pool.
  - Latency was not optimized.
- **The fine-tuned scorer.**
  - It learns from the same kind of gold labels that define relevance (disjoint sentences): an in-domain supervised gain that disappears on two other corpora.
  - One training run, one seed.
  - Its best result, on the T1 pool, is a test-set finding: dev slightly prefers the hybrid pool, and several pools were evaluated on test.
  - It asserts a polarity for almost every aspect, so its extraction precision is low.
  - The generic-reranker comparison differs in supervision and was run on dev only.

## 9. Reproducibility and audit trail

```bash
# numbers and figures (repository root)
python paper/aspectir/scripts/compute_stats.py
python -m aspectir prepare --config configs/baseline.yaml       # rebuilds data/prepared from public MAMS files
python paper/aspectir/scripts/signature_slices.py --prepared data/prepared
python scripts/eval_nli_ft.py                                    # fine-tuned scorer: BM25-pool protocol, dev checks, diagnostics
python scripts/eval_ft_pools.py                                  # hybrid and T1 pools, paired flip, ACOS transfer (needs data/prepared_acos)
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
| Fine-tuned scorer and generic-reranker study (training runs; weights not in the repository) | D-027, D-028, D-030 |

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
