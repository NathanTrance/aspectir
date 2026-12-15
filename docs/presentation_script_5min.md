# Presentation script — 5-minute progress update

Deck: `Progress_Update_5min.pptx` (6 slides). The full script runs ≈ 5 min 20 s at a normal pace; skipping the two *[optional]* parts brings it to ≈ 5 min.

| Slide | Content | Time |
|---|---|---|
| 1 | Title | ≈ 10 s |
| 2 | Why it matters, the task, the benchmark | ≈ 80 s |
| 3 | Approach + fine-tuning experiment | ≈ 75 s |
| 4 | Results | ≈ 70 s |
| 5 | What we learned, next steps | ≈ 80 s |
| 6 | Thank you | ≈ 5 s |
| 7 | Appendix: datasets (only if asked) | — |
| 8 | Appendix: queries and labels (only if asked) | — |

---

## Slide 1 — Title

Hi everyone. This is a quick progress update on my Web Mining project: searching reviews for specific opinions about specific aspects.

## Slide 2 — Why it matters

**Motivation (top row).** When we choose a restaurant or a laptop, we read reviews. But there are hundreds of them, and we usually care about only a few things. If you're taking a client to dinner, you want to know whether the *service* is good, not just the food.

The problem is that reviews are mixed: one sentence can praise one thing and criticise another. Star ratings average all of that into one number, and keyword search only matches words, so it can't tell praise from criticism. Restaurants need the same thing from the other side: find every review that complains about the service.

*[optional]* On the research side, retrieval models are trained for topic relevance, and aspect-based sentiment models classify sentences but don't search. This project sits between the two: information retrieval plus opinion mining.

**Example (left).** For "great food but poor service", only the first sentence satisfies both conditions. The second one praises the service too, and the third never mentions the food. But both contain the words "great", "poor" and "service", so keyword search happily ranks them high.

**Benchmark (right).** There was no benchmark for this, so I built one from the existing aspect–sentiment labels of the MAMS dataset: 99 information needs, 198 queries and 400 review sentences in the test set. A sentence counts as relevant only if **every** condition holds.

## Slide 3 — Approach

The approach has two steps.

**Step one** finds candidates by topic: BM25 combined with a dense retriever returns the top 100 sentences. That gets the topic right, but it doesn't check opinions. In parallel, a parser turns the query into conditions: food positive, service negative.

**Step two** is the core. For each condition, a small off-the-shelf NLI model, about 0.14 billion parameters, checks whether a statement like "The food was good." or "The service was bad." follows from the review. A sentence only scores high if it passes all the checks. Finally, the topic score and the opinion score are combined into the ranking.

**Fine-tuning experiment (bottom box).** I also fine-tuned the step-one retriever, a 0.6-billion-parameter model, using LoRA on the training data. The question was: can the retriever learn these opinion conditions by itself if we train it with the right examples? I'll give the answer at the end.

*(If asked about the check statements: they must name the aspect directly, "The food was bad." If you phrase it as "the reviewer is negative about the food", the model gets fooled by the overall mood of the sentence.)*

## Slide 4 — Results

These are the test results, measured with nDCG@10; higher is better.

BM25 gets 0.167. Dense and hybrid retrieval do better, around 0.22 to 0.25. Adding the opinion check lifts the hybrid to 0.299, and on the fine-tuned 0.6B retriever it reaches 0.310, about 86% above BM25.

The main point: this pipeline is about five times smaller than a 4-billion-parameter embedding model, yet it beats it, 0.310 versus 0.269. One caveat, in the footnote: that advantage comes from query types the system saw during tuning. On completely new query types the two are tied. So it's a promising result, not a final one.

## Slide 5 — What we learned, next steps

Three takeaways.

**One:** for this task, checking each condition explicitly matters more than using a bigger model.

**Two, the fine-tuning experiment.** Training a retriever means showing it a query, a correct sentence and some wrong sentences, so it learns to push the wrong ones away. I compared two kinds of wrong sentences: easy ones that don't mention food or service at all, and tricky near-misses, like "the food was bad", the opposite opinion. I expected the near-misses to teach the model about opinions. They did the opposite: the model got worse. The likely reason is that a near-miss for one query is often a correct answer for a similar query, so the model is told the same sentence is both right and wrong.

**Three, the limits:** the queries come from templates, relevance comes from existing labels rather than human judgement, and new query types are still harder.

**Next steps:** first, fine-tune the NLI reranker on those near-miss examples, because the reranker reads the query and the sentence together, so it can learn what the retriever couldn't. Second, a live demo on Apache Solr: Solr's BM25 search finds the topic, and the opinion scores re-rank the results. *[optional]* Then a human check of the labels, fixing one query template, and testing on query types never seen in tuning.

## Slide 6 — Thank you

Thank you, I'm happy to take questions.

## Slide 7 — Appendix: datasets (only if asked)

Here are the three datasets. MAMS is the main benchmark: every sentence mentions at least two aspects, and 646 of the 3,949 sentences mix positive and negative, which is exactly the hard case. Restaurant-ACOS is a second restaurant corpus used to replicate the training results, and Laptop-ACOS tests whether a model trained on restaurants transfers to a new domain. In the table, a need is one aspect–sentiment combination, each need becomes two template queries, and a qrel is one query paired with one relevant sentence.

## Slide 8 — Appendix: how queries and labels are built (only if asked)

Every need becomes two template queries; the table shows the four query types. A sentence is relevant only if every condition holds in the gold labels, so a partial match counts as wrong. For example, "Great food but poor service" has 10 relevant sentences in the test set, such as "The food was good, but it's not worth the wait, or the lousy service." Same-aspect conflicts like "food good and food bad" are excluded, and needs with no relevant sentence are dropped.

---

## Likely questions

| Question | Answer |
|---|---|
| Why not use an LLM to rerank? | I haven't tried large LLM rerankers yet; the goal was something cheap that runs locally. A generic 4B reranker I did try made results worse (0.158 vs 0.252), because it scores topic relevance rather than checking each condition. Comparing with an LLM is a natural next step. |
| Isn't the benchmark small? | 99 test needs is normal; TREC tracks often use about 50 topics. The 400-sentence collection is small, but it's MAMS's official split. The real weakness is that query types overlap between tuning and test, which is why I measured new query types separately. |
| Are the labels reliable? | They come from the dataset's gold sentiment labels, so they're a proxy. The next step is a human check and an agreement score (Cohen's kappa). |
| What's the "query template" fix? | One template says "praising" even for negative needs; it affects 27 of 198 test queries. All main results still hold without those queries. I'll fix it and re-run. |
| How is this different from AND in Solr? | Solr's AND works on words: the terms just have to appear. "The service was great but the food was poor" matches "great food AND poor service" even though it's the opposite opinion. My AND is on opinions about aspects, checked per condition by the NLI model. |
| Why did the near-miss negatives hurt? | A sentence that's wrong for one query is often right for a neighbouring one, so the model gets contradictory signals. It even got worse at finding relevant sentences at all: Recall@100 dropped from 0.64 to 0.51. |
