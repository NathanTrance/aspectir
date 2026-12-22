# Presentation script — short version (≈ 5–6 minutes)

Deck: `Progress_Update_5min.pptx` (7 slides + 2 appendix slides). First used for the 5-minute progress update; updated on 2026-12-22 with the fine-tuned opinion check and the Solr demo. The full script runs ≈ 6 min at a normal pace; skipping the *[optional]* parts brings it to ≈ 5 min 15 s.

| Slide | Content | Time |
|---|---|---|
| 1 | Title | ≈ 10 s |
| 2 | Why it matters, the task, the benchmark | ≈ 75 s |
| 3 | Approach + fine-tuning experiment | ≈ 60 s |
| 4 | Results | ≈ 70 s |
| 5 | Live demo on Apache Solr | ≈ 45 s |
| 6 | What we learned, what we did next | ≈ 60 s |
| 7 | Thank you | ≈ 5 s |
| 8 | Appendix: datasets (only if asked) | — |
| 9 | Appendix: queries and labels (only if asked) | — |

---

## Slide 1 — Title

Hi everyone. This is our Web Mining project: searching reviews for specific opinions about specific aspects.

## Slide 2 — Why it matters

**Motivation (top row).** When we choose a restaurant or a laptop, we read reviews. But there are hundreds of them, and we usually care about only a few things. If you're taking a client to dinner, you want to know whether the *service* is good, not just the food.

The problem is that reviews are mixed: one sentence can praise one thing and criticise another. Star ratings average all of that into one number, and keyword search only matches words, so it can't tell praise from criticism. Restaurants need the same thing from the other side: find every review that complains about the service.

*[optional]* On the research side, retrieval models are trained for topic relevance, and aspect-based sentiment models classify sentences but don't search. This project sits between the two: information retrieval plus opinion mining.

**Example (left).** For "great food but poor service", only the first sentence satisfies both conditions. The second one praises the service too, and the third never mentions the food. But both contain the words "great", "poor" and "service", so keyword search happily ranks them high.

**Benchmark (right).** There was no benchmark for this, so I built one from the existing aspect–sentiment labels of the MAMS dataset: 99 information needs, 198 queries and 400 review sentences in the test set. A sentence counts as relevant only if **every** condition holds.

## Slide 3 — Approach

The approach has two steps.

**Step one** finds candidates by topic: BM25 combined with a dense retriever returns the top 100 sentences. That gets the topic right, but it doesn't check opinions. In parallel, a parser turns the query into conditions: food positive, service negative.

**Step two** is the core. For each condition, a small NLI model, about 0.14 billion parameters, checks whether a statement like "The food was good." or "The service was bad." follows from the review. A sentence only scores high if it passes all the checks. Finally, the topic score and the opinion score are combined into the ranking. We first used this model off the shelf; later we also fine-tuned it, which I'll show in the results.

**Fine-tuning experiment (bottom box).** I also fine-tuned the step-one retriever, a 0.6-billion-parameter model, using LoRA on the training data. The question was: can the retriever learn these opinion conditions by itself if we train it with the right examples? I'll give the answer at the end.

*(If asked about the check statements: they must name the aspect directly, "The food was bad." If you phrase it as "the reviewer is negative about the food", the model gets fooled by the overall mood of the sentence.)*

## Slide 4 — Results

These are the test results, measured with nDCG@10; higher is better.

BM25 gets 0.167. Dense and hybrid retrieval do better, around 0.22 to 0.25. Adding the off-the-shelf opinion check lifts the hybrid to 0.299, and on the fine-tuned 0.6B retriever it reaches 0.310, about 86% above BM25.

The green bars are the newest result. We fine-tuned the opinion check itself on the training labels: every labelled opinion, like "food positive", becomes pairs such as "The food was good." (true) and "The food was bad." (false). With that, the hybrid pipeline reaches 0.462, and the pipeline on our fine-tuned retriever 0.495, plus 0.185 on the same candidates. The gain also holds on query types never seen during tuning. Both versions beat a frozen 4-billion-parameter embedding model, 0.269, which is five times larger.

*[optional]* One caveat: the fine-tuned check learns from the same kind of labels that define relevance, just on different sentences, so this is in-domain training. On two other review collections the off-the-shelf check still clearly beats BM25, but the fine-tuned one is no better than it.

## Slide 5 — Live demo on Apache Solr

To connect this to the course, the whole pipeline also runs on Apache Solr. We index 800 review sentences, and each sentence stores its opinion scores as fields, so no model runs at search time. Solr's BM25 finds the candidates, and Solr's re-rank query re-orders the top 100 using those fields.

For "The waiter was rude.", BM25 gets 4 relevant sentences in the top 10, the original check 7, and the fine-tuned check all 10. Over the whole test set: keyword AND finds nothing, because every word of the query must appear; BM25 gets 0.141; with the opinion check 0.301, and 0.423 with the fine-tuned check.

## Slide 6 — What we learned, what we did next

Three takeaways.

**One:** for this task, checking each condition explicitly matters more than using a bigger model.

**Two, the retriever experiment.** Training a retriever means showing it a query, a correct sentence and some wrong sentences, so it learns to push the wrong ones away. I compared easy wrong sentences that don't mention food or service at all with tricky near-misses, like "the food was bad". I expected the near-misses to teach the model about opinions. They did the opposite: the model got worse, probably because a near-miss for one query is often a correct answer for a similar query.

**Three:** training paid off where the constraint check lives. Fine-tuning the opinion check added 0.185; fine-tuning a generic reranker instead made it worse.

**Since the progress update** we did the two things we promised: the fine-tuned check and the Solr demo. **Next:** a learned query parser, because the rule-based one gets only 42% of free-form queries right; teaching the check when an aspect is not mentioned at all, and training it on more than one domain; and a human check of the labels.

## Slide 7 — Thank you

Thank you, I'm happy to take questions.

## Slide 8 — Appendix: datasets (only if asked)

Here are the three datasets. MAMS is the main benchmark: every sentence mentions at least two aspects, and 646 of the 3,949 sentences mix positive and negative, which is exactly the hard case. Restaurant-ACOS is a second restaurant corpus used to replicate the training results, and Laptop-ACOS tests whether a model trained on restaurants transfers to a new domain. In the table, a need is one aspect–sentiment combination, each need becomes two template queries, and a qrel is one query paired with one relevant sentence.

## Slide 9 — Appendix: how queries and labels are built (only if asked)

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
| Did you train the NLI model, or change the reranker? | The formula and parser are unchanged; we fine-tuned only the NLI model. Training pairs come from the training split's gold labels: each labelled opinion gives "true" statements (The food was good.) and "false" ones (The food was bad. / The food was okay.). Aspects without a label are never used. 99,260 pairs, one epoch, 93.6% accuracy on held-out pairs, no dev or test labels. Hybrid pipeline: 0.299 → 0.462; fine-tuned retriever: 0.310 → 0.495. |
| How was the query parser built? | Rules, no model: a lexicon of aspect words (waiter, waitress → staff), three fixed lists of sentiment words, and each aspect takes the nearest sentiment word within 40 characters; "both X and Y" shares one word. If no aspect is found we keep the BM25 order and log it. Exact on 171/198 test queries (the other 27 are a template bug), 42% on LLM paraphrases. |
| Isn't fine-tuning on the same labels cheating? | It uses only the training split, and test sentences are different sentences. But it is in-domain supervision: the model learns the same kind of labels that define relevance, so we tested it on two other corpora. There it is no better than the off-the-shelf model (0.409 vs 0.461 on restaurants, 0.319 vs 0.320 on laptops), though both clearly beat BM25 (0.175 and 0.211). On MAMS the gain also holds on query types never seen in tuning. |
| Did you pick 0.495 because it was best on test? | The settings of each pipeline were chosen on dev, but dev puts the two candidate pools about equal (hybrid 0.475, fine-tuned retriever 0.470). A strict dev choice would be the hybrid, 0.462. We report both. The fine-tuned retriever finds more relevant sentences in its top 100 (72% vs 67%), and its other two training seeds give 0.494 and 0.491. |
| Why did fine-tuning the generic reranker fail? | One relevance score per sentence is the wrong shape for "food good AND service bad". With pairwise training it gave 60% of candidates a score above 0.99, so its top 10 was a tie. Its training data also had no wrong-polarity examples, so it's not a perfectly fair comparison. |
| Why did the near-miss negatives hurt? | A sentence that's wrong for one query is often right for a neighbouring one, so the model gets contradictory signals. It even got worse at finding relevant sentences at all: Recall@100 dropped from 0.64 to 0.51. |
