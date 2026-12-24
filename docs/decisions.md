# Decisions

Running record of every meaningful deviation / choice. Append-only; never rewrite history.

## D-001 — 2026-12-13 — Teacher model = `deepseek-ai/DeepSeek-V4.1-Flash` on the hosted endpoint

`PROJECT_SPEC.md`/`PROMPT.md` name `deepseek-ai/DeepSeek-V4-Flash-0731` as teacher. User instruction (2026-12-13): use the hosted provider's `deepseek-ai/DeepSeek-V4.1-Flash` (`<llm-endpoint>`), verified working with a live chat completion. A fallback endpoint exists (see `docs/private/remote.md`). Concurrency hard-capped at 1. Spec text to be fully harmonized during implementation; the default `LLM_MODEL` in configs will be `deepseek-ai/DeepSeek-V4.1-Flash`.

## D-002 — 2026-12-13 — Machine B access via the remote-exec CLI, one GPU pinned

No SSH to B. All remote operations go through the cluster's remote-exec CLI (`exec` for commands, `cp`/`rsync` for files). Project dir on B: `<remote-project-dir>` (shared storage). The node is shared with other tenants — every GPU job must set `CUDA_VISIBLE_DEVICES` to the assigned GPU and check `nvidia-smi` first. Long jobs: `setsid nohup` inside a remote session with literal-path log files (per the cluster access rules).

## D-003 — 2026-12-13 — Code/data sync strategy A→B

`scripts/transfer.sh push code` (remote CLI rsync, excluding `.venv` and `.git`).
**Gotcha (measured):** the remote path MUST carry the explicit remote-profile prefix; a bare path silently local-copies while reporting success. Models/weights are downloaded on A (B has no egress) into a transfer dir and rsynced; import verifies SHA-256 before use.

## D-004 — 2026-12-13 — Python/torch pinning strategy on B

Driver on B is 525.125.06 → only **cu12x** torch builds (≥525.60.13). Latest mirror torch is 2.15.0 but its default CUDA flavor is unknown → in the server venv, verify `torch.version.cuda` starts with `12.` and a matmul runs on card 6 before pinning; failover candidates: torch 2.9.1 / 2.7.1 (known cu12x). Python on both machines is 3.12 (spec said 3.11 — deviation accepted, 3.12 everywhere keeps A/B parity).

## D-005 — 2026-12-13 — Docs layout (user instruction)

Stable reference docs at `docs/` root (`decisions.md`, `related_work.md`, `setup.md`, …) per spec; dated material under `docs/YYYY-MM/DD/` with a `journal.md` per working day plus that day's notes/reports. Every working session ends with a journal entry + `STATUS.md` update + git commit.

## D-006 — 2026-12-13 — Secrets policy

`opencode.jsonc` (contains live API keys) and `.env*` are git-ignored and never enter dataset bundles or server syncs; `.env.api.example` / `.env.gpu.example` carry placeholders only. GPU-side env has no teacher endpoint/key fields at all.

## D-007 — 2026-12-13 — Lexicon v2: dataset-native categories, no substring matching

Adapter verification against real snapshots showed (a) MAMS treats `staff` and
`service` as DISTINCT gold categories (v1's alias merge would have corrupted
annotations), (b) real categories include place/menu/drinks/miscellaneous.
Lexicons rewritten to dataset-native inventories (v2). The v1 substring
containment fallback was removed after it mapped alias 'fan' ⊂ 'FANCY_FEATURE'
to 'hardware'; rule is now exact-alias > facet-before-'#' > unmapped-stays-raw.

## D-008 — 2026-12-13 — ACOS is TSV, not JSONL; spans are token indices

SPEC assumption (JSONL with char-ish spans) was wrong. Real format:
`sentence⇥aspect_span category sentiment opinion_span[⇥...]`, token spans
`[start,end)` (verified empirically), sentiment ints 0=neg/1=neu/2=pos (repo
Readme + spot checks), `-1,-1` = implicit span. Adapter rewritten; fixtures
rewritten in real format; MAMS char offsets and ACOS token spans are never
mixed (`RawSpan`/`Opinion` fields stay verbatim strings, documented).

## D-009 — 2026-12-13 — Teacher model id + live pilot evidence

`deepseek-ai/DeepSeek-V4.1-Flash` @ the hosted endpoint (`<llm-endpoint>`),
concurrency 1. Pilot (budget-capped 5 requests): 5/5 done, 10/10 items
validated, budget pause at cap, idempotent reruns (SQLite cache, no secret
material stored; provider identity = scheme://host). Budget gate enforced even
for `probe-api` (requires LLM_MAX_REQUESTS ≥ 1).

## D-010 — 2026-12-13 — Machine B proven offline-equivalent

Full pytest suite + `smoke --offline` pass on B (`.venv` from internal mirror,
no internet) with metrics IDENTICAL to A (ndcg@10 0.71745 on fixtures) —
cross-machine determinism + offline contract verified. Real bundle
(aspectir_dataset v1, 17 files) exported on A, transferred, imported on B with
checks green (checksums/qrels/leakage).

## D-011 — 2026-12-13 — hf CLI --exclude takes ONE pattern per flag

`hf download REPO --exclude a b c` treats b, c as positional FILENAMES and
silently ignores excludes (result: empty model dirs + onnx junk). Fixed in
`scripts/prefetch.sh` (one `--exclude` per pattern). Re-ran clean.

## D-012 — 2026-12-13 — NLI hypothesis wording: declarative bank (decl-v2) + dev-frozen rerank config

- Reviewer-meta hypotheses ("The reviewer expresses a negative opinion about food")
  ENTAIL leaked global sentiment: scored 0.993 on "delicious food but terrible
  service" — an aspect-binding failure, exactly the O1-confound the spec
  predicted. Declarative "The food was bad." fixes it (0.006).
- Bank versioned `decl-v2` (5 pos / 6 neg / 3 neu words, max-entailment);
  selected on 120-doc dev sample (+22% micro-F1 over decl-v1), macro computed
  over aspect|sentiment labels.
- Rerank config FROZEN on dev BEFORE any test run: λ=0.8, agg=product (dev
  0.2641; mean 0.2630, min 0.2601; λ curve monotone to 0.8, dips at 0.9).
  Single test pass: 0.2872 vs BM25 0.1670 (+72%). No further test tuning.
- Opinion pair F1 reported honestly with per-label breakdown + coverage;
  neutral/absent-category weakness documented (not tuned away).

## D-013 — 2026-12-13 — Full dev grid then single test passes; dev/test disagreement REPORTED

Pool selection + λ + agg optimized jointly on dev only (grid: 3 pools × λ∈
{.2–.9} × {mean, product, min}); every config's test score is a single pass.
Finding: dev-best (dense λ.4, dev .2731) underperforms test-best (hybrid λ.5,
test .2986); BM25-pool λ.8 sits between (test .2872). Reported as-is —
evidence of selection noise at 99 needs. Significance for the central O3-vs-B4
comparison established by paired bootstrap over needs (CI excludes 0).
Same-pool discipline: O3 comparisons use identical candidate pools per stage-1.

## D-014 — 2026-12-13 — Models staged on B

All 6 models (~19 GB) rsynced A→B (`models/`); integrity by rsync checksums
during transfer; GPU-side verification pending torch install (cu12x check).

## D-015 — 2026-12-13 — CRITICAL pooling bug invalidated first T1/T2 runs (honesty entry)

First GPU T1/T2 runs reached near-zero loss but dev nDCG@10 COLLAPSED
(0.072/0.055 vs base 0.243). Root cause: last-token pooling implemented as
`hidden[row, mask.sum(-1)-1]` — with LEFT padding that indexes at/before the
FIRST real token; Qwen3-Embedding protocol pools the LAST column. Fix:
`hidden[:, -1, :]` in trainer + PEFTEmbedder; base-model sanity verified
(query→correct-doc 0.7665 / partial 0.5728 / unrelated 0.2384). The buggy
runs are INVALIDATED, deleted from `runs/train/`, and excluded from all
reporting. Retrained v2 runs supersede them.

## D-016 — 2026-12-13 — Teacher paraphrase pilot + parser bottleneck finding

99 live teacher jobs (concurrency 1, budget 100, 24.2k/35.1k tokens):
150 validated / 48 rejected (all 'polarity wording missing' — strict by
design; recall limitation documented). Paraphrase track (dev, BM25):
0.1659 → O3-NL 0.2205 → O3-structured 0.2641; parser exact-match 42% on real
wording (vs 100% templates): parsing is the end-to-end bottleneck, silent
misparses cost more than hard failures (12/150 fell back cleanly).

## D-017 — 2026-12-13 — RQ2 first result: conventional > structured negatives (significant)

Matched-budget LoRA runs (correct pooling, seed 42, dev+test single passes):
T1 0.2457 > T2 0.1807 test nDCG@10; bootstrap +0.065 [0.035, 0.098]. T2 loss
converges 10× deeper (0.0003 vs 0.002) — separating taxonomy-balanced but
easier negatives. Working hypothesis: quota diversity dilutes difficulty
(T1 = top-4 BM25 distractors only). Follow-ups: A1–A3 ablations + a
difficulty-controlled T2-hard (quota-balanced within top-N candidates) to
separate 'diversity' from 'easiness'. Reported as-is; the paper story gains a
genuine negative result + mechanism analysis either way.

## D-018 — 2026-12-13 — SECOND budget bug: K collapsed to 1 in all T1/T2 runs (invalidated)

Pre-run audit of group files (before re-running with ablations) found
`k_keep = min(K, global-min(negs))` collapsed to 1: a few groups carried 0–1
negatives (T1 min=0×20, T2 min=1×150), so ALL groups trained with ONE
negative — matched between T1/T2, but violating the preregistered K=4 budget
and weakening the sampling distinction (T2[:1] ≈ its top-scored pick of any
type). Fix: train() now keeps only groups with >= K negatives (K=4) and logs
drops; deterministic --run-id added for queued runs. The four recorded T1/T2
numbers (0.2457/0.1807 s42, 0.2439/0.1951 s123) are INVALIDATED as budget
artifacts; full re-run at true K=4 queued including T2-hard + A1–A3.

## D-019 — 2026-12-13 — t2-hard degenerates at K=4 (identical adapters = evidence)

Restricting quota picks to BM25 top-10 produced a byte-identical adapter to
unrestricted T2 (md5 equal; nDCG 0.161778 both). Cause: quota filling is
score-ordered within type AND all structured picks already occur inside the
top-10 — the first-4 slots coincide everywhere; only 5th+ slots differ, which
K=4 truncates away. Consequence: "structured-but-hard" as framed is NOT a
distinct condition at this budget; the ablations + K-dose-response carry the
mechanism story instead. t2-hard excluded from the leaderboard as degenerate.

## D-020 — 2026-12-13 — X1 negative transfer (incl. same-domain rest16)

Restaurant(MAMS)-trained T1 adapter, zero-shot: laptop 0.2563 vs base 0.3168;
rest16 0.3647 vs base 0.4260 (both −0.061). Negative transfer even within
domain — the LoRA drifts toward MAMS-specific constraint/difficulty
structure and degrades general representation. Reported as-is; strengthens
the "retriever specialization is brittle, reranking generalizes better" arc
(O3 needs no training at all and transfers for free).

## D-021 — 2026-12-13 — Queue resumed after CPU-hang fix

Non-adapter dense eval on B used SentenceTransformerEncoder default CPU and
hung ~50 min, blocking the sequential queue (GPU idle). Fix: auto-select cuda
when available; scripts/p2_resume.sh reruns the tail (transfer evals + 4B).
Also noted (parity caveat): base-B3 dense runs via sentence-transformers may
apply the Qwen prompt config in addition to our explicit prefix; T1/T2
adapter evals use our trainer-side prefix only. Same-pool comparisons are
unaffected (identical loaders within each pool).

## D-022 — 2026-12-13 — rest16 replication: direction REVERSES; RQ2 claim rescoped

Fixed r16 configs (v1 silently trained on MAMS — caught by identical-scores
smell test, configs corrected) ran the true matched replication (500 aligned
groups, K=4, seed 42, distinct adapter hashes verified). Result: rest16
in-domain T2 0.4040 > T1 0.3851 (+0.019) — opposite of MAMS (−0.080), though
both below the frozen base (0.4260), consistent with the brittleness finding.
RQ2 headline rescoped: "taxonomy-quota negatives substantially underperform on
MAMS; the effect does not replicate in direction on rest16 (small reversed
gap, single seed)". Honest framing: negative-sampling composition interacts
with corpus structure (rest16 taxonomy support is thinner — quotas relax to
topical more often), not a universal law.

## D-023 — 2026-12-13 — λ-curve completion supersedes CV claim

The 5-fold CV that "stably" selected λ=0.8 searched a grid truncated at 0.8.
The complete product-agg curve (0.0→1.0, measured from artifacts) rises
monotonically to the λ=1.0 boundary on the BM25 pool (0.1616→0.2679).
Canonical test numbers unaffected (per-pool dev-frozen). Report §5 corrected;
figure rebuilt from measured values only.

## D-024 — 2026-12-14 — Report audit: four corrections + template defect (paper/aspectir is authoritative)

Writing the ACL report (`paper/aspectir/`) recomputed every number from the per-query run files. `scripts/signature_slices.py` also rebuilt the benchmark from the public MAMS files; it matches the archived runs exactly (query ids and per-query BM25 nDCG). The audit found:

- **Held-out-signature slice was wrong.** The old §6.6 values did not average back to the full-test numbers. Recomputed: unseen (21 needs) BM25 .122, NLI-on-hybrid .224, T2R .189, frozen 4B .190. T2R − 4B is −0.001 unseen vs +0.053 seen (CI excludes 0). The NLI gain over its pool is +0.051 unseen vs +0.046 seen (n.s. on 21 needs). The claim "all systems collapse ≤0.05" is withdrawn.
- **T1 is not "top-scored, no quota".** `cmd_mine_negatives --style t1` fills a quota of 4 from the *topical* class only (no requested aspect annotated), with up to 2 fallback slots. T1 is renamed "topical negatives" and T2 "typed negatives". The mechanism "quotas pick easier negatives" is withdrawn. New evidence: T2 collapses Recall@100 to 0.508, below the frozen model's 0.638.
- **Template defect.** `render_template` (two_aspect_same, template_2) always says "Reviews praising both …", also for negative and neutral needs. 27/198 test queries (24 dev, 53 train) contradict their qrels, and the parser silently reads them as positive. All five primary comparisons hold on the 171 clean queries (paper Table 10). The code is NOT changed, because the frozen benchmark must keep matching the archived runs; the fix is future work and needs a re-run.
- **Smaller corrections.**
  - The old per-label opinion F1 values were dev numbers.
  - The rest16 reversal is n.s. (p = 0.18).
  - T1 vs frozen 0.6B is +0.020, n.s.
  - 98/99 test signatures occur in train (not "all").
  - References for MAMS, ANCE and InstructIR are corrected in `paper/aspectir/refs.bib`.

`docs/report.md` and the slides (`scripts/build_slides.py` → `Progress_Report_AspectIR_updated.pptx`) are updated to match.

## D-025 — 2026-12-14 — Public release: infrastructure identifiers redacted

The repository is published as a public GitHub repo. Internal infrastructure identifiers are replaced with placeholders in every tracked file: server host, remote-exec CLI and profile, shared-storage paths and user names, pip-mirror address, and teacher endpoint (`<gpu-server>`, `<remote-exec>`, `<remote-project-dir>`, `<internal-pip-mirror>`, `<llm-endpoint>`). D-001–D-004 and the D-016 area are edited for this reason only; no experimental fact changes. The real values stay on machine A in git-ignored files: `docs/private/remote.md`, `docs/private/connectivity-report.md` and `.env.remote`. `scripts/transfer.sh` reads `.env.remote`. The remote launch scripts now `cd` to the repository root relative to the script. The slide template `Report_3_final.pptx` (another project's report) is not tracked.

## D-026 — 2026-12-21 — Apache Solr demo and Solr-backed evaluation

The course final asks for a demo that fits course content, so the pipeline is served from Apache Solr 10.1.0 (standalone, core `reviews`; `demo/solr/`). Each MAMS dev and test sentence is indexed with its gold labels and 27 float fields holding the cached NLI entailment grid (`results/raw_metrics/runs/opinion/mams_acsa_{dev,test}_pairs_grid.json`); no model runs at query time. Three modes are compared: keyword AND (edismax, `mm=100%`), BM25 (`q.op=OR`), and BM25 + opinion re-rank with Solr's `rq={!rerank}` and a function query that multiplies the constraint fields (`reRankScale`/`reRankMainScale` = 0–1, weight λ/(1−λ), equivalent to `combine.fuse`). Protocol as in the paper: λ chosen on dev from {0, 0.1, …, 1} (dev nDCG@10 rises from 0.148 to 0.282; chosen λ = 1.0), test run once. Test nDCG@10: AND 0.000 (no result for any of the 198 queries), BM25 0.141, re-rank 0.298; re-rank − BM25 = +0.156 [0.103, 0.214] (paired bootstrap over 99 needs). Native `rq` and the fusion code return the same top 10 on 198/198 queries. Solr's BM25 (Lucene defaults, `text_en`) differs from the paper's `rank-bm25` run (0.167), so these are a separate measurement, recorded in `results/raw_metrics/runs/solr/solr_eval_test.json`. The parser is unchanged; its character-distance binding misreads e.g. "delicious food but terrible service" (documented in `demo/solr/README.md`).

## D-027 — 2026-12-22 — Fine-tuned NLI scorer: imported from machine B, re-verified on A

The NLI scorer (`cross-encoder/nli-deberta-v3-small`) was fine-tuned on machine B and the results came back in an export archive. That archive was made from an older copy of the repository (before D-024/D-025) and numbered its own decisions D-024–D-026; those are not copied. Only the code and run artifacts are taken, and every number below was re-checked here.

- **Training data** (`aspectir.opinion.finetune_data`): MAMS **train** split only (a hard guard refuses other splits). For every gold (sentence, aspect, polarity): each decl-v2 wording of that polarity is an *entailment* pair; the wordings of the two other polarities for the same aspect are *contradiction* pairs. Aspects without a gold label are never used (no absence assumed). 99,260 pairs (31,380 entailment, 67,880 contradiction) from 3,149 sentences; rebuilding them here gives exactly the count the run used.
- **Training** (`aspectir.opinion.finetune`): full fine-tune, 1 epoch, batch 64, lr 2e-5, linear warm-up 6%, max length 128, 5% of the pairs held out: 94,297 train / 4,963 held out, held-out accuracy 0.936 (`results/raw_metrics/runs_ft/nli_v1/`). The neutral head is never trained; the scorer reads only the entailment probability. The model weights stay on B; A has the cached score grids (`runs_ft/opinion_ft/`).
- **Over-confidence and fusion.** The fine-tuned scorer says "entailed" (> 0.5) for 35% of test grid cells against 9% zero-shot. `fuse`/`rerank_stage` gain `normalization = minmax | raw` (default unchanged; all earlier numbers are identical). On the hybrid pool, raw fusion with λ = 0.5 ranks by the opinion score with retrieval as tie-breaker, because RRF scores are below 0.033.
- **Test result (hybrid pool, single pass):** 0.4615 nDCG@10 against 0.2986 for the zero-shot scorer on the same pool: +0.163 [0.115, 0.214], Holm p < 0.001 in a three-comparison family added after the primary analysis (`paper/aspectir/generated/stats.json`). Against frozen Qwen3-Embedding-4B: +0.193 [0.140, 0.251].
- **Selection check (new, `scripts/eval_nli_ft.py`).** The archive records no dev sweep for the hybrid configuration, so the protocol was re-run where it can be reproduced end to end: on the BM25 pool, normalization × aggregation × λ chosen on dev (fine-tuned: min-max, mean, λ = 1; zero-shot: min-max, product, λ = 1), test run once: 0.414 against 0.286, +0.129 [0.076, 0.183]. On the hybrid **dev** pool (membership from the D-028 runs) at λ = 1: 0.460 against 0.266. So the gain does not depend on choices made on test.
- **Slices.** The gain holds on the 21 needs whose signatures never occur in dev (+0.146 [0.031, 0.274] over the zero-shot scorer on the hybrid pool) and on the 171 clean queries (+0.178 [0.128, 0.227]).
- **Diagnostics (BM25 pool, test).** Polarity mismatch@10 0.224 (BM25) → 0.149 (zero-shot) → 0.086 (fine-tuned); partial-constraint rate rises 0.227 → 0.286 → 0.369. The archived BM25 values reproduce exactly. Paired-flip accuracy is not recomputed: its item sampler was not archived.
- **Component F1 (test).** 0.214 zero-shot vs 0.326 fine-tuned at threshold 0.5; 0.397 at the dev-chosen threshold 0.95. The archive's "+86%" compared different thresholds and its "0.18B" size is wrong (0.14B); neither is used.
- **Caveat.** The scorer now learns from the same kind of MAMS gold labels that define relevance (disjoint sentences). It is in-domain supervision; transfer to the ACOS corpora is not tested.

## D-028 — 2026-12-22 — Fine-tuning the generic reranker does not fix it (dev only)

Question: is the generic Qwen3-Reranker bad here only because it is untrained? Qwen3-Reranker-0.6B was fine-tuned with LoRA (r32/α64, `aspectir.reranking.finetune_b5`) on the matched T1 groups (train split; same data as the retrievers), with two objectives, and evaluated on the hybrid dev pool (nDCG@10 of the pool itself: 0.227):

| Reranker | dev nDCG@10 |
|---|---|
| untrained | 0.214 |
| pointwise Yes/No cross-entropy | 0.194 |
| pairwise grouped softmax over Yes−No margins | 0.137 |

Both are worse than the untrained model, which is already below its pool. Pairwise training saturates the scores: 60% of all pairs score ≥ 0.99 and on 197 of 198 queries the whole top 10 is ≥ 0.999, so the order there rests on tiny differences. Pointwise training keeps scores spread (median top score 0.95) but ranks worse (`runs_ft/b5_ft/score_stats_dev.json`, derived from the run files by `scripts/derive_ft_artifacts.py`). Not run on test. Reading: one relevance judgment per (query, sentence) is the wrong shape for conjunctive aspect–polarity constraints at this data size; the per-constraint NLI check has that structure built in. The runs used a second GPU machine; its details stay out of the repository.

## D-029 — 2026-12-22 — Solr demo indexes both NLI scorers

The demo core now stores the fine-tuned grid as 27 more float fields (`nlift_<aspect>_<sentiment>`) next to the zero-shot ones, and the page shows four columns: keyword AND, BM25, BM25 + original NLI, BM25 + fine-tuned NLI. `evaluate` now chooses the aggregation (product, mean, min) as well as λ on dev, per scorer, and writes `results/raw_metrics/runs/solr/solr_eval_test_v2.json`; the D-026 file is kept. Dev chose mean and λ = 1 for both. Test nDCG@10: AND 0.000, BM25 0.141, original 0.301, fine-tuned 0.423; fine-tuned − original +0.122 [0.072, 0.174]. Native `rq` matches the fusion code on 198/198 queries for both scorers. `start_demo.ps1` upgrades an older core (adds the fields, re-indexes) on the next start; the page accepts `?q=` in its link.

## D-030 — 2026-12-22 — Fine-tuned NLI on the T1 pool, dev sweeps, paired flip and ACOS transfer

The gaps listed after D-027 are closed with run files from the working copy that ran the experiments. Its write-up is not copied; every number was recomputed here with `scripts/eval_ft_pools.py` from top-100 pools (`results/raw_metrics/runs_ft/pools/`) and cached score grids. This supersedes the D-027 statements that the hybrid configuration had no archived sweep, that paired flip could not be recomputed, and that transfer was untested.

- **Dev sweeps.** Normalization × aggregation × λ on dev picks raw/mean/λ = 0.5 on the hybrid pool (dev 0.4754) and raw/mean/λ = 0.8 on the T1 pool (dev 0.4702): exactly the settings of the archived test runs, which reproduce per query (0.4615 and 0.4955).
- **T1 pool (T2R-FT).** 0.4955: +0.185 [0.139, 0.234] over T2R, +0.034 [0.012, 0.058] over the hybrid pool (Holm p = 0.004; the NLI-FT family now has six comparisons). T1 seeds 123 and 456 with the same setting: 0.4943, 0.4907. **Dev prefers the hybrid pool**, so T2R-FT is reported as a test-set finding, not as the dev-selected system.
- **Paired flip.** The archived script defines the 180 items; it reproduces all five earlier systems exactly. Fine-tuned: 0.622 (hybrid), 0.667 (T1). The zero-shot scorer with the same raw/mean setting reaches 0.300 on the hybrid pool, so part of the rise is the setting.
- **Pair F1.** The 0.397 at threshold 0.95 is over the eight MAMS aspects (without the unused "drinks" label); a dev sweep over 0.30–0.95 picks 0.95.
- **ACOS transfer.** BM25 pool, settings chosen on MAMS dev, nothing tuned on ACOS. Zero-shot NLI: 0.461 against 0.175 (Restaurant), 0.320 against 0.211 (Laptop). Fine-tuned: 0.409 and 0.319, i.e. −0.052 [−0.109, 0.002] and −0.001 [−0.034, 0.037] against zero-shot. The extra gain is specific to MAMS.
- **Component reading.** Over all pairs the fine-tuned scorer's micro-F1 is below zero-shot on ACOS (0.196 vs 0.317; 0.124 vs 0.239). Most of that is neutral predictions and aspects ACOS never labels; on positive/negative pairs of labelled aspects it is 0.507 vs 0.401 and 0.281 vs 0.298.

## D-031 — Course report shortened (2026-12-24)

- The ACL-format report goes from 19 to 11 pages for the course. Statistics, ablations and the audit history are cut to what supports the main claims; the full account stays in `docs/report.md` and at commit 8a19cd7.
- System codes (O3, T2R, T1, T2, -FT) are replaced by plain names.
- Figure 2 now shows that both models can be fine-tuned and that constraint scores are combined by product or mean. The old figure showed only the zero-shot setting (product, min-max), not the best system (mean, no normalization).
- The Solr demo is an appendix with two screenshots.
- No result changed. All statistics scripts were re-run and reproduce the committed files; every table of the short report was checked against them.
