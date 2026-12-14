# Journal — 2026-12-13

## Scope of the day

1. Connectivity verification (morning) — see `connectivity-report.md` below.
2. P0 implementation + P1 real-data kickoff (after "go" signal).

## Part 1 — connectivity (morning)

Verified: teacher API (DeepSeek-V4.1-Flash, 2.3 s RT), the dedicated GPU via
the remote-exec CLI, bidirectional checksummed transfer (~13 MB/s), pip mirror
on B (no public internet), local internet on A. Repo bootstrapped (gitignore
excludes `opencode.jsonc` — live keys inside), docs scaffolding, first commit.

## Part 2 — P0 build (afternoon)

- Full `src/aspectir` package written (schemas, adapters, benchmark, negatives,
  BM25, metrics, LLM queue/runner, bundles, CLI — 12 commands), 88 tests.
- Debugging round: lexicon path bug, pydantic `model_copy` nested-dict trap,
  `validate_assignment` recursion in model validator, conftest socket-guard
  arg positions, bundle inline-TSV JSON-encoding, `neutral`-has-no-opposite
  KeyError, plan_paraphrase_jobs paren typo, doctor torch-key crash.
- **Live teacher pilot** (concurrency 1, budget 5): 5/5 done, 10 validated
  items, budget pause at cap, idempotent reruns from SQLite cache.
- **Machine B proven**: full suite + offline smoke pass on the A100 server's
  CPU side, metrics identical to A.
- **Real data**: MAMS + ACOS snapshots downloaded & hash-pinned. Both adapter
  assumptions were WRONG in details (MAMS: no ids/terms, distinct
  staff/service, extra categories; ACOS: TSV not JSONL, token spans, int
  sentiment codes) — rewritten against verified formats, fixtures updated.
  Lexicon substring-containment removed ('fan' ⊂ 'FANCY_FEATURE' bug).
- **Real results (first actual experiment numbers of the project)**:
  - MAMS: BM25 test nDCG@10 0.1670 / dev 0.1616 / train 0.0699
  - rest16-ACOS: test 0.1750 / dev 0.2511; Laptop-ACOS: test 0.2112 / dev 0.2287
  - Negative mining distribution (MAMS train): 217 reversal / 256 partial /
    303 substitution / 304 annotation-missing / 318 topical; 2,235 known
    positives excluded from pools.
- Real bundle v1 (17 files) A→B round trip: checksums/qrels/leakage all green
  on import at B.
- Model prefetch: first attempt broken (hf `--exclude` multi-pattern gotcha),
  fixed + relaunched; all 6 models verified (~19 GB) in `models/`.
- **NLI discovery (D-012):** reviewer-meta hypotheses leak global sentiment
  ("negative opinion about food" entailed at 0.993 by "delicious food but
  terrible service"); declarative bank fixes it → decl-v2 frozen.
- **HEADLINE (first full experiment pair, dev-frozen, single test pass):**
  - Opinion-rerank dev sweep: λ 0→0.8 monotone 0.1616→0.2641 (product);
  - **TEST: BM25 0.1670 → O3 rerank 0.2872 (+72% nDCG@10)**, 0 parse failures;
  - NLI pair micro-F1: dev 0.2026 / test 0.2141 (explicit labels strong,
    neutral weak — per-label JSONs saved).
- **B5 generic reranker FAILS on this task (RQ1 evidence):** Qwen3-Reranker-
  0.6B on the hybrid pool dev nDCG@10 = 0.2139 — BELOW its own first stage
  (0.2272). Generic relevance判断 misses aspect-sentiment conjunctions; the
  16× smaller NLI opinion reranker reaches 0.2657 on the same pool. (4B check
  on GPU pending.)
- **P2 executed (machine B GPU 6):** pooling bug found/invalidated/fixed (D-015);
  matched T1/T2 v2 runs (2114 groups, 132-134 steps, 1.66 GB, ~14 min each);
  central comparison + full significance analysis done. **T2R test 0.3335.**
- **Seed-123 replication** launched in background at session end.

## Where the day ended

See `STATUS.md` for the final leaderboard + significance intervals. All nine
git commits map to verifiable artifacts; every number above points to a run
file on disk (A: `runs*/`, `runs_b/`; B: `<remote-project-dir>/runs/`).

## Measured numbers worth keeping

- Teacher latency ~2 s/request at concurrency 1 (pilot).
- BM25 numbers above are the working baseline to beat.
- Remote copy throughput ~13 MB/s → model transfer ≈ 25–30 min.

## Open questions / next session

- Model transfer to B once prefetch completes; torch cu12x pin verification.
- Real NLI opinion mining (CPU on B) + reranking; then 0.6B pilots.
- LLM paraphrase batch for dev needs only (small, budgeted) after review of
  pilot samples.


## Part 4 — solo session (queue drained end-to-end)

- **D-018 (audit catch):** all first T1/T2 runs trained at K=1 (global-min
  collapse) — invalidated, fixed (groups filtered to >=K), re-run under a
  stricter design: identical 1000-group positional masks across 6 styles,
  true K=4, 3 seeds for the central pair.
- **Canonical RQ2 verdict:** T1 0.2377±0.0039 vs T2 0.1572±0.0062;
  pooled 3-seed bootstrap +0.0805 [0.049, 0.116]. Ablations A1–A3
  (0.180/0.180/0.170) don't recover T1. t2-hard degenerate (D-019:
  byte-identical adapter — every structured pick already in BM25 top-10).
- **X1 transfer:** negative both off- and on-domain (D-020); 4B pair
  replicates T1>T2 and shows frozen 4B (0.2685) > T1-4B (0.2530) at this
  budget — specialization brittleness theme.
- **Matched T2R:** 0.3102 test (dev-selected λ.4), T2R−T1 +0.069 [.032,.108];
  **0.6B pipeline significantly beats frozen 4B** (+0.042 [.006,.080]).
- Ops: CPU-hang on B non-adapter dense eval found+killed (D-021, cuda
  auto-select fix); queue resumed, fully drained (22 tracked steps, 0
  failures after fix).
