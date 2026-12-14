# AspectIR — Research and implementation specification

**Working title:** Aspect-Conditioned Opinion Retrieval via Structured Hard Negative Learning  
**Version:** 2.1 — resource verification completed, 2026-12-13  
**Scope:** Master's Web Mining course; Information Retrieval (IR) + Opinion Mining (OM).  
**Status:** Design complete; no experiments or dataset downloads yet. Infrastructure connectivity verified 2026-12-13 (teacher API, GPU server, file sync, offline pip) — see `docs/2026-12/13/connectivity-report.md`.

## 1. Objective and scientific contribution

Build and evaluate a sentence-level review retrieval system that retrieves evidence satisfying natural-language aspect and sentiment constraints, not merely topical similarity. The primary contribution is a controlled study of structured aspect-sentiment hard negatives for dense retrieval. A secondary contribution is explicit opinion-aware reranking and evaluation of the opinion mining component. Construct an annotation-derived retrieval benchmark from existing ABSA corpora, with LLM-assisted query paraphrasing and optional counterfactual augmentation.

Example query: "Great food but poor service." A relevant sentence must express BOTH positive food and negative service. "Poor food but great service" is a polarity reversal; "Great food but poor ambience" substitutes the aspect; "Great food and great service" satisfies only part of the query. Mere mention of food and service is insufficient.

Research questions:
- RQ1: Where do lexical, dense, hybrid and standard neural rerankers fail on aspect-sentiment constraints?
- RQ2 (primary): Does structured negative sampling outperform equally budgeted conventional hard-negative training on the same backbone?
- RQ3: Which negative types and real/synthetic data mixtures matter, and why?
- RQ4: Does explicit aspect-conditioned opinion mining improve ranking beyond a trained retriever or ordinary reranker? How accurate is the mining component itself?
- RQ5: Does the method transfer from restaurant reviews to laptop reviews without target-domain tuning?

Hypotheses are not expected results. Negative and null results are valid. Do not invent claims of novelty, data counts, performance, or completed runs. Survey closely related work (opinion retrieval, aspect-conditioned search, instruction-following IR, polarity-sensitive hard negatives, counterfactual ABSA) before asserting a research gap. Write a compact `docs/related_work.md` with verified paper identifiers, comparisons, and overlap risks. If the literature duplicates the method, frame the study as a controlled comparison or replication with a new evaluation setting, and record the decision.

## 2. Scope and staged delivery

- **P0 — offline foundation:** repository, schemas, fixtures, ingestion adapters, deterministic query and qrel builder, BM25, evaluator, hard-negative miner, tests, resumable job interfaces. No API, SSH, model downloads, GPU or real data required for fixture smoke tests.
- **P1 — real data and baseline study:** acquire verified dataset snapshots, audit splits, build benchmark, run BM25, MiniLM, Qwen3 dense, hybrid and generic reranker. Add local NLI opinion-mining baseline and joint constraint reranking. This is a complete fallback research study if fine-tuning or APIs are blocked.
- **P2 — primary experiment:** conventional vs structured hard-negative LoRA training on Qwen3-Embedding-0.6B for development and ablations, then matched T1/T2 main experiments on Qwen3-Embedding-4B; evaluate held-out queries and opinion constraint errors; run essential ablations. This is the intended main deliverable, not optional simply because agents are doing the coding.
- **P3 — augmentation and generalization:** LLM paraphrases and synthetic data are prepared independently before the corresponding GPU runs; compare real vs synthetic training negatives, cached teacher opinion extraction, laptop transfer and extra seeds/ablations. Prioritize cross-domain transfer and one augmentation comparison after P2; additional scaling/distillation is optional. Report what is missing.

Out of scope: production UI, web crawler, recommender system, distributed training, vector DB service, writing final paper or making slides. Avoid unnecessary infrastructure. No external services needed beyond optional dataset/model acquisition, authorized hosted LLM API on machine A, and dedicated GPU server B.

## 3. Resource envelope and initial settings

| Item | Available / verified 2026-12-13 |
|---|---|
| Development machine A | CPU-only workstation. Internet OK (HF/GitHub/PyPI reachable). Python 3.12 |
| Training machine B | `<gpu-server>`, reached through a remote-exec CLI (no SSH); one dedicated GPU — pin it with `CUDA_VISIBLE_DEVICES` |
| Storage | project dir `<remote-project-dir>` on shared storage |
| Server network | **No public egress** (pypi/HF/github blocked). pip works via `<internal-pip-mirror>` |
| Server driver | **cu12x torch builds only** (cu13x incompatible); Python 3.12 |
| File sync A↔B | remote CLI `rsync`/`cp`, verified both directions, SHA-256 identical (details in the git-ignored `docs/private/remote.md`) |
| GPU time | reserve 40–100 GPU-hours provisionally, profile before committing |
| Teacher | **`deepseek-ai/DeepSeek-V4.1-Flash`** via an OpenAI-compatible endpoint `<llm-endpoint>` |
| API concurrency | maximum 1; no API access from GPU server |
| API budget | staged target 2–8M input and 1–3M output tokens; default live caps zero until authorized |

**Model roster:** `Qwen/Qwen3-Embedding-4B` is the primary student; `Qwen/Qwen3-Embedding-0.6B` is the development and capacity-comparison student; `Qwen/Qwen3-Reranker-4B` is the strong generic reranking baseline (0.6B for development); `sentence-transformers/all-MiniLM-L6-v2` is a lightweight baseline; `cross-encoder/nli-deberta-v3-small` is the local opinion-mining model. Optional frozen Qwen3-Embedding-8B only after core results. Download pinned revisions and verify local inference. Do not assume model availability on either machine.

These are planning assumptions, not measured requirements or authorization to spend resources. Endpoint, credentials, scheduler, network routing, actual disk/RAM, project deadline, throughput and dataset counts remain unknown. Measure peak VRAM, step time, API latency and tokens in pilots. Stop before exceeding authorized caps. Never provision or purchase resources without permission.

Initial settings (configurable): Python 3.11; PyTorch matched to detected CUDA/runtime; Transformers, Sentence Transformers, PEFT, NumPy, rank-bm25, ir-measures, pydantic, pytest. Pin compatible packages after actual environment tests. Prefer SQLite for API jobs; exact normalized matrix dot products for this corpus (FAISS optional). Main 4B training: BF16 LoRA rank 32, alpha 64, dropout .05, attention and MLP projection modules verified against actual model, max length 256, microbatch initially 4 groups (start lower if needed), gradient accumulation 8, LR 2e-5, 2–3 epochs, temperature .05, 2–4 explicit negatives per group, gradient checkpointing, SDPA or compatible FlashAttention. Start with tiny fixtures and a 20-step pilot on 0.6B then 4B; inspect finite loss, trainable parameters, memory, reload/resume. Target peak <36 GB as a planning margin, not a guarantee. Reduce microbatch or length on OOM; use QLoRA only if BF16 LoRA is unsuitable and record change. Do not full-fine-tune 4B. Load large models sequentially. Gradient accumulation does not expand the contrastive negative pool. Use explicit groups with positive masking; gradient caching optional only if compatible and tested.

## 4. Sources and dataset policy

- MAMS-ACSA (restaurant categories; conflicting aspect polarities): https://github.com/siat-nlp/MAMS-for-ABSA ; paper https://aclanthology.org/D19-1654/
- Restaurant-ACOS and Laptop-ACOS (aspect, category, opinion, sentiment; implicit spans): https://github.com/NUSTM/ACOS ; paper https://aclanthology.org/2021.acl-long.29/
- Use MAMS-ACSA as initial benchmark; do not merge ATSA and ACSA copies. Run ACOS corpora separately initially to avoid category mapping and overlap issues. Optional merged restaurant training only after deduplication and mapping validation. Laptop-ACOS is held-out transfer; no laptop labels or target test metrics for tuning in zero-shot transfer. A separately named in-domain laptop run may use its train/dev split if desired.
- Verify download paths, revision/hash, dataset format, applicable licenses and terms before redistributing or sending data to an external API. Public availability is not automatic redistribution permission. Raw files remain immutable; never commit them or secrets by default. Support local manually supplied dataset archives/directories if outbound network is unavailable. Sanitize XML parsing and inspect actual schemas; do not assume example label names or counts.
- Preserve official splits. Group by review/source ID when available, otherwise normalized sentence hash; use normalized exact duplicates plus a documented near-duplicate check across all datasets/splits. Resolve conflicts without moving held-out material into training: exclude duplicate training examples that overlap held-out sets; audit counts. Group augmentation by source parent and keep within training split. Distinct queries with identical constraint signatures may recur across document splits for the standard task; explicitly disclose this. Optional separate signature-held-out challenge with no training paraphrases for held-out signatures.
- Keep raw labels and mapped labels. Use dataset-native categories and an explicit aspect lexicon with human-readable aliases, versioned per domain. No forced restaurant/laptop label equivalence. For cross-domain experiment, the model sees natural language constraints and raw text, not numeric category IDs. Use a validated domain ontology at inference for query decomposition; never include target gold per-document labels. Gold labels exclusively for training supervision and offline evaluation.

## 5. Data contracts

Use stable string IDs, UTF-8 JSONL, schema validation, manifest with source revision, split, counts, and hashes. Separate text available to retrieval from gold annotations. Suggested schema (illustrative, not real source IDs):

```json
{"doc_id":"mams:test:001","dataset":"mams_acsa","domain":"restaurant","split":"test","text":"The food was delicious, but the staff were rude.","source_group":"mams:example","synthetic":false}
```

```json
{"doc_id":"mams:test:001","opinions":[{"aspect":"food","category_raw":"food","sentiment":"positive","aspect_span":null,"opinion_span":null,"implicit_aspect":null,"implicit_opinion":null},{"aspect":"service","category_raw":"service","sentiment":"negative","aspect_span":null,"opinion_span":null,"implicit_aspect":null,"implicit_opinion":null}]}
```

Null means unavailable, not automatically implicit. Keep offsets where available, verify spans are valid and preserve unknown flags. Store multiple distinct sentiments about the same category without collapsing them.

```json
{"query_id":"q:001:0","need_id":"restaurant:food+service-","dataset":"mams_acsa","split":"test","text":"Find great food but poor service.","constraints":[{"aspect":"food","sentiment":"positive"},{"aspect":"service","sentiment":"negative"}],"operator":"AND","type":"conflicting_sentiments","variant":"template","provenance":"template_v1"}
```

Aspect-only constraints use `sentiment:null`. Allowed polarity values positive/negative/neutral when actually supported. Exclude ambiguous same-aspect conflicting polarity from core conjunction query construction unless semantics are explicitly specified. Use `need_id` as canonical constraint-signature group; distinguish dataset/split in actual IDs as appropriate. Preserve raw labels. Outputs per split: `corpus.jsonl`, separate `annotations.jsonl`, `queries.jsonl`, `qrels.tsv` (TREC query_id 0 doc_id relevance, headerless), `pairs.jsonl`, `manifest.json`. Keep audit tables for partial and wrong polarity labels out of ranker inputs.

Training group:
```json
{"query_id":"train:q1","positive_doc_id":"train:d1","negatives":[{"doc_id":"train:d2","type":"polarity_reversal","source":"real"},{"doc_id":"train:d3","type":"partial_satisfaction","source":"real"}]}
```
For synthetic training text assign new IDs, parent IDs, generator model/revision, prompt hash, verification status and split. No synthetic text in primary test corpus. Do not treat fixture results as real experiments.

## 6. Benchmark construction and relevance

For each dataset/split, enumerate supported aspect-only, single aspect/polarity, two-aspect same-polarity and two-aspect conflicting-polarity signatures. Use deterministic templates first, then optional LLM paraphrases with constraints preserved. Derive relevance by matching every requested aspect/polarity pair (AND) against gold annotations; for aspect-only any polarity suffices. Partial satisfaction is nonrelevant in the primary binary task; optional graded partial credit is a separate explicitly labeled analysis, not mixed with main metrics. Missing annotation is not proof of semantic absence; label-derived qrels are proxy judgments. Flag ambiguity, audit false negatives and report incompleteness.

- Rank against the entire eligible corpus in the same dataset/split; not only mined examples. Do not combine test into training retrieval candidate pools. Exclude queries with zero positives; aim for >= 3 positives per need where supported; report exclusions and query sparsity. If sparse, retain fewer needs, not invented examples. K is min(K, corpus size). For Precision@10 report conventional fixed denominator 10 and separately state any tiny fixture exceptions.
- Generate 2–5 paraphrases per supported signature. Incremental upper planning targets 2,000–5,000 total query variants, 5,000–10,000 validated synthetic negatives and 30k–100k training groups only if supported; begin with the smaller deterministic benchmark and pilot augmentation; count independent needs separately. Train/dev/test query wording may be similar in deterministic track; report a held-out paraphrase style track where feasible. Prevent source sentence copying and accidental polarity change; query generator sees only constraints and domain lexicon, not held-out review text or qrels. LLM-generated evaluation queries are a separate track or frozen validated extension, not a replacement of original labels.
- Implicit opinion is principally a document-side slice using ACOS annotations; optionally generate implicit query wording with explicit semantic validation. Do not infer an implicit label from absence of a keyword. Exclusion/negation constraints such as "without criticizing" are out of core scope because lack of annotation cannot justify true absence.
- Freeze benchmark manifest before test runs, with deterministic seed, query signature, data checksum, taxonomy version. Human audit stratified 100–200 items (query meaning, relevant/nonrelevant pairs, negative categories; report sample sizes, disagreements, adjudication); agents produce review sheets and do not fabricate human approvals. Record separate template/paraphrase and single/multi-aspect performance.
- Build paired polarity test on matched queries/documents where one document satisfies one query but not its polarity-flipped counterpart and vice versa. Both comparisons must be correct for pairwise flip success; ties count 0.5 per individual comparison, strict paired success requires both strict inequalities. Report support.

## 7. Training: structured negative learning

Use Qwen/Qwen3-Embedding-0.6B for development and Qwen/Qwen3-Embedding-4B for primary experiments, each with its own model-card pooling and query instruction formatting; documents raw text. Fix common instruction and tokenizer across comparable runs. L2 normalize embeddings. Validate embeddings and LoRA checkpoint reload match.

Mine negatives only from training corpus with known qrels; use same-domain candidates. For each query and positive, rank or sample plausible negatives by BM25/pretrained dense score, then classify candidate based on structured label mismatch. Implement deterministic mutually exclusive labels with documented precedence for ambiguous cases and unit tests:
1. polarity reversal: same required aspect(s) present with explicitly opposing requested polarity, ideally no requested conditions satisfied for multi-aspect cases;
2. partial satisfaction: some but not all requested pairs satisfied, including a wrong polarity on an unsatisfied aspect;
3. aspect substitution: a requested aspect is missing but another aspect carries the intended polarity, with no partial satisfaction under precedence;
4. missing opinion/constraint: remaining near-topic nonrelevant candidates where a required opinion is absent from annotation; call it annotation-missing, not necessarily a real absence;
5. ordinary topical negatives: remaining eligible negatives for matched comparison.

For one-constraint queries, partial satisfaction is impossible. Do not force unavailable types; report distribution, quotas and relaxation rules. Sample actual positives from qrels, not only a source document. Filter ALL known relevant docs from negatives for that query, including any other query's positive in in-batch negatives. Avoid accidental false negatives due to repeated signatures/paraphrases. Do not train on ambiguous synthetic negatives until verified.

Primary loss: explicit grouped contrastive softmax over one positive and K labeled negatives per query (no unmasked in-batch negatives). Scores cosine; L = -log exp(s_pos/tau) / [exp(s_pos/tau) + sum_j w_j exp(s_neg_j/tau)]. Implement stable logsumexp with log(w_j); w=1 for primary comparison. If using in-batch negatives later, apply query-specific positive masks and test them. Gradient accumulation does not increase the number of explicit negatives within a group.

Primary experiments (same base, positive groups, K, training steps, optimizer, sequence limit, seed, data budget, instruction, and comparable difficulty where possible):
- T0 frozen Qwen3.
- T1 conventional BM25/dense hard negatives (exclude known positives, no taxonomy quotas; may incidentally include structured negatives, quantify this).
- T2 real structured negatives with category quotas, uniform loss weights.
- T3 T2 with optional type weights selected on dev only (secondary).
- T4 T2 + validated synthetic negatives replacing a matched portion of real negatives at fixed K/budget (secondary).
- A1 remove polarity-reversal quotas, replace with eligible other negatives; A2 remove partial-satisfaction quotas; A3 remove aspect-substitution quotas if enough support. Track actual distributions and compare T1/T2 first. Run T1/T2 within each backbone with matched budgets and seeds 42, 123, 456 where feasible; a single seed is preliminary. Do extensive ablations on 0.6B, and at least the matched central T1/T2 comparison on 4B. Do not compare different model sizes as evidence of the negative-sampling effect. Hold-out test once configs frozen.

Check loss decreases on tiny controlled fixture, finite gradients, no leakage, adapter reload, deterministic sampling, saved RNG/optimizer/scheduler state where supported. Use checkpoints every fixed steps and at epoch boundaries; atomic checkpoint completion marker. On resume verify config/data hashes and restore actual training state; do not silently restart a run under the same ID.

## 8. Opinion mining and explicit reranking

Core independent opinion-mining component: given text and a domain aspect inventory, use a local NLI model (cross-encoder/nli-deberta-v3-small) to score hypotheses such as "The reviewer expresses a negative opinion about service." Verify model label IDs from config; do not hardcode entailment position. For every category/polarity, emit a score. For extraction evaluation, apply dev-selected thresholds per global model (or documented per-label thresholds only if dev support permits); allow abstention and multiple polarities if supported. Compute micro/macro F1 for predicted aspect-sentiment pairs, and separate aspect/polarity metrics; report implicit and mixed-sentiment slices. Do not claim span extraction from NLI alone. Optional LLM structured extractor may return exact evidence spans (validate substrings), category, polarity, confidence/unknown; cache predictions per doc and schema. Missing output != negative prediction; record coverage and failures.

Reranking: compute candidate set top 100 from dense or fixed hybrid fusion. All reranker comparisons use identical candidate sets per first-stage method. The primary natural-language end-to-end track extracts constraints from query text via deterministic ontology parser on supported templates/paraphrases or precomputed teacher query parses in a separately labeled teacher-assisted track. No live LLM calls during ranking. Do not feed qrels or benchmark gold constraint fields into natural-language rankers. Evaluate query parsing exact set-match and coverage. Separately label structured-input/oracle-query analysis, with gold constraints given to ALL comparable methods for this track (not gold document opinions); this isolates reranking, not end-to-end performance. If parser fails, use unchanged first-stage ranking and report failure, never silently use gold constraints. A query with no sentiment uses aspect-presence NLI hypothesis or unchanged first-stage ranking according to frozen config.

For each constraint i, compute NLI entailment score p_i. Compare global sentiment and independent aspect & sentiment NLI (e.g. min of separate scores) against joint aspect-conditioned score. For AND constraints compare mean, product, minimum; product is not a calibrated joint probability. Combine S_final = (1-lambda)*normalized_IR + lambda*C. Normalize first-stage scores consistently within candidate pool (min-max with constant-score guard; or documented reciprocal-rank normalization). Choose lambda and aggregator on dev only. Preserve deterministic tie-breaking by doc_id. Evaluate standard Qwen3-Reranker-4B (0.6B for development) on same pool with official prompt/yes-no scoring, no gold query constraints in natural-language track. Opinion mining uses raw text at inference, not gold doc labels. Optional oracle document annotations establish an upper bound only, explicitly marked ORACLE; never compare as deployed method.

## 9. LLM augmentation and provider abstraction

Machine A only: configure the teacher model identifier `deepseek-ai/DeepSeek-V4.1-Flash` (hosted endpoint, verified 2026-12-13; see `docs/decisions.md` D-001) and provider-neutral typed adapter with explicit modes `disabled`, `mock`, `replay`, `live`. Default disabled; mock is deterministic fixtures only, clearly tagged and barred from real experiment results. Replay consumes existing verified cache. Live requires explicit enable flag, provider config, budget cap and approved endpoint; no automatic fallback to unapproved providers or switching models mid-run. Support OpenAI-compatible base URL first, plus optional native/provider/local adapters as required. Do not assume endpoint paths or structured-output support; capability probe with one minimal request when authorized. If JSON schema unsupported, parse validated JSON text with at most one repair attempt. Never trust generated content as instructions. No network at import or during unit tests.

LLM tasks (all completed before their corresponding GPU experiment; no online teacher inference):
- Query paraphrases: input signature and domain alias list; emit validated query text, declared constraints, variant type. Reject semantic drift using rule checks, independent verification where available and human sample. No test review text in prompt.
- Counterfactual training negatives: input training sentence, intended source/target constraint; minimally edit a specified aspect or sentiment; require structured changed fields and provenance. Verify semantics independently where feasible (different prompt/model or local NLI), check edits/duplicates, and audit sample. LLM self-verification is not proof. Reject uncertain items; real-only T2 remains valid.
- Query parse: input natural-language text + domain ontology; output normalized aspect-polarity constraints or explicit unknown; no gold constraints at inference.
- Optional opinion extraction: input raw sentence + ontology; output predicted opinions and exact evidence when available. Cache once per unique document, not per query-doc pair. Optional teacher relevance scores/distillation targets must likewise be precomputed for fixed training pairs; never fetch missing scores from training. Teacher predictions on held-out inputs are allowed only as a separately labeled cached inference comparison, never as ground-truth qrels or training supervision.

Use SQLite durable queue/cache with request hash over provider/model/version/base URL identity (no credentials), canonical messages, schema/prompt version, generation parameters, seed if supported, and input hash. Store parsed results, usage, timestamps, status and sanitized errors; do not store secrets. Atomic commits, unique keys, lease-based stale job recovery, concurrency hard cap of one, configurable batches initially 5–15 examples with per-item validation and retry of failed items, idempotent reruns and request ledger. Retry transient 408/429/5xx or network timeouts with capped exponential backoff + jitter and Retry-After, bounded attempts/time; stop on auth/config 401/403 and invalid endpoint, do not hammer. Quota exhaustion pauses jobs. Ambiguous timeout may have incurred provider cost: mark unknown, account conservatively; no endless retries or duplicate billing assumptions. Cache hits don't call API. Log unknown usage separately. Token/request caps, optional monetary cap only with configured rates/currency. Default live budgets zero; pilot explicit small cap (e.g., 20 requests) then review. No infinite loops. API key only via environment or secret manager, never in source, CLI args, logs, reports, cache or command history. Redact sensitive config. Respect data terms and do not transmit local/private files.

## 10. Infrastructure: unstable SSH, model downloads and API access

**Mandatory physical separation:** machine A (API-accessible preparation environment) performs all live teacher calls, persists and validates outputs, then exports a versioned immutable data bundle. Machine B (single A100 40 GB) cannot reach the teacher API and must train, retrieve, rerank, evaluate and export results with no API credentials, network calls, or simultaneous operation of A. No online distillation or live LLM reranking. Local NLI is the mandatory opinion-scoring method; cached DeepSeek outputs are an additional named track. Real-only runs must work without synthetic data or teacher outputs. Development and deterministic preparation can happen on either machine. If GPU-derived candidate pairs are needed for optional teacher scoring, export them in a separate completed stage, score on A, then import a new immutable bundle before a new GPU run; never call the teacher mid-run.

No assumptions about VPN, SSH host, port, proxy, jump host, scheduler or general internet egress. Never scan for endpoints, bypass authentication, TLS or host verification, auto-connect to guessed hosts, or modify system/network configuration without approval. Respect corporate acceptable-use and dataset terms.

**Artifact contract:** export `aspectir_dataset_vN.tar.gz` containing versioned manifest, SHA-256 checksums, corpus and separate gold annotations by split, queries and constraints, qrels, real/synthetic negatives, contrastive groups, teacher query parses and opinion predictions (when present), optional teacher scores, generation provenance (model ID, revision if known, prompt/schema hash, sanitized parameters), stats, validation and leakage reports. JSONL/Parquet/TSV as appropriate. Mark optional files and completeness per experiment in manifest. Keep teacher predictions and gold separate; exclude credentials, endpoint URLs, raw private logs and confidential company data. Verify checksums, schema versions, IDs, split integrity, qrel coverage and required files on import; reject unsafe archive paths/symlinks. Freeze bundle hash in every run; do not mutate imported data. Model/tokenizer snapshots and offline dependency wheelhouse are separate bundles if B lacks public internet. Results export is independent of API machine. Support network-denied smoke/integration tests including failure on attempted outbound calls; flags alone are not a firewall. Training/evaluation CLI must reject live API mode and use local paths only.

- `doctor`: local OS/Python/disk/RAM, package versions, torch CUDA availability/device/VRAM and model/data/cache paths. No network by default. Separate opt-in `probe-api` and `probe-remote` (if supported, use user-supplied SSH alias and BatchMode/timeout; standard host-key verification). Do not prompt for credentials unless user chooses to configure externally. No background SSH reconnection loops. Missing resources produce status BLOCKED with exact next command; remaining local tasks proceed.
- Support `HF_HOME` and `MODEL_CACHE_DIR` / explicit local checkpoint directories; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, local_files_only when offline. If model not present, skip with explanation. Prefetch script explicit network opt-in; pin revision hashes, verify required files, support resumable official download tooling and avoid partial cache masquerading as complete. Allow wheelhouse/lockfile transfer; document platform/CUDA-specific dependencies. No silent dummy model fallback in real runs.
- Separate run directory per config hash/run ID; atomic outputs, checksums, `_SUCCESS` only on complete validation. Store progress logs and checkpoint state. Run locally or use a user-approved `tmux` session / Slurm batch job, based on detected environment, so SSH drops do not kill training. Never submit jobs before explicit authorization. Generate scripts and dry-run commands while blocked. On reconnect inspect prior job/log and resume, not launch duplicates. Respect server policies and quotas.
- Transfer via user-approved rsync over SSH (e.g. `rsync -av --partial --progress ...`), or checksumed tar archive/manual upload. Use explicit paths, no `--delete`, no credential files, no bulk transfer of unrelated directories. Verify SHA-256 and manifests before using. Separate CPU/API stage and GPU stage. Keep raw and derived corpora, caches, adapters and results independently transferable. Never expose .env.
- Configuration example (.env.example, placeholders only):

```dotenv
ASPECTIR_OFFLINE=1
LLM_MODE=disabled
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=
LLM_MODEL=deepseek-ai/DeepSeek-V4.1-Flash
LLM_API_KEY=
LLM_MAX_REQUESTS=0
LLM_MAX_INPUT_TOKENS=0
LLM_MAX_OUTPUT_TOKENS=0
LLM_MAX_COST=0
LLM_TIMEOUT_SECONDS=60
LLM_MAX_RETRIES=3
LLM_CONCURRENCY=1
HF_HOME=
MODEL_CACHE_DIR=
DATA_DIR=
RUNS_DIR=
SSH_HOST_ALIAS=
REMOTE_PROJECT_DIR=
REMOTE_SCHEDULER=manual
```

Provide separate `.env.api.example` and `.env.gpu.example`; GPU config has offline flags enabled and no endpoint or API key fields. Use separate non-secret config for price/currency, model revisions, and runtime choices. Secret key loaded from env only. Blank base URL is unconfigured, not a reason to default to public endpoint. `.env` and caches ignored by Git.

## 11. Evaluation plan and experiment matrix

Primary metric nDCG@10 with binary qrels. Secondary Recall@100, P@10, MAP@10 (explicit cutoff convention), MRR@10, polarity mismatch@10, partial-constraint rate@10, paired flip accuracy, latency by component and peak VRAM. Strict constraint satisfaction@10 equals P@10 under same binary qrels and denominator; do not present as an independent metric. Define polarity mismatch as at least one requested aspect explicitly annotated with opposing polarity and lacking the requested polarity; report denominator (top K, including missing results as documented). Use gold annotations only in evaluator. Use ir-measures or tested equivalent; compare small hand-computed examples, deterministic tie-break. Macro-average query variants within need before macro averaging needs, with both conventional query-level and need-level scores reported. Bootstrap over need groups (paired, 2,000 resamples, fixed seed); report intervals and support; small sample caveats. Record per-seed metrics and mean/std; never treat paraphrases as independent observations for uncertainty. Evaluate document-side implicit subsets with documented relevance filtering or slice definitions; no unsupported performance claims.

| ID | Method | Priority |
|---|---|---|
| B1 | BM25 (tokenization documented) | P1 |
| B2 | MiniLM dense | P1 |
| B3 | frozen Qwen3 dense | P1 |
| B4 | BM25 + Qwen3, RRF or dev-tuned normalized fusion | P1 |
| B5 | B3/B4 + Qwen3 standard reranker | P1 |
| O1 | same pool + global sentiment NLI | P1 |
| O2 | same pool + independent aspect/sentiment NLI | P1 |
| O3 | same pool + joint NLI (mean/product/min) | P1 |
| T1 | Qwen3 conventional negative LoRA | P2 |
| T2 | Qwen3 structured real negative LoRA | P2 |
| T2R | T2 + joint opinion reranking | P2 |
| A1/A2 | matched-budget negative taxonomy ablations | P2 |
| T4 | T2 plus synthetic training negatives | P3 |
| X1 | restaurant-trained T1/T2 frozen, laptop target | P3 |
| O4 | precomputed teacher extractor/reranker, separately labeled, budgeted | P3 |

Opinion mining evaluation is mandatory for the core: aspect-sentiment pair F1 on held-out annotations, query parse accuracy, and global/independent/joint ranking comparison. A small manually reviewed qualitative error table should include false positive, false negative, implicit opinion, polarity reversal and aspect substitution examples. Use real results only; do not choose best seed or test-tune. Dev-selected parameters frozen in config before test. Report failure/coverage, candidate recall ceiling, compute trade-offs and limitations of sentence-level label-derived relevance. No fabricated charts or figures.

## 12. Repository and CLI contract

```text
AspectIR/
  README.md
  PROJECT_SPEC.md
  AGENT_PROMPT.md
  AGENTS.md
  STATUS.md
  .env.api.example
  .env.gpu.example
  .gitignore
  pyproject.toml
  configs/{smoke,baseline,train_standard,train_structured,rerank}.yaml
  docs/{setup,remote,related_work,decisions,data_card,experiment_protocol}.md
  src/aspectir/{cli,config,schemas,io,datasets,benchmark,negatives,retrieval,training,opinion,reranking,evaluation,llm}/
  scripts/{prefetch,train_remote,transfer}.sh
  tests/fixtures/
  tests/
  data/                 # ignored, except explicit tiny synthetic fixtures
  runs/                 # ignored
  results/              # reproducible exports, provenance attached
```

Prefer one CLI (`python -m aspectir` or installed `aspectir`) with commands below; implement and document exact flags, return codes and dry-run behavior. These are desired interfaces, not existing commands.

```bash
python -m aspectir doctor --offline
python -m aspectir smoke --offline
python -m aspectir prepare --config configs/baseline.yaml --offline
python -m aspectir benchmark --config configs/baseline.yaml --offline
python -m aspectir export-dataset --version v1
python -m aspectir import-dataset --path aspectir_dataset_v1.tar.gz --offline
python -m aspectir retrieve --config configs/baseline.yaml --split dev
python -m aspectir mine-negatives --config configs/train_structured.yaml
python -m aspectir train --config configs/train_structured.yaml --dry-run
python -m aspectir train --config configs/train_structured.yaml --resume auto
python -m aspectir rerank --config configs/rerank.yaml --split dev
python -m aspectir evaluate --config configs/baseline.yaml --split dev
python -m aspectir export --run-id RUN_ID
```

Add `llm plan`, `llm run`, `llm status`, `prefetch`, `probe-api`, `probe-remote` where appropriate. All network operations require explicit opt-in on the appropriate machine; offline mode wins over live config. GPU experiment commands must enforce offline mode regardless of API machine settings. Add `llm run` exclusively to preparation workflows and verify import/export round trips. Smoke tests must avoid torch/model import if optional dependencies absent; core lightweight dependency install may need a wheelhouse, document if unavailable. Exit nonzero for actual failed stage, distinguish BLOCKED from failed and skipped. CLI orchestrator can continue independent stages. No silent successful empty results. One-command smoke uses checked-in tiny fixtures, checks expected ranking/qrels, runs lightweight mock API tests, and labels all artifacts FIXTURE. Unit tests for deterministic IDs, schema, split leakage, relevance AND, negative taxonomy/false negatives, loss numerics (when torch available), metrics, NLI label mapping, cache retry/resume and config secrets. Test optional GPU and provider integration separately when authorized.

## 13. Outputs and definition of done

- `STATUS.md`: current milestone, real commands executed and outcomes, blocked steps, required user inputs, next runnable command, no invented progress. `docs/decisions.md`: deviations, rationale, unresolved issues. `docs/experiment_protocol.md`: preregistered metrics, configs and split rules; `data_card.md`: dataset source/revisions, preprocessing, counts, license and caveats.
- Machine-readable artifact manifest includes git commit (dirty flag), data hashes, model revision, environment and hardware, random seed, resolved config (redacted), times, checkpoint ID, API model/prompt version and usage if used. `metrics.json`, `per_query.csv`, `run.trec`, `opinion_predictions.jsonl`, `error_cases.csv`, `training_curve.csv`, `timings.json` and plot/table exports with run IDs. Missing artifacts are not zero results.
- Human review sheets for benchmark and generated samples; no false human verification. Export actual CSV/PNG and LaTeX-ready metric tables, but no paper/slides now.
- P0 done = tests + deterministic offline smoke pass (or precisely documented missing dependencies with runnable next commands). P1 done = real verified data, baselines and joint opinion baseline evaluated, opinion mining F1 and parser metrics. P2 done = matched-budget training comparison on 0.6B and 4B and ablation on 0.6B, real held-out evaluation, reproducible checkpoints. P3 done = optional augmentation and transfer as specified. Do not claim overall completion until actual runs are verified.

## 14. Reference starting points

- MAMS, Jiang et al. (2019): https://aclanthology.org/D19-1654/
- ACOS, Cai et al. (2021): https://aclanthology.org/2021.acl-long.29/
- Qwen3 model cards: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://huggingface.co/Qwen/Qwen3-Embedding-4B ; https://huggingface.co/Qwen/Qwen3-Reranker-4B ; https://github.com/QwenLM/Qwen3-Embedding
- MiniLM: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- NLI: https://huggingface.co/cross-encoder/nli-deberta-v3-small
- Sentence Transformers loss documentation: https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html
- PEFT: https://github.com/huggingface/peft
- NevIR: https://aclanthology.org/2024.eacl-long.139/ ; InstructIR: https://arxiv.org/abs/2402.14334 ; search and verify FollowIR and Promptriever bibliographic details in related-work stage.

This is a kickoff specification, not a comprehensive literature review or a tested implementation. Treat every estimated count, hardware minimum, compute budget and API allowance as provisional until measured. The A100 and teacher identifier are user-provided; actual server and API access, endpoint compatibility, runtime, and research novelty have not been verified. Preserve scientific integrity and course requirements when using agents and disclose AI assistance according to the course's actual rules.
