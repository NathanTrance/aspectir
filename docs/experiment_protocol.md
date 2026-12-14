# Experiment protocol (preregistered)

Written 2026-12-13, AFTER P1 baselines but BEFORE any fine-tuning (P2).
Metrics, configs and split rules below are frozen for all P2 training runs.
Late changes get a dated entry in `docs/decisions.md` — never silent edits.

## Data & splits

- MAMS-ACSA primary: official train/dev(=val)/test; official split files,
  sha256-pinned (`docs/data_card.md`). Benchmark = deterministic templates
  (template_v1, 2 variants/need), binary AND-qrels, whole-split ranking.
- dev = all model selection (λ, aggregators, thresholds, LoRA checkpoints by
  dev nDCG@10). test = ONE pass per frozen config. No test metric may inform
  any choice (deviations must be recorded as such).
- Restaurant-ACOS = secondary in-domain corpus; Laptop-ACOS = held-out
  transfer (no laptop labels for any restaurant-side decision).

## Metrics (frozen)

- Primary: nDCG@10 (binary qrels, log2 discount, doc_id tie-break).
- Secondary: Recall@100, P@10 (fixed denominator 10), MAP@100, MRR@10,
  polarity mismatch@10, paired-flip accuracy (both-strict = 1, ties = 0.5).
- Opinion mining: aspect-sentiment pair micro/macro F1 (+ implicit slice,
  coverage); parser exact set-match.
- Uncertainty: paired bootstrap over NEED groups, 2000 resamples, seed 42;
  paraphrases never treated as independent.
- Resource: peak VRAM, step time, wall clock per component.

## Experiment matrix & frozen settings

| ID | Method | Status 2026-12-13 |
|---|---|---|
| B1 | BM25 (k1=1.5 b=0.75, tokenizer alnum-v1) | ✅ test 0.1670 |
| B2 | MiniLM-L6-v2 dense | ✅ test 0.2117 |
| B3 | Qwen3-Embedding-0.6B dense (model-card instruction) | ✅ test 0.2215 (4B: GPU) |
| B4 | BM25 + Qwen3 RRF (k=60) | ✅ test 0.2516 |
| B5 | Qwen3-Reranker on B4 pool (top-100) | dev running (0.6B), 4B on GPU |
| O1 | global-sentiment NLI | planned |
| O2 | independent aspect+sentiment NLI | planned |
| O3 | joint NLI (dev-frozen λ, agg) | ✅ test 0.2986 (hybrid λ.5 product) |
| T1/T2 | conventional vs structured LoRA | P2 — settings below |

## P2 training settings (frozen before first LoRA run)

- Backbone: Qwen3-Embedding-0.6B (dev + ablations), 4B (main, matched T1/T2).
- LoRA r32 α64 dropout .05, attn+MLP projections (verified per model), BF16,
  max_len 256, microbatch 4 groups × grad-accum 8, LR 2e-5, 2 epochs,
  temperature 0.05, K=4 explicit negatives/group, grouped contrastive
  softmax (logsumexp-stable), gradient checkpointing.
- T1 negatives: BM25 top non-positives (no taxonomy quotas). T2: taxonomy
  quotas (1/type where available) + false-negative masking at need level.
- Identical positive groups, steps, optimizer, seeds (42 primary; 123/456 as
  feasibility allows) within each T1-vs-T2 comparison; single backbone per
  comparison; never compare across model sizes.
- Ablations (0.6B): A1 drop polarity-reversal quota, A2 drop partial quota,
  A3 drop substitution quota (eligibility permitting).
- Pilot: 20 steps 0.6B → loss/VRAM/step-time report before any long run; 4B
  pilot before 4B main. Checkpoint every N steps + epoch end, atomic markers,
  resume = verify config/data hashes.

## Reporting rules

- Every number cites a run artifact under `runs*/`. FROZEN configs in names.
- Null/negative results reported as first-class findings.
- Human review sheets for generated data live in `docs/review/`; no fabricated
  approvals.
