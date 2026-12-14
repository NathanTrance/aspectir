# Mandatory Architecture Update: Strict Offline Teacher–Student Separation

The machine hosting the NVIDIA A100 40 GB GPU cannot access the hosted DeepSeek API.

This is a permanent architectural constraint for the project, not a temporary connectivity problem. Design the entire research pipeline accordingly.

## Environment A — API-accessible data preparation machine

This environment has authorized access to `deepseek-ai/DeepSeek-V4-Flash-0731`, with a maximum API concurrency of one.

It is responsible for:

- Dataset acquisition and preprocessing.
- Natural-language query generation and paraphrasing.
- Synthetic counterfactual review generation.
- Aspect-sentiment-aware hard negative generation.
- Query constraint decomposition.
- Aspect, category, opinion and sentiment extraction.
- Synthetic data validation.
- Optional teacher relevance scoring for offline knowledge distillation.

All API-dependent operations must be completed and persisted independently of model training.

Use persistent request queues, caching, structured output validation, bounded retries, configurable batching and resumable execution.

## Environment B — GPU training server

Available hardware: one NVIDIA A100 40 GB GPU.

This environment must support fully offline execution.

It must perform:

- BM25, dense and hybrid retrieval.
- Qwen3-Embedding-0.6B and Qwen3-Embedding-4B inference.
- BF16 LoRA fine-tuning.
- Aspect-sentiment-aware contrastive learning.
- Annotation-based and embedding-based hard negative mining.
- Local NLI-based opinion mining.
- Qwen3-Reranker-4B inference.
- Constraint-aware reranking.
- Ablation studies.
- Cross-domain evaluation.
- Statistical analysis and result generation.

The GPU training environment must never require:

- DeepSeek API access.
- API credentials.
- Live teacher model inference.
- Remote query generation.
- External LLM-based training loss computation.
- External LLM-based evaluation.
- Simultaneous operation of Environment A.

## Artifact contract

Implement a versioned dataset export/import mechanism connecting the two environments exclusively through files.

The exported dataset must contain all required:

- Corpus documents.
- Dataset splits.
- Queries and structured query constraints.
- Human-annotation-derived relevance judgements.
- Real and synthetic hard negatives.
- Contrastive training examples.
- Precomputed teacher outputs.
- Opinion extraction results.
- Optional teacher relevance scores.
- Dataset statistics.
- Validation reports.
- Provenance metadata.
- File checksums.

Use JSONL, Parquet and TSV formats where appropriate.

Export a self-contained compressed dataset bundle with a versioned manifest and SHA-256 checksums.

Validate schema compatibility, file integrity, dataset completeness and train/test leakage upon import.

Never include API credentials, confidential information or internal API endpoint addresses in transferable artifacts.

## Training constraints

The training pipeline must consume immutable, precomputed data artifacts.

If teacher distillation is implemented, teacher scores must be precomputed before training. No training step may trigger an external API request.

Support real annotated negatives independently of synthetic data so that the core research remains executable even when API-generated artifacts are incomplete.

Use locally executable NLI models for the core opinion-aware reranking experiments.

Any additional API-generated opinion annotations must be prepared beforehand and evaluated as a separate teacher-assisted configuration.

## Offline enforcement

Support:

- ASPECTIR_OFFLINE=1
- HF_HUB_OFFLINE=1
- TRANSFORMERS_OFFLINE=1
- LLM_MODE=disabled
- Local model paths.
- Pre-downloaded model weights and tokenizers.
- Offline Python dependency installation where necessary.
- Resumable checkpoints.
- Locally stored experiment tracking.

The training environment must not silently fall back to remote APIs or remote model downloads.

Add automated tests that reject outbound network operations during offline training and evaluation.

Provide a CPU-compatible smoke test that verifies the complete data-import, retrieval, training and evaluation interfaces using test fixtures without network access.

## Deliverables

Create independent commands for:

1. API-assisted dataset preparation.
2. Dataset validation and export.
3. Offline dataset import and integrity verification.
4. Local baseline experiments.
5. Offline model training.
6. Offline evaluation and ablation studies.
7. Research result export.

Provide separate environment configurations and setup instructions for each machine.

Update PROJECT_SPEC.md, STATUS.md, the repository architecture and the implementation plan accordingly.

Preserve the original scientific objectives. The separation between API-assisted supervision and GPU training must not reduce the quality or scope of the core Information Retrieval and Opinion Mining research.

Continue implementing all independent components without waiting for server connectivity or API credentials.