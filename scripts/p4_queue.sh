#!/usr/bin/env bash
# Evaluation-upgrade queue: rest16 replication, convergence runs, B5-4B.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=6 ASPECTIR_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LLM_MODE=disabled
LOG=logs/p4_queue.log
M=models/Qwen__Qwen3-Embedding-0.6B
run() { echo "=== $(date -u +%H:%M:%S) START $*" >> "$LOG"; "$@" >> "$LOG" 2>&1
        echo "=== $(date -u +%H:%M:%S) EXITCODE_$? :: $*" >> "$LOG"; }

# A. rest16 in-domain replication (matched 500-group masks; PEFT protocol both arms)
run .venv/bin/python -m aspectir train --config configs/train_r16_t1.yaml --run-id r16_t1_s42
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_rest16.yaml --split test --model-dir $M --adapter runs/train/r16_t1_s42/adapter_latest --out runs/eval_r16_t1_test
run .venv/bin/python -m aspectir train --config configs/train_r16_t2.yaml --run-id r16_t2_s42
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_rest16.yaml --split test --model-dir $M --adapter runs/train/r16_t2_s42/adapter_latest --out runs/eval_r16_t2_test

# C. B5 with the 4B reranker (identical hybrid pools; no tuned hyperparameters)
run .venv/bin/python -m aspectir rerank-qwen --config configs/baseline.yaml --split dev  --run runs/hybrid-Qwen__Qwen3-Embedding-0.6B/dev/run.trec  --model-dir models/Qwen__Qwen3-Reranker-4B --top-k 100 --device cuda --batch-size 16
run .venv/bin/python -m aspectir rerank-qwen --config configs/baseline.yaml --split test --run runs/hybrid-Qwen__Qwen3-Embedding-0.6B/test/run.trec --model-dir models/Qwen__Qwen3-Reranker-4B --top-k 100 --device cuda --batch-size 16

# D. convergence: epochs 2 -> 8 on the canonical matched masks
run .venv/bin/python -m aspectir train --config configs/train_m_t1_conv.yaml --run-id m_t1_conv
run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $M --adapter runs/train/m_t1_conv/adapter_latest --out runs/eval_m_t1_conv_test
run .venv/bin/python -m aspectir train --config configs/train_m_t2_conv.yaml --run-id m_t2_conv
run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $M --adapter runs/train/m_t2_conv/adapter_latest --out runs/eval_m_t2_conv_test

echo "=== P4 QUEUE COMPLETE $(date -u) ===" >> "$LOG"
