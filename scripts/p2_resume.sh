#!/usr/bin/env bash
# Resume tail of p2_queue.sh after the CPU-hang fix: transfer evals + 4B pair.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=6 ASPECTIR_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LLM_MODE=disabled
LOG=logs/p2_queue.log
M=models/Qwen__Qwen3-Embedding-0.6B
B4=models/Qwen__Qwen3-Embedding-4B

run() {
  echo "=== $(date -u +%H:%M:%S) START $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1
  echo "=== $(date -u +%H:%M:%S) EXITCODE_$? :: $*" >> "$LOG"
}

run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_laptop.yaml --split test --model-dir $M --out runs_transfer/base_laptop_test
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_laptop.yaml --split test --model-dir $M --adapter runs/train/m_t1_s42/adapter_latest --out runs_transfer/t1_laptop_test
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_rest16.yaml --split test --model-dir $M --adapter runs/train/m_t1_s42/adapter_latest --out runs_transfer/t1_rest16_test
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_rest16.yaml --split test --model-dir $M --out runs_transfer/base_rest16_test

run .venv/bin/python -m aspectir train --config configs/train_4b_t1.yaml --run-id b4_t1_s42
run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $B4 --adapter runs/train/b4_t1_s42/adapter_latest --out runs/eval_b4_t1_test
run .venv/bin/python -m aspectir train --config configs/train_4b_t2.yaml --run-id b4_t2_s42
run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $B4 --adapter runs/train/b4_t2_s42/adapter_latest --out runs/eval_b4_t2_test

echo "=== QUEUE COMPLETE $(date -u) ===" >> "$LOG"
