#!/usr/bin/env bash
# P2 experiment queue — sequential on GPU 6 (machine B). Launched via nohup.
# Matched-budget series (D-018 compliant): 1000 identical groups-by-position,
# K=4 explicit negatives, seeds 42/123/456 for the central T1/T2 pair.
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

train_eval() {  # config run_id
  run .venv/bin/python -m aspectir train --config "$1" --run-id "$2"
  local adapter="runs/train/$2/adapter_latest"
  run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split dev  --model-dir $M --adapter "$adapter" --out "runs/eval_$2_dev"
  run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $M --adapter "$adapter" --out "runs/eval_$2_test"
}

# --- central comparison, matched, 3 seeds ---
train_eval configs/train_m_t1_s42.yaml  m_t1_s42
train_eval configs/train_m_t2_s42.yaml  m_t2_s42
train_eval configs/train_m_t1_s123.yaml m_t1_s123
train_eval configs/train_m_t2_s123.yaml m_t2_s123
train_eval configs/train_m_t1_s456.yaml m_t1_s456
train_eval configs/train_m_t2_s456.yaml m_t2_s456

# --- difficulty hypothesis + ablations (seed 42) ---
train_eval configs/train_m_t2_hard_s42.yaml m_t2_hard_s42
train_eval configs/train_m_a1_s42.yaml m_a1_s42
train_eval configs/train_m_a2_s42.yaml m_a2_s42
train_eval configs/train_m_a3_s42.yaml m_a3_s42

# --- zero-shot transfer with the best matched retriever (m_t1_s42 adapter) ---
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_laptop.yaml --split test --model-dir $M --out runs_transfer/base_laptop_test
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_laptop.yaml --split test --model-dir $M --adapter runs/train/m_t1_s42/adapter_latest --out runs_transfer/t1_laptop_test
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_rest16.yaml --split test --model-dir $M --adapter runs/train/m_t1_s42/adapter_latest --out runs_transfer/t1_rest16_test
run .venv/bin/python -m aspectir retrieve-dense --config configs/transfer_rest16.yaml --split test --model-dir $M --out runs_transfer/base_rest16_test

# --- 4B matched central pair (longest; runs last) ---
run .venv/bin/python -m aspectir train --config configs/train_4b_t1.yaml --run-id b4_t1_s42
run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $B4 --adapter runs/train/b4_t1_s42/adapter_latest --out runs/eval_b4_t1_test
run .venv/bin/python -m aspectir train --config configs/train_4b_t2.yaml --run-id b4_t2_s42
run .venv/bin/python -m aspectir retrieve-dense --config configs/baseline.yaml --split test --model-dir $B4 --adapter runs/train/b4_t2_s42/adapter_latest --out runs/eval_b4_t2_test

echo "=== QUEUE COMPLETE $(date -u) ===" >> "$LOG"
