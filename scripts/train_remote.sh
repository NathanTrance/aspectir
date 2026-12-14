#!/usr/bin/env bash
# Launch a long training job on MACHINE B inside a persistent session.
# Cluster access rules (learned the hard way):
#   - launch via `setsid nohup` with a literal-path log file (no $VAR in redirect)
#   - long writes prefer /dev/shm, snapshot to shared storage periodically
#   - always pin CUDA_VISIBLE_DEVICES=6 and check nvidia-smi first
#   - cold `import torch` can take ~1 min — allow generous timeouts
set -euo pipefail

RUN_ID="${RUN_ID:?set RUN_ID}"
CFG="${CFG:?set CFG to a configs/*.yaml path}"
: "${SEED:=42}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/${RUN_ID}.log"

cd "$ROOT"
mkdir -p logs runs
echo "== gpu state =="; nvidia-smi | sed -n '1,12p'
echo "== launching $RUN_ID (cfg=$CFG seed=$SEED) -> $LOG"

setsid nohup bash -c "
  cd '$ROOT'
  . .venv/bin/activate
  export CUDA_VISIBLE_DEVICES=6 ASPECTIR_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LLM_MODE=disabled
  python -m aspectir train --config $CFG --resume auto --seed $SEED
" > "$LOG" 2>&1 < /dev/null &

echo "launched (pid $!). tail with:  tail -f $LOG"
