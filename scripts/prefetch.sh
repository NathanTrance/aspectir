#!/usr/bin/env bash
# Prefetch model snapshots on MACHINE A (internet required — explicit opt-in).
# Downloads pinned revisions into ./models/ for later transfer to machine B.
# Usage: scripts/prefetch.sh            (interactive confirm)
#        PREFETCH_YES=1 scripts/prefetch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=(
  "Qwen/Qwen3-Embedding-0.6B"
  "Qwen/Qwen3-Embedding-4B"
  "Qwen/Qwen3-Reranker-0.6B"
  "Qwen/Qwen3-Reranker-4B"
  "sentence-transformers/all-MiniLM-L6-v2"
  "cross-encoder/nli-deberta-v3-small"
)

echo "This downloads ~20 GB into ./models/ from Hugging Face."
[[ "${PREFETCH_YES:-0}" == "1" ]] || read -r -p "Continue? [y/N] " ans
[[ "${PREFETCH_YES:-0}" == "1" || "${ans:-n}" == "y" ]] || exit 1

mkdir -p models
for repo in "${MODELS[@]}"; do
  name="${repo//\//__}"
  if [[ -d "models/$name" && -f "models/$name/.download_complete" ]]; then
    echo "skip $repo (already complete)"; continue
  fi
  echo "== $repo"
  # NOTE: --exclude takes ONE pattern per flag (hf CLI 2.x); extra globs on a
  # single flag get parsed as positional filenames and silently break the
  # download (learned the hard way: empty dirs + onnx junk).
  hf download "$repo" \
    --local-dir "models/$name" \
    --exclude "*.pth" \
    --exclude "original/*" \
    --exclude "*.onnx" \
    --exclude "*.msgpack" \
    --exclude "*.h5" \
    --exclude "*.gguf" \
    || { echo "FAILED $repo — record and continue"; continue; }
  : > "models/$name/.download_complete"
  sha256sum "models/$name"/*.json "models/$name"/*.txt 2>/dev/null | tail -n +1 > "models/$name/.checksums.txt" || true
done
echo "done. Transfer with: scripts/transfer.sh push models"
