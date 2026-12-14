#!/usr/bin/env bash
# File transfer between machine A and the GPU server B via the remote CLI's rsync.
# Machine-specific values come from the git-ignored .env.remote:
#   HC_BIN, HC_PROFILE, ASPECTIR_REMOTE_DIR
# IMPORTANT GOTCHA (verified the hard way): the remote side MUST carry the
# explicit "$HC_PROFILE:" prefix — a bare remote path silently copies LOCALLY
# while still printing "sync complete".
#
# Usage:
#   scripts/transfer.sh push  [src=dots]                  # A -> B (code|models|bundle)
#   scripts/transfer.sh pull  <remote-subpath> <local>    # B -> A (results)
set -euo pipefail
cd "$(dirname "$0")/.."

[[ -f .env.remote ]] && . ./.env.remote
: "${HC_BIN:?set HC_BIN in .env.remote}"
: "${HC_PROFILE:?set HC_PROFILE in .env.remote}"
: "${ASPECTIR_REMOTE_DIR:?set ASPECTIR_REMOTE_DIR in .env.remote}"
REMOTE_ROOT="${HC_PROFILE}:${ASPECTIR_REMOTE_DIR}"
HC="$HC_BIN"

cmd="${1:-}"; shift || true
case "$cmd" in
  push)
    what="${1:-.}"
    case "$what" in
      code|.)
        exec "$HC" rsync -a -s "$HC_PROFILE" \
          --exclude .venv --exclude .git --exclude data --exclude runs \
          --exclude models --exclude '*.tar.gz' --exclude __pycache__ \
          ./ "$REMOTE_ROOT/" ;;
      models)
        exec "$HC" rsync -a -s "$HC_PROFILE" --partial models/ "$REMOTE_ROOT/models/" ;;
      bundle)
        bundle="$(ls -t data/aspectir_dataset_*.tar.gz 2>/dev/null | head -1)"
        [[ -n "$bundle" ]] || { echo "no bundle in data/"; exit 1; }
        exec "$HC" rsync -a -s "$HC_PROFILE" --partial "$bundle" "$REMOTE_ROOT/data/" ;;
      *) exec "$HC" rsync -a -s "$HC_PROFILE" --partial "$what" "$REMOTE_ROOT/${what}" ;;
    esac ;;
  pull)
    remote="${1:?remote subpath under project root, e.g. results/exp1}"
    local_dest="${2:?local destination}"
    exec "$HC" rsync -a -s "$HC_PROFILE" --partial "$REMOTE_ROOT/$remote" "$local_dest" ;;
  *)
    echo "usage: transfer.sh push [code|models|bundle|PATH] | pull REMOTE LOCAL" >&2; exit 2 ;;
esac
