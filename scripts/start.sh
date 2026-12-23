#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8741}"
HOST="${HOST:-127.0.0.1}"

export AGNO_TELEMETRY=false
export HF_HOME="${ROOT_DIR}/.cache/hf"
export HUGGINGFACE_HUB_CACHE="${ROOT_DIR}/.cache/hf/hub"
export UV_CACHE_DIR="${ROOT_DIR}/.cache/uv"

if [ ! -d "${ROOT_DIR}/frontend/dist" ]; then
  echo "Building frontend..."
  (cd "${ROOT_DIR}/frontend" && NPM_CONFIG_CACHE="${ROOT_DIR}/.cache/npm" npm run build)
fi

echo "Starting Agno Reliability Lab on http://${HOST}:${PORT}"
cd "${ROOT_DIR}"
exec "${ROOT_DIR}/.venv/bin/uvicorn" backend.api.main:app --host "${HOST}" --port "${PORT}"
