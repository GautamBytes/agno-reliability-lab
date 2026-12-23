#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv" NPM_CONFIG_CACHE="$PWD/.cache/npm"
uv sync --python 3.12 --locked --extra dev --inexact
(cd frontend && npm ci && npm run build)
