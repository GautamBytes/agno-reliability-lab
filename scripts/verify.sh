#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export AGNO_TELEMETRY=false
mkdir -p demo-proof/v4
AGNO_LAB_RUNTIME="$(mktemp -d "$PWD/demo-proof/v4/run-XXXXXX")"
export AGNO_LAB_RUNTIME
.venv/bin/python scripts/evidence_summary.py --check
.venv/bin/python -m pytest --disable-socket --allow-unix-socket -q tests data/fixtures
(cd frontend && npm run build)
export PORT="${VERIFY_PORT:-8782}" HOST=127.0.0.1
export LAB_URL="http://$HOST:$PORT"
./scripts/start.sh >demo-proof/v4/verify-server.log 2>&1 &
pid=$!
trap 'kill -15 "$pid" 2>/dev/null || true' EXIT
for i in {1..100}; do
  kill -0 "$pid" || { cat demo-proof/v4/verify-server.log; exit 1; }
  if grep -q "Uvicorn running" demo-proof/v4/verify-server.log; then break; fi
  sleep 0.2
done
grep -q "Uvicorn running" demo-proof/v4/verify-server.log
.venv/bin/python scripts/verify_portable_download.py
node scripts/playwright_audit.mjs | tee demo-proof/v4/ui.log
node scripts/blind_review_audit.mjs
