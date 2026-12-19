#!/usr/bin/env bash
# Linux equivalent of MuJoCo-Monitor.cmd: ask the running service to open the read-only viewer.
set -euo pipefail
PORT="${HACKFLOW_PORT:-8000}"
curl -fsS -X POST -H "X-Hackflow: desktop" "http://127.0.0.1:${PORT}/api/simulation/viewer"
echo
