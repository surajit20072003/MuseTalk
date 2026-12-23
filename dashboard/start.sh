#!/usr/bin/env bash
# Start the MuseTalk dashboard (foreground). Settings and keys come from dashboard/.env.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONUNBUFFERED=1
echo "Starting MuseTalk dashboard on port ${MUSETALK_DASHBOARD_PORT:-7895}"
exec ./venv/bin/python dashboard/server.py
