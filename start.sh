#!/usr/bin/env bash
# Bare-metal start (no Docker) - for Synology DSM via SSH / Task Scheduler
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
. .venv/bin/activate
pip install --quiet -r requirements.txt

PORT="${PORT:-1134}"
echo "Nano Video Gen listening on http://0.0.0.0:${PORT}"
exec python -m aivgen.server --port "$PORT"
