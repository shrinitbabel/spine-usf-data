#!/usr/bin/env bash
# Bind to the port Render assigns (falls back to 10000 locally) and log progress so a
# stalled startup is visible in the Render logs.
PORT="${PORT:-10000}"
echo "start.sh: launching uvicorn on 0.0.0.0:${PORT} (python $(python --version 2>&1))"
exec uvicorn app:app --host 0.0.0.0 --port "${PORT}"
