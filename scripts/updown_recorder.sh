#!/usr/bin/env bash
# Supervisor for the read-only Polymarket BTC Up/Down recorder (restarts on crash). Start with:
#   setsid nohup scripts/updown_recorder.sh >/dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs data/updown/rec
echo $$ > data/updown/rec/supervisor.pid
while true; do
  .venv/bin/python -m markov_floor.updown.recorder >> logs/updown_recorder.log 2>&1
  echo "$(date -u +%FT%TZ) recorder exited with $?, restarting in 5s" >> logs/updown_recorder.log
  sleep 5
done
