#!/usr/bin/env bash
# Start/stop a local Flower deployment: 1 SuperLink + N SuperNodes on localhost,
# plus the live dashboard on http://127.0.0.1:8050. The SuperLink listens on 9093.
# Usage: ./local-grid.sh start [num-supernodes] | dashboard | stop
set -euo pipefail

cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
LOG_DIR=".flwr/logs"
NUM_NODES="${2:-2}"
SUPERLINK_PORT=9093
DASHBOARD_PORT=8050

require_free_port() {
  if ss -ltn "sport = :$1" | grep -q LISTEN; then
    echo "Port $1 is already in use; stop that process first (check: ss -ltnp | grep :$1)" >&2
    exit 1
  fi
}

start_dashboard() {
  if pgrep -f "[d]ashboard/server.py --port $DASHBOARD_PORT" > /dev/null; then
    echo "Dashboard already running on http://127.0.0.1:$DASHBOARD_PORT"
    return
  fi
  require_free_port "$DASHBOARD_PORT"
  mkdir -p "$LOG_DIR"
  python dashboard/server.py --port "$DASHBOARD_PORT" > "$LOG_DIR/dashboard.log" 2>&1 &
  echo "Dashboard on http://127.0.0.1:$DASHBOARD_PORT"
}

case "${1:-}" in
  dashboard)
    start_dashboard
    ;;
  start)
    require_free_port "$SUPERLINK_PORT"
    mkdir -p "$LOG_DIR"
    start_dashboard
    flower-superlink --insecure --port "$SUPERLINK_PORT" > "$LOG_DIR/superlink.log" 2>&1 &
    sleep 3
    for ((i = 0; i < NUM_NODES; i++)); do
      flower-supernode --insecure --superlink "127.0.0.1:$SUPERLINK_PORT" --port $((9094 + i)) \
        --node-config "partition-id=$i num-partitions=$NUM_NODES" \
        > "$LOG_DIR/supernode$i.log" 2>&1 &
    done
    echo "SuperLink on 127.0.0.1:$SUPERLINK_PORT with $NUM_NODES SuperNodes (logs in $LOG_DIR)"
    ;;
  stop)
    # [x] in each pattern keeps pkill from matching a shell whose command line quotes it.
    pkill -f "[f]lower-supernode --insecure --superlink 127.0.0.1:$SUPERLINK_PORT" || true
    pkill -f "[f]lower-superlink --insecure --port $SUPERLINK_PORT" || true
    pkill -f "[d]ashboard/server.py --port $DASHBOARD_PORT" || true
    echo "Stopped local deployment"
    ;;
  *)
    echo "Usage: $0 start [num-supernodes] | dashboard | stop" >&2
    exit 1
    ;;
esac
