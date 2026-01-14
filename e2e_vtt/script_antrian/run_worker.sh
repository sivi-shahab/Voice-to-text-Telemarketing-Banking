#!/usr/bin/env bash
# run_worker.sh — kelola consumer_worker.py (start/stop/status/tail/restart) - ARSITEKTUR WEBHOOK
# Usage:
#   ./run_worker.sh start [N]
#   ./run_worker.sh stop
#   ./run_worker.sh restart [N]
#   ./run_worker.sh status
#   ./run_worker.sh tail [i]
#
# ENV opsional:
#   PYTHON_BIN=/path/ke/python
#   LOG_DIR=./logs
#   N=3
#   STT_URL=http://10.158.32.26:8000/api/v1/speech/stt/save
#   WEBHOOK_CALLBACK_URL=http://10.158.32.26:8000/speech/webhook/callback
#   PREFETCH=1

set -euo pipefail

# Selalu jalan dari folder skrip (agar .venv & ./logs konsisten)
cd "$(dirname "$0")"

CMD="${1:-start}"
N="${2:-${N:-3}}"

# --- Resolve python ---
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [[ -x "./.venv/bin/python" ]]; then
  PY="./.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

if [[ ! -f "consumer_worker.py" ]]; then
  echo "ERROR: consumer_worker.py tidak ditemukan di $(pwd)" >&2
  exit 1
fi

LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "$LOG_DIR"

# --- ENV penting untuk arsitektur webhook ---
export STT_URL="${STT_URL:-http://10.158.32.26:8000/api/v1/speech/stt/save}"
export WEBHOOK_CALLBACK_URL="${WEBHOOK_CALLBACK_URL:-http://10.158.32.26:8000/speech/webhook/callback}"
export PREFETCH="${PREFETCH:-1}"
export POST_CONNECT_TIMEOUT="${POST_CONNECT_TIMEOUT:-5}"
export POST_TIMEOUT_SECONDS="${POST_TIMEOUT_SECONDS:-120}"
export RETRY_MAX_ATTEMPTS="${RETRY_MAX_ATTEMPTS:-5}"
export RETRY_BASE_DELAY="${RETRY_BASE_DELAY:-10}"
export WAIT_FOR_STABLE_SECONDS="${WAIT_FOR_STABLE_SECONDS:-10}"
export MARKER_EXT="${MARKER_EXT:-.queued}"

pid_file() { echo "$LOG_DIR/worker_${1}.pid"; }
is_running() {
  local pid="$1"
  [[ -n "${pid:-}" && -d "/proc/$pid" ]]
}

start_workers() {
  echo "Memulai $N worker menggunakan: $PY"
  echo "STT_URL=$STT_URL"
  echo "WEBHOOK_CALLBACK_URL=$WEBHOOK_CALLBACK_URL"
  echo "PREFETCH=$PREFETCH POST_TIMEOUT=$POST_TIMEOUT_SECONDS CONNECT_TIMEOUT=$POST_CONNECT_TIMEOUT"

  for i in $(seq 1 "$N"); do
    local pf; pf="$(pid_file "$i")"
    if [[ -f "$pf" ]]; then
      pid="$(cat "$pf" || true)"
      if is_running "$pid"; then
        echo "  -> Worker $i sudah jalan (PID $pid). Skip."
        continue
      else
        rm -f "$pf"
      fi
    fi
    ts="$(date +%Y%m%d-%H%M%S)"
    log="$LOG_DIR/worker_${i}_${ts}.log"
    echo "  -> Start worker $i/$N, log: $log"
    {
      echo "[env] STT_URL=$STT_URL"
      echo "[env] WEBHOOK_CALLBACK_URL=$WEBHOOK_CALLBACK_URL"
      echo "[env] PREFETCH=$PREFETCH POST_TIMEOUT=$POST_TIMEOUT_SECONDS CONNECT_TIMEOUT=$POST_CONNECT_TIMEOUT"
    } >> "$log"
    nohup "$PY" "consumer_worker.py" >> "$log" 2>&1 &
    pid=$!
    echo "$pid" > "$pf"
  done
  echo "Selesai start."
}

stop_workers() {
  echo "Menghentikan semua worker..."
  shopt -s nullglob
  any=0
  for pf in "$LOG_DIR"/worker_*.pid; do
    any=1
    pid="$(cat "$pf" || true)"
    if is_running "$pid"; then
      echo "  -> Kill PID $pid"
      kill "$pid" || true
      # tunggu rapi 5s, lalu paksa
      for _ in {1..5}; do is_running "$pid" || break; sleep 1; done
      is_running "$pid" && kill -9 "$pid" || true
    fi
    rm -f "$pf"
  done
  if [[ "$any" == 0 ]]; then
    echo "  (Tidak ada PID file)"
  fi

  # Bersihkan proses nyasar (jaga-jaga)
  pgrep -a -f "python.*consumer_worker.py" >/dev/null 2>&1 && {
    echo "  -> Force kill stray consumer_worker.py"
    pkill -f "python.*consumer_worker.py" || true
  }

  echo "Selesai stop."
}

status_workers() {
  shopt -s nullglob
  found=0
  for pf in "$LOG_DIR"/worker_*.pid; do
    found=1
    idx="$(basename "$pf" | sed -E 's/worker_([0-9]+)\.pid/\1/')"
    pid="$(cat "$pf" || true)"
    if is_running "$pid"; then
      echo "Worker $idx: RUNNING (PID $pid)"
    else
      echo "Worker $idx: NOT RUNNING"
    fi
  done
  [[ $found -eq 0 ]] && echo "Belum ada worker yang berjalan."
}

tail_worker() {
  local idx="${1:-1}"
  f="$(ls -1t "$LOG_DIR"/worker_"$idx"_*.log 2>/dev/null | head -1 || true)"
  if [[ -z "${f:-}" ]]; then
    echo "Log untuk worker $idx tidak ditemukan."
    exit 1
  fi
  echo "Tailing: $f"
  tail -n 200 -F "$f"
}

case "$CMD" in
  start)   start_workers ;;
  stop)    stop_workers ;;
  restart) stop_workers; start_workers ;;
  status)  status_workers ;;
  tail)    tail_worker "${2:-1}" ;;
  *)
    echo "Usage: $0 {start [N]|stop|restart [N]|status|tail [i]}" >&2
    exit 1
    ;;
esac
