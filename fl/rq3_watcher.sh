#!/bin/bash
# Same resilience pattern as phase3_watcher.sh: fully detached, ps -ef
# based liveness check (pgrep unavailable in this Git Bash), relaunches
# rq3_orchestrate.sh if it isn't running and the sweep isn't done.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ORCH_LOG="/tmp/fl_rq3_orchestrate.log"
WATCHER_LOG="/tmp/fl_rq3_watcher.log"
DONE_MARKER="RQ3 SWEEP COMPLETE"
CHECK_INTERVAL=300

log() { echo "$(date +'%Y-%m-%d %H:%M:%S') -- $1" >> "$WATCHER_LOG"; }

is_chain_running() {
  ps -ef 2>/dev/null | grep "rq3_orchestrate.sh" | grep -v grep >/dev/null 2>&1
}

is_done() {
  grep -q "$DONE_MARKER" "$ORCH_LOG" 2>/dev/null
}

launch_chain() {
  log "launching rq3_orchestrate.sh (fully detached: nohup + disown)"
  cd "$FL_DIR"
  nohup bash rq3_orchestrate.sh >> "$ORCH_LOG" 2>&1 &
  disown
  log "launched, pid=$!"
}

log "=== rq3_watcher started ==="

while true; do
  if is_done; then
    log "RQ3 sweep complete -- watcher exiting"
    break
  fi
  if ! is_chain_running; then
    log "orchestrator not running and sweep incomplete -- relaunching"
    launch_chain
  fi
  sleep "$CHECK_INTERVAL"
done
