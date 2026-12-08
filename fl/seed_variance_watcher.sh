#!/bin/bash
# Same resilience pattern as phase2_watcher.sh: fully detached, relaunches
# seed_variance_orchestrate.sh if it isn't running and the chain isn't done.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ORCH_LOG="/tmp/fl_seed_variance_orchestrate.log"
WATCHER_LOG="/tmp/fl_seed_variance_watcher.log"
DONE_MARKER="ALL 12 SEED-VARIANCE RUNS"
CHECK_INTERVAL=300

log() { echo "$(date +'%Y-%m-%d %H:%M:%S') -- $1" >> "$WATCHER_LOG"; }

is_chain_running() {
  ps -ef 2>/dev/null | grep "seed_variance_orchestrate.sh" | grep -v grep >/dev/null 2>&1
}

is_done() {
  grep -q "$DONE_MARKER" "$ORCH_LOG" 2>/dev/null
}

launch_chain() {
  log "launching seed_variance_orchestrate.sh (fully detached: nohup + disown)"
  cd "$FL_DIR"
  nohup bash seed_variance_orchestrate.sh >> "$ORCH_LOG" 2>&1 &
  disown
  log "launched, pid=$!"
}

log "=== seed_variance_watcher started ==="

while true; do
  if is_done; then
    log "all 12 seed-variance runs complete -- watcher exiting"
    break
  fi
  if ! is_chain_running; then
    log "orchestrator not running and chain incomplete -- relaunching"
    launch_chain
  fi
  sleep "$CHECK_INTERVAL"
done
