#!/bin/bash
# Same resilience pattern as phase2_watcher.sh: fully detached, ps -ef
# based liveness check (pgrep unavailable in this Git Bash), relaunches
# phase3_orchestrate.sh if it isn't running and the chain isn't done.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ORCH_LOG="/tmp/fl_phase3_orchestrate.log"
WATCHER_LOG="/tmp/fl_phase3_watcher.log"
DONE_MARKER="PHASE 3 BASE RUN COMPLETE"
CHECK_INTERVAL=300

log() { echo "$(date +'%Y-%m-%d %H:%M:%S') -- $1" >> "$WATCHER_LOG"; }

is_chain_running() {
  ps -ef 2>/dev/null | grep "phase3_orchestrate.sh" | grep -v grep >/dev/null 2>&1
}

is_done() {
  grep -q "$DONE_MARKER" "$ORCH_LOG" 2>/dev/null
}

launch_chain() {
  log "launching phase3_orchestrate.sh (fully detached: nohup + disown)"
  cd "$FL_DIR"
  nohup bash phase3_orchestrate.sh >> "$ORCH_LOG" 2>&1 &
  disown
  log "launched, pid=$!"
}

log "=== phase3_watcher started ==="

while true; do
  if is_done; then
    log "phase 3 base run complete -- watcher exiting"
    break
  fi
  if ! is_chain_running; then
    log "orchestrator not running and chain incomplete -- relaunching"
    launch_chain
  fi
  sleep "$CHECK_INTERVAL"
done
