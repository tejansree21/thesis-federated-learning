#!/bin/bash
# Same resilience pattern as brain_biomedclip/chain_watcher.sh: fully
# detached (launched with nohup+disown) so it survives this session's
# shell being torn down, and relaunches phase2_orchestrate.sh if it isn't
# running and the chain isn't done yet. Uses ps -ef (not pgrep -- not
# available in this Git Bash install).
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ORCH_LOG="/tmp/fl_phase2_orchestrate.log"
WATCHER_LOG="/tmp/fl_phase2_watcher.log"
DONE_MARKER="ALL 4 FL MECHANISMS TRAINED -- PHASE 2 BASE RUN COMPLETE"
CHECK_INTERVAL=300

log() { echo "$(date +'%Y-%m-%d %H:%M:%S') -- $1" >> "$WATCHER_LOG"; }

is_chain_running() {
  ps -ef 2>/dev/null | grep "phase2_orchestrate.sh" | grep -v grep >/dev/null 2>&1
}

is_done() {
  grep -q "$DONE_MARKER" "$ORCH_LOG" 2>/dev/null
}

launch_chain() {
  log "launching phase2_orchestrate.sh (fully detached: nohup + disown)"
  cd "$FL_DIR"
  nohup bash phase2_orchestrate.sh >> "$ORCH_LOG" 2>&1 &
  disown
  log "launched, pid=$!"
}

log "=== phase2_watcher started ==="

while true; do
  if is_done; then
    log "phase 2 base run complete -- watcher exiting"
    break
  fi
  if ! is_chain_running; then
    log "orchestrator not running and chain incomplete -- relaunching"
    launch_chain
  fi
  sleep "$CHECK_INTERVAL"
done
