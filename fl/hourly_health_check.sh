#!/bin/bash
# Hourly health check for the seed-variance chain -- built after a real incident (2026-10-10):
# the training process stayed alive but genuinely hung (GPU 0% for 6+ hours, zero new log
# output) while the orchestrator AND watcher bash processes both silently vanished, so nothing
# auto-recovered. The existing watcher only detects "orchestrator process died"; it never
# detects "job process alive but stuck." This script closes that specific gap.
#
# Each hour: find the currently-active job's log, check it actually wrote something new in the
# last hour. If not, corroborate with GPU util (two readings, a few seconds apart) before acting
# -- a single 0% reading can just be a sampling gap between client steps, not a real hang.
# If both say stalled: kill the stuck process (+ any orphaned multiprocessing.spawn workers,
# same lesson as the Model 2 incident), and make sure the watcher/orchestrator are themselves
# still alive -- if THEY also died (today's actual failure), relaunch the whole watcher.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
LOGDIR="$FL_DIR/seed_variance_logs"
LOG="/tmp/fl_hourly_health_check.log"
ORCH_LOG="/tmp/fl_seed_variance_orchestrate.log"
DONE_MARKER="ALL 12 SEED-VARIANCE RUNS"
STALE_SECONDS=1500  # 25 min -- generously above the ~20min/round max observed so far

log() { echo "$(date +'%Y-%m-%d %H:%M:%S') -- $1" | tee -a "$LOG"; }

find_active_log() {
  # Most recently modified seed_variance_logs/*.log that has no "complete in" marker yet.
  local best="" best_mtime=0
  for f in "$LOGDIR"/*.log; do
    [ -f "$f" ] || continue
    if grep -q "complete in" "$f" 2>/dev/null; then continue; fi
    local mtime
    mtime=$(stat -c '%Y' "$f" 2>/dev/null) || continue
    if [ "$mtime" -gt "$best_mtime" ]; then best_mtime=$mtime; best=$f; fi
  done
  echo "$best"
}

gpu_util() {
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null
}

kill_stuck_job_and_orphans() {
  local pyproc
  pyproc=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | Where-Object { \$_.CommandLine -match 'run_experiment.py|run_phase3.py' } | Select-Object -ExpandProperty ProcessId" 2>/dev/null)
  if [ -n "$pyproc" ]; then
    for p in $pyproc; do
      log "Killing stuck training process PID $p"
      powershell -NoProfile -Command "Stop-Process -Id $p -Force -ErrorAction SilentlyContinue" 2>/dev/null
    done
  fi
  sleep 2
  local orphans
  orphans=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | Where-Object { \$_.CommandLine -match 'multiprocessing.spawn' } | Select-Object -ExpandProperty ProcessId" 2>/dev/null)
  if [ -n "$orphans" ]; then
    local n
    n=$(echo "$orphans" | wc -l)
    log "Killing $n orphaned DataLoader worker process(es)"
    for p in $orphans; do
      powershell -NoProfile -Command "Stop-Process -Id $p -Force -ErrorAction SilentlyContinue" 2>/dev/null
    done
  fi
}

ensure_watcher_alive() {
  if ! ps -ef 2>/dev/null | grep "seed_variance_watcher.sh" | grep -v grep >/dev/null 2>&1; then
    log "WATCHER ITSELF IS GONE (same failure mode as the 2026-10-10 incident) -- relaunching from scratch."
    cd "$FL_DIR"
    nohup bash seed_variance_watcher.sh >> /tmp/fl_seed_variance_watcher_relaunch.log 2>&1 &
    disown
    log "Relaunched seed_variance_watcher.sh, pid=$!"
  fi
}

ensure_post_chain_pipeline_alive() {
  # Real incident 2026-10-10: this one died silently (its own wait loop logged nothing, so the
  # death was invisible until a manual check found it) while the training chain kept running
  # fine -- without it, a finished chain would just sit there with nothing scoring/aggregating
  # it. Checked here too now, not just the training supervisors.
  if grep -q "$DONE_MARKER" "$ORCH_LOG" 2>/dev/null; then
    return  # chain's done -- post_chain_pipeline should have moved past waiting by now, not our job to babysit its later steps here
  fi
  if ! ps -ef 2>/dev/null | grep "post_chain_pipeline.sh" | grep -v grep >/dev/null 2>&1; then
    log "POST_CHAIN_PIPELINE IS GONE -- relaunching (it's idempotent-safe to restart, it just re-polls for the done marker)."
    cd "$(dirname "$FL_DIR")"
    nohup bash post_chain_pipeline.sh >> /tmp/fl_post_chain_pipeline_relaunch.log 2>&1 &
    disown
    log "Relaunched post_chain_pipeline.sh, pid=$!"
  fi
}

log "=== hourly_health_check started ==="

while true; do
  if grep -q "$DONE_MARKER" "$ORCH_LOG" 2>/dev/null; then
    log "Chain complete -- health check exiting."
    break
  fi

  active_log=$(find_active_log)
  if [ -z "$active_log" ]; then
    log "No active (incomplete) job log found -- either between jobs or something's wrong. Checking watcher."
    ensure_watcher_alive
    ensure_post_chain_pipeline_alive
    sleep 3600
    continue
  fi

  now=$(date +%s)
  mtime=$(stat -c '%Y' "$active_log" 2>/dev/null || echo "$now")
  age=$((now - mtime))
  job_name=$(basename "$active_log" .log)

  if [ "$age" -lt "$STALE_SECONDS" ]; then
    log "OK: $job_name log updated ${age}s ago (< ${STALE_SECONDS}s threshold). Healthy."
    ensure_watcher_alive
    ensure_post_chain_pipeline_alive
    sleep 3600
    continue
  fi

  # Log looks stale -- corroborate with GPU util before acting (avoid a false alarm from a
  # single slow round or a brief sampling gap).
  util1=$(gpu_util)
  sleep 10
  util2=$(gpu_util)
  log "WARNING: $job_name log stale for ${age}s. GPU util readings: ${util1}%, ${util2}%."

  if [ "$util1" = "0" ] && [ "$util2" = "0" ]; then
    log "STALL CONFIRMED: $job_name log stale AND GPU idle on both readings. Recovering."
    kill_stuck_job_and_orphans
    ensure_watcher_alive
    ensure_post_chain_pipeline_alive
    log "Recovery action taken -- the orchestrator's own run_with_retry should pick this up and resume from the last checkpoint within ~90s."
  else
    log "GPU shows real activity despite stale log (one of the readings was non-zero) -- likely mid-round, not actually stuck. No action taken, will recheck in an hour."
  fi

  sleep 3600
done

log "=== hourly_health_check COMPLETE ==="
