#!/bin/bash
# Real Phase 2 runs: 4 FL mechanisms x 15 rounds each, sequential (single-
# tenant GPU). Each run_experiment.py call checkpoints every round and
# resumes automatically if restarted (see run_experiment.py's resume_path
# logic), so a retry here picks up from the last completed round instead of
# starting over -- same discipline as Phase 0b's overnight_orchestrate2.sh.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ROUNDS=15

run_with_retry() {
  local mechanism="$1" logfile="$2" max_retries=5 attempt=1
  while [ $attempt -le $max_retries ]; do
    if grep -q "^=== $mechanism complete" "$logfile" 2>/dev/null; then
      echo "$mechanism already complete (found on a prior run)."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- starting $mechanism (attempt $attempt/$max_retries)"
    python3 -u run_experiment.py --mechanism "$mechanism" --rounds $ROUNDS >> "$logfile" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if grep -q "^=== $mechanism complete" "$logfile" 2>/dev/null; then
        wait $pid 2>/dev/null
        echo "$(date +%H:%M:%S) -- $mechanism completed."
        return 0
      fi
    done
    if grep -q "^=== $mechanism complete" "$logfile" 2>/dev/null; then
      echo "$(date +%H:%M:%S) -- $mechanism completed."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- $mechanism died without completing (attempt $attempt) -- retrying, will resume from its own last checkpointed round"
    attempt=$((attempt + 1))
  done
  echo "$(date +%H:%M:%S) -- $mechanism failed after $max_retries attempts -- needs manual review"
  return 1
}

cd "$FL_DIR"
echo "=== [1/4] FedAvg ==="
run_with_retry fedavg /tmp/fl_fedavg.log

echo "=== [2/4] FedProx ==="
run_with_retry fedprox /tmp/fl_fedprox.log

echo "=== [3/4] SCAFFOLD ==="
run_with_retry scaffold /tmp/fl_scaffold.log

echo "=== [4/4] FedPer ==="
run_with_retry fedper /tmp/fl_fedper.log

echo "=== ALL 4 FL MECHANISMS TRAINED -- PHASE 2 BASE RUN COMPLETE ==="
