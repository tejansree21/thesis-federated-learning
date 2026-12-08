#!/bin/bash
# Real Phase 3 runs: 2 variants x 15 rounds each, sequential (single-tenant
# GPU). Each run_phase3.py call checkpoints every round and resumes
# automatically if restarted -- same discipline as Phase 2's orchestrator.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ROUNDS=15

run_with_retry() {
  local variant="$1" logfile="$2" max_retries=5 attempt=1
  while [ $attempt -le $max_retries ]; do
    if grep -q "^=== $variant complete" "$logfile" 2>/dev/null; then
      echo "$variant already complete (found on a prior run)."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- starting $variant (attempt $attempt/$max_retries)"
    python3 -u run_phase3.py --variant "$variant" --rounds $ROUNDS >> "$logfile" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if grep -q "^=== $variant complete" "$logfile" 2>/dev/null; then
        wait $pid 2>/dev/null
        echo "$(date +%H:%M:%S) -- $variant completed."
        return 0
      fi
    done
    if grep -q "^=== $variant complete" "$logfile" 2>/dev/null; then
      echo "$(date +%H:%M:%S) -- $variant completed."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- $variant died without completing (attempt $attempt) -- retrying, will resume from its own last checkpointed round"
    attempt=$((attempt + 1))
  done
  echo "$(date +%H:%M:%S) -- $variant failed after $max_retries attempts -- needs manual review"
  return 1
}

cd "$FL_DIR"
echo "=== [1/2] Adaptive client-weighting ==="
run_with_retry adaptive /tmp/fl_phase3_adaptive.log

echo "=== [2/2] Confound-Aware Aggregation ==="
run_with_retry confound /tmp/fl_phase3_confound.log

echo "=== PHASE 3 BASE RUN COMPLETE ==="
