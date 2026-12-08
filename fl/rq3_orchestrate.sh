#!/bin/bash
# Real RQ3 sweep: 4 epsilon values (1, 3, 8, inf), sequential (single-tenant
# GPU). run_rq3.py checkpoints every round and resumes automatically if
# restarted -- same discipline as Phase 2/3's orchestrators. The
# epsilon=8.0 run already has 1 real completed round from the smoke test
# (kept intentionally, not thrown away) and will resume from round 2.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"

run_with_retry() {
  local eps="$1" logfile="$2" max_retries=5 attempt=1
  local marker="=== RQ3 epsilon=${eps} complete"
  while [ $attempt -le $max_retries ]; do
    if grep -q "^$marker" "$logfile" 2>/dev/null; then
      echo "epsilon=$eps already complete (found on a prior run)."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- starting epsilon=$eps (attempt $attempt/$max_retries)"
    python3 -u run_rq3.py --epsilon "$eps" >> "$logfile" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if grep -q "^$marker" "$logfile" 2>/dev/null; then
        wait $pid 2>/dev/null
        echo "$(date +%H:%M:%S) -- epsilon=$eps completed."
        return 0
      fi
    done
    if grep -q "^$marker" "$logfile" 2>/dev/null; then
      echo "$(date +%H:%M:%S) -- epsilon=$eps completed."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- epsilon=$eps died without completing (attempt $attempt) -- retrying, will resume from its own last checkpointed round"
    attempt=$((attempt + 1))
  done
  echo "$(date +%H:%M:%S) -- epsilon=$eps failed after $max_retries attempts -- needs manual review"
  return 1
}

cd "$FL_DIR"
echo "=== [1/4] epsilon=1 ==="
run_with_retry 1.0 /tmp/fl_rq3_eps1.log

echo "=== [2/4] epsilon=3 ==="
run_with_retry 3.0 /tmp/fl_rq3_eps3.log

echo "=== [3/4] epsilon=8 ==="
run_with_retry 8.0 /tmp/fl_rq3_eps8.log

echo "=== [4/4] epsilon=inf (no-DP control) ==="
run_with_retry inf /tmp/fl_rq3_epsinf.log

echo "=== RQ3 SWEEP COMPLETE ==="
