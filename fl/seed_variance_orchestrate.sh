#!/bin/bash
# Real 2-extra-seeds-per-mechanism run, same resilience pattern as
# phase2_orchestrate.sh: each underlying script checkpoints every round and
# resumes automatically (resume_path keyed by --tag), so a retry here picks
# up from the last completed round, not from scratch. Client partitions are
# fixed (seed=42 in data.py's load_client_split), so these reruns differ
# only in unseeded training randomness (weight init order, dataloader
# shuffling) -- a genuine second/third seed per mechanism, not a re-shuffled
# comparison. Tags are unique per seed run so originals (fedavg_resume.pth
# etc, the seed-1 results) are never touched or overwritten.
FL_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
ROUNDS=15
LOG_DIR="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl/seed_variance_logs"
mkdir -p "$LOG_DIR"

run_with_retry() {
  local script="$1" flag="$2" value="$3" tag="$4" logfile="$5" max_retries=5 attempt=1
  while [ $attempt -le $max_retries ]; do
    if grep -q "^=== $value complete" "$logfile" 2>/dev/null; then
      echo "$tag already complete (found on a prior run)."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- starting $tag (attempt $attempt/$max_retries)"
    python3 -u "$script" "$flag" "$value" --rounds $ROUNDS --tag "$tag" >> "$logfile" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if grep -q "^=== $value complete" "$logfile" 2>/dev/null; then
        wait $pid 2>/dev/null
        echo "$(date +%H:%M:%S) -- $tag completed."
        return 0
      fi
    done
    if grep -q "^=== $value complete" "$logfile" 2>/dev/null; then
      echo "$(date +%H:%M:%S) -- $tag completed."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- $tag died without completing (attempt $attempt) -- retrying, will resume from its own last checkpointed round"
    attempt=$((attempt + 1))
  done
  echo "$(date +%H:%M:%S) -- $tag failed after $max_retries attempts -- needs manual review"
  return 1
}

cd "$FL_DIR"

for seed_tag in seed2 seed3; do
  echo "=== [$seed_tag] FedAvg ==="
  run_with_retry run_experiment.py --mechanism fedavg "fedavg_${seed_tag}" "$LOG_DIR/fedavg_${seed_tag}.log"

  echo "=== [$seed_tag] FedProx ==="
  run_with_retry run_experiment.py --mechanism fedprox "fedprox_${seed_tag}" "$LOG_DIR/fedprox_${seed_tag}.log"

  echo "=== [$seed_tag] SCAFFOLD ==="
  run_with_retry run_experiment.py --mechanism scaffold "scaffold_${seed_tag}" "$LOG_DIR/scaffold_${seed_tag}.log"

  echo "=== [$seed_tag] FedPer ==="
  run_with_retry run_experiment.py --mechanism fedper "fedper_${seed_tag}" "$LOG_DIR/fedper_${seed_tag}.log"

  echo "=== [$seed_tag] Adaptive weighting (Phase 3) ==="
  run_with_retry run_phase3.py --variant adaptive "phase3_adaptive_${seed_tag}" "$LOG_DIR/phase3_adaptive_${seed_tag}.log"

  echo "=== [$seed_tag] Confound-aware (Phase 3b) ==="
  run_with_retry run_phase3.py --variant confound "phase3_confound_${seed_tag}" "$LOG_DIR/phase3_confound_${seed_tag}.log"
done

echo "=== ALL 12 SEED-VARIANCE RUNS (6 mechanisms x 2 extra seeds) COMPLETE ==="
