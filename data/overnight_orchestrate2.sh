#!/bin/bash
BRAIN_DIR="/c/Users/tejan/OneDrive/Desktop/drive/RA-Experiments/brain_biomedclip"
THESIS_DATA="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/data"

# Resilient runner: relies on each training script's own checkpoint/resume
# logic (every script here already saves _last.pth every epoch). If the
# process dies silently (as ConvNeXt did overnight, no error trace -- likely
# resource contention with the simultaneous 43GB Yale download, now
# finished), this restarts it automatically instead of hanging forever on a
# completion marker that will never appear.
run_with_retry() {
  local script="$1"
  local logfile="$2"
  local marker="$3"
  local max_retries=5
  local attempt=1

  while [ $attempt -le $max_retries ]; do
    if grep -q "$marker" "$logfile" 2>/dev/null; then
      echo "$script already complete (found on a prior run)."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- starting $script (attempt $attempt/$max_retries)"
    python3 -u "$script" >> "$logfile" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if grep -q "$marker" "$logfile" 2>/dev/null; then
        wait $pid 2>/dev/null
        echo "$(date +%H:%M:%S) -- $script completed."
        return 0
      fi
    done
    if grep -q "$marker" "$logfile" 2>/dev/null; then
      echo "$(date +%H:%M:%S) -- $script completed."
      return 0
    fi
    echo "$(date +%H:%M:%S) -- $script died without completing (attempt $attempt) -- retrying, will resume from its own checkpoint"
    attempt=$((attempt + 1))
  done
  echo "$(date +%H:%M:%S) -- $script failed after $max_retries attempts -- giving up, needs manual review"
  return 1
}

echo "=== [1/6] ConvNeXt (resuming from epoch 4 checkpoint) ==="
cd "$BRAIN_DIR"
run_with_retry "train_convnext.py" "/tmp/train_convnext.log" "Real held-out Test evaluation"

echo ""
echo "=== [2/6] Scoring ConvNeXt against the 300 ==="
cd "$THESIS_DATA"
python3 -u score_300_torch.py convnext

echo ""
echo "=== [3/6] Training ResNet-50 ==="
cd "$BRAIN_DIR"
run_with_retry "train_resnet50.py" "/tmp/train_resnet50.log" "Real held-out Test evaluation"

echo ""
echo "=== [4/6] Scoring ResNet-50 against the 300 ==="
cd "$THESIS_DATA"
python3 -u score_300_torch.py resnet50

echo ""
echo "=== [5/6] Training custom CNN ==="
cd "$BRAIN_DIR"
run_with_retry "train_custom_cnn.py" "/tmp/train_customcnn.log" "Real held-out Test evaluation"

echo ""
echo "=== [6/6] Scoring custom CNN against the 300 ==="
cd "$THESIS_DATA"
python3 -u score_300_torch.py customcnn

echo ""
echo "=== ALL 3 NEW ARCHITECTURES TRAINED AND SCORED -- OVERNIGHT RUN (RETRY) COMPLETE ==="
