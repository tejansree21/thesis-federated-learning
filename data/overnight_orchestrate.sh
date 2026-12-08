#!/bin/bash
set -e
BRAIN_DIR="/c/Users/tejan/OneDrive/Desktop/drive/RA-Experiments/brain_biomedclip"
THESIS_DATA="/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/data"

echo "=== [1/6] Waiting for ConvNeXt to finish (already running) ==="
until grep -q "Real held-out Test evaluation" /tmp/train_convnext.log 2>/dev/null; do sleep 60; done
echo "ConvNeXt training done."

echo ""
echo "=== [2/6] Scoring ConvNeXt against the 300 ==="
cd "$THESIS_DATA"
python3 -u score_300_torch.py convnext

echo ""
echo "=== [3/6] Training ResNet-50 ==="
cd "$BRAIN_DIR"
python3 -u train_resnet50.py

echo ""
echo "=== [4/6] Scoring ResNet-50 against the 300 ==="
cd "$THESIS_DATA"
python3 -u score_300_torch.py resnet50

echo ""
echo "=== [5/6] Training custom CNN ==="
cd "$BRAIN_DIR"
python3 -u train_custom_cnn.py

echo ""
echo "=== [6/6] Scoring custom CNN against the 300 ==="
cd "$THESIS_DATA"
python3 -u score_300_torch.py customcnn

echo ""
echo "=== ALL 3 NEW ARCHITECTURES TRAINED AND SCORED -- OVERNIGHT RUN COMPLETE ==="
