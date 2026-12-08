#!/bin/bash
cd "/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
set -e
for variant in adaptive confound; do
  echo "=== smoke: phase3 $variant ==="
  python3 -u run_phase3.py --variant "$variant" --rounds 1 --tag "smoke_phase3_$variant" 2>&1
done
echo "=== ALL PHASE3 SMOKE TESTS PASSED ==="
