#!/bin/bash
# Smoke-tests the 3 not-yet-verified mechanisms (fedavg already confirmed
# working), 1 round each, sequentially -- single-tenant GPU. Stops at the
# first failure so a bug in an earlier mechanism doesn't waste time running
# the later ones against possibly-shared broken assumptions.
cd "/c/Users/tejan/OneDrive/Desktop/drive/thesis-federated-learning/fl"
set -e
for mech in fedprox scaffold fedper; do
  echo "=== smoke: $mech ==="
  python3 -u run_experiment.py --mechanism "$mech" --rounds 1 --local_epochs 1 --tag "smoke_$mech" 2>&1
done
echo "=== ALL SMOKE TESTS PASSED ==="
