"""
Overnight review (2026-10-08) -- verifies the single most consequential
assumption behind tonight's 12-run seed-variance chain
(fl/seed_variance_orchestrate.sh): that fl/data.py's load_client_split()
really does produce the SAME client train/val split across separate
Python processes, so the 6-mechanisms x 2-extra-seeds reruns differ only
in unseeded training randomness (weight init, dataloader shuffling), not
in a re-shuffled data partition.

CPU-only, no GPU, no BiomedCLIP. fl/data.py itself imports open_clip and
builds a real BiomedCLIPBrainClassifier's preprocessing transforms at
MODULE IMPORT TIME (open_clip.create_model_and_transforms(...)), which is
exactly the kind of model load this overnight review is not supposed to
do. So this test stubs out `open_clip` with a trivial no-op module before
importing fl/data.py, runs the REAL load_client_split() function (not a
reimplementation) against synthetic patient data in a temp directory, and
compares results ACROSS TWO SEPARATE SUBPROCESSES (not just two calls in
the same interpreter) -- the strongest real test of "does this guarantee
the same split across different processes/runs", which is exactly the
question asked.

Finding: load_client_split() IS deterministic across processes, for both
the patient-grouped branch (GroupShuffleSplit(random_state=42)) and the
row-level branch (np.random.RandomState(42)) -- see
OVERNIGHT_REVIEW_2026-10-08.md. This test exists to make that a checked
invariant rather than a one-time manual read, since every caller
(run_experiment.py, run_phase3.py, run_rq3.py) relies on it and none of
them pass a seed override.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FL_DIR = os.path.join(HERE, "..", "fl")

_RUNNER = r'''
import csv
import json
import os
import sys
import types

# Stub out open_clip before fl/data.py imports it, so importing data.py
# does not load the real BiomedCLIP model (this review is CPU-only /
# no-model-load, see test docstring).
fake_open_clip = types.ModuleType("open_clip")
fake_open_clip.create_model_and_transforms = lambda *a, **k: (None, (lambda x: x), (lambda x: x))
sys.modules["open_clip"] = fake_open_clip

clients_dir = sys.argv[1]
client_name = sys.argv[2]

sys.path.insert(0, r"{fl_dir}")
import data as fl_data  # noqa: E402

fl_data.CLIENTS_DIR = clients_dir  # point at the synthetic fixture, real code path otherwise untouched

tr, va = fl_data.load_client_split(client_name)
out = {
    "train_ids": sorted(r.get("patient_id", "") + ":" + r["path"] for r in tr),
    "val_ids": sorted(r.get("patient_id", "") + ":" + r["path"] for r in va),
}
print(json.dumps(out))
'''.replace("{fl_dir}", FL_DIR)


def _write_synthetic_patient_grouped_client(clients_dir, name, n_patients=20, imgs_per_patient=5):
    """Synthetic client with real, populated, multi-valued patient_id --
    exercises load_client_split's GroupShuffleSplit(random_state=42) branch."""
    path = os.path.join(clients_dir, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "format", "split", "patient_id"])
        w.writeheader()
        classes = ["glioma", "meningioma", "notumor", "pituitary"]
        for p in range(n_patients):
            pid = f"patient_{p:03d}"
            for i in range(imgs_per_patient):
                w.writerow({
                    "path": f"{pid}_{i}.png", "class": classes[p % len(classes)],
                    "source": "synthetic", "format": "2d", "split": "train", "patient_id": pid,
                })


def _write_synthetic_row_level_client(clients_dir, name, n_rows=200):
    """Synthetic client with NO patient identity (blank patient_id) --
    exercises load_client_split's np.random.RandomState(42) permutation
    branch (the 2 real Kaggle clients in this project)."""
    path = os.path.join(clients_dir, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "format", "split", "patient_id"])
        w.writeheader()
        classes = ["glioma", "meningioma", "notumor", "pituitary"]
        for i in range(n_rows):
            w.writerow({
                "path": f"img_{i:04d}.png", "class": classes[i % len(classes)],
                "source": "synthetic", "format": "2d", "split": "train", "patient_id": "",
            })


def _run_in_fresh_process(clients_dir, client_name):
    result = subprocess.run(
        [sys.executable, "-c", _RUNNER, clients_dir, client_name],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, f"subprocess failed:\nSTDOUT={result.stdout}\nSTDERR={result.stderr}"
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_patient_grouped_split_identical_across_processes():
    with tempfile.TemporaryDirectory() as tmp:
        _write_synthetic_patient_grouped_client(tmp, "synthetic_grouped")
        run1 = _run_in_fresh_process(tmp, "synthetic_grouped")
        run2 = _run_in_fresh_process(tmp, "synthetic_grouped")
    assert run1 == run2, (
        "load_client_split()'s patient-grouped branch (GroupShuffleSplit, "
        "random_state=42) produced DIFFERENT splits across two separate "
        "processes on identical input -- this would invalidate tonight's "
        "seed-variance comparison (it would be re-partitioning data, not "
        "just varying training randomness)."
    )
    # also sanity-check it actually did something non-trivial (both sides non-empty)
    assert run1["train_ids"] and run1["val_ids"]


def test_row_level_split_identical_across_processes():
    with tempfile.TemporaryDirectory() as tmp:
        _write_synthetic_row_level_client(tmp, "synthetic_rowlevel")
        run1 = _run_in_fresh_process(tmp, "synthetic_rowlevel")
        run2 = _run_in_fresh_process(tmp, "synthetic_rowlevel")
    assert run1 == run2, (
        "load_client_split()'s row-level branch (np.random.RandomState(42)) "
        "produced DIFFERENT splits across two separate processes on "
        "identical input -- same consequence as above for the 2 real "
        "Kaggle clients, which have no patient_id to group on."
    )
    assert run1["train_ids"] and run1["val_ids"]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
