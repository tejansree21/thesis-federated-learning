"""
Validates confound_probe.py against two real, known-answer simulated clients
-- built entirely from raw source folders (RA-Experiments/brain_biomedclip/
data), never from ra exp 2.

Client A ("confounded"): glioma = real 3D-extracted DICOM slices (freshly
extracted here, small sample), notumor = 2D Kaggle JPEGs. This reconstructs
the EXACT structure that broke brain v4 today -- class perfectly correlated
with format.

Client B ("clean"): glioma AND notumor both from Nickparvar's own Kaggle
Training/ set -- same source, same format, both classes. Format carries no
class information here, so the probe should NOT flag this one.

If the probe works, Client A's confound_score should sit far above its
baseline; Client B's should sit close to its baseline.
"""
import os
import sys
import glob
import tempfile

import numpy as np
import cv2
from PIL import Image

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validate_upenn_external as V
from confound_probe import compute_confound_score

TMP_DIR = os.path.join(tempfile.gettempdir(), "confound_probe_demo")
os.makedirs(TMP_DIR, exist_ok=True)

N_PER_CLASS = 40


def extract_fresh_glioma_slices(n_patients=10, slices_per_patient=4):
    """Freshly extracts a small sample of real 3D-derived glioma slices from
    raw UPenn-GBM DICOM (RA-Experiments/brain_biomedclip/data/upenn_gbm_train)
    -- same tissue-gate logic as the rest of this project, output goes to a
    temp dir, never to ra exp 2."""
    upenn_dir = os.path.join(BRAIN_DIR, "data", "upenn_gbm_train")
    patients = sorted(os.listdir(upenn_dir))[:n_patients]
    out_paths = []
    for pid in patients:
        pdir = os.path.join(upenn_dir, pid)
        dcm_files = sorted(glob.glob(os.path.join(pdir, "*.dcm")))
        if len(dcm_files) < 2:
            continue
        file_bytes_list = [open(f, "rb").read() for f in dcm_files]
        nifti_bytes = V._assemble_dicom_series(file_bytes_list)
        vol_hu, _ = V._decode_medical_volume(nifti_bytes)

        z = vol_hu.shape[0]
        n_candidates = min(V.BRAIN_SLICE_SCAN_MAX, z)
        indices = sorted(set(int(i) for i in np.linspace(0, z - 1, n_candidates)))
        grays = {zi: V._window_to_uint8(vol_hu[zi]) for zi in indices}
        tissue = {zi: float((g > V.BRAIN_TISSUE_FLOOR).mean()) for zi, g in grays.items()}
        peak = max(tissue.values()) if tissue else 0.0
        kept = indices
        if peak > 0:
            k = [zi for zi in indices if tissue[zi] >= 0.80 * peak]
            if k:
                kept = k
        chosen = kept[:slices_per_patient]
        for zi in chosen:
            rgb = cv2.cvtColor(grays[zi], cv2.COLOR_GRAY2RGB)
            cropped = V._crop_head_roi(rgb)
            out_path = os.path.join(TMP_DIR, f"upenn_{pid}_slice{zi}.jpg")
            if not os.path.exists(out_path):
                Image.fromarray(cropped).save(out_path, quality=95)
            out_paths.append(out_path)
        if len(out_paths) >= N_PER_CLASS:
            break
    return out_paths[:N_PER_CLASS]


def sample_kaggle(split_class_dir, n):
    files = sorted(os.listdir(split_class_dir))[:n]
    return [os.path.join(split_class_dir, f) for f in files]


def main():
    print("Extracting real 3D-derived glioma slices (fresh, small sample)...")
    real_3d_glioma = extract_fresh_glioma_slices()
    print(f"  got {len(real_3d_glioma)} slices")

    kaggle_notumor = sample_kaggle(os.path.join(BRAIN_DIR, "data", "Training", "notumor"), N_PER_CLASS)
    kaggle_glioma = sample_kaggle(os.path.join(BRAIN_DIR, "data", "Training", "glioma"), N_PER_CLASS)

    client_a = [(p, "glioma") for p in real_3d_glioma] + [(p, "notumor") for p in kaggle_notumor]
    client_b = [(p, "glioma") for p in kaggle_glioma] + [(p, "notumor") for p in kaggle_notumor]

    print(f"\nClient A (CONFOUNDED -- glioma=real-3D-derived, notumor=Kaggle-2D): n={len(client_a)}")
    result_a = compute_confound_score(client_a)
    print(f"  confound_score (file-nuisance only) = {result_a['confound_score']:.3f}  "
          f"baseline={result_a['baseline']:.3f}  above_baseline={result_a['above_baseline']:+.3f}")
    print(f"  content_stats_score (diagnostic only) = {result_a['content_stats_score']:.3f}  "
          f"above_baseline={result_a['content_above_baseline']:+.3f}")

    print(f"\nClient B (CLEAN -- both classes from Kaggle Training/, same format): n={len(client_b)}")
    result_b = compute_confound_score(client_b)
    print(f"  confound_score (file-nuisance only) = {result_b['confound_score']:.3f}  "
          f"baseline={result_b['baseline']:.3f}  above_baseline={result_b['above_baseline']:+.3f}")
    print(f"  content_stats_score (diagnostic only) = {result_b['content_stats_score']:.3f}  "
          f"above_baseline={result_b['content_above_baseline']:+.3f}")

    print("\n=== VERDICT (based on confound_score only, not content_stats_score) ===")
    print(f"Client A above_baseline: {result_a['above_baseline']:+.3f}  "
          f"({'FLAGGED as format-confounded' if result_a['above_baseline'] > 0.15 else 'not flagged'})")
    print(f"Client B above_baseline: {result_b['above_baseline']:+.3f}  "
          f"({'FLAGGED as format-confounded' if result_b['above_baseline'] > 0.15 else 'not flagged'})")
    print(f"\n(Client B's content_stats_score of {result_b['content_stats_score']:.3f} is a separate, "
          f"real finding -- Nickparvar's own Kaggle set may carry its own internal per-class "
          f"visual-statistic difference, unrelated to file format. Worth investigating separately, "
          f"not treated as a format confound here.)")


if __name__ == "__main__":
    main()
