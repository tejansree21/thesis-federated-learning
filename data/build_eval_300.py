"""
Assembles the thesis's 300-scan architecture-selection eval set. Copies real
files into thesis-federated-learning/data/eval_300/ -- sources are the
original raw download locations (RA-Experiments/brain_biomedclip/data,
NeuroScope_AI/datasets/brain, Downloads), never ra exp 2, per explicit
instruction not to touch that folder.

Composition (confirmed):
  glioma        75  (40 UPenn-GBM held-out + 35 BraTS-Africa confirmed-glioma)
  notumor       75  (AOMIC held-out, never trained on, never in the earlier
                     glioma-vs-notumor 95-subject test either -- these are the
                     "padding" half of the 200 held-out subjects)
  meningioma    75  (Nickparvar Testing/meningioma -- real, never trained on)
  pituitary     45  (Nickparvar Testing/pituitary -- real, never trained on)
  not_4_classes 30  (21 ReMIND metastases/lymphoma/DNET/non-tumor pathology +
                     9 BraTS-Africa "OtherNeoplasms", both real, both
                     confirmed NOT glioma/meningioma/notumor/pituitary)
  TOTAL        300

Scoring rule (locked in): for glioma/meningioma/notumor/pituitary, correct =
argmax matches truth. For not_4_classes, correct = max class probability
< 0.5 (the model is honestly uncertain rather than confidently wrong) --
logged for all 300 regardless of bucket, not just this one.
"""
import os
import json
import shutil
import random

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
NEUROSCOPE_BRAIN = r"C:\Users\tejan\OneDrive\Desktop\drive\NeuroScope_AI\datasets\brain"
DOWNLOADS = r"C:\Users\tejan\Downloads"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "eval_300")

random.seed(7)
manifest = []


def copy_3d_patient(src_dir, dst_root, pid, truth, source, fmt):
    dst = os.path.join(dst_root, truth if truth != "not_4_classes" else "not_4_classes", pid)
    if not os.path.exists(dst):
        shutil.copytree(src_dir, dst)
    manifest.append({"id": pid, "truth": truth, "format": fmt, "source": source,
                      "path": os.path.relpath(dst, HERE)})


def copy_2d_image(src_path, dst_root, truth, source, fname):
    dst_dir = os.path.join(dst_root, truth)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, f"{source}_{fname}")
    if not os.path.exists(dst):
        shutil.copy2(src_path, dst)
    manifest.append({"id": fname, "truth": truth, "format": "2d", "source": source,
                      "path": os.path.relpath(dst, HERE)})


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- glioma: 40 UPenn-GBM held-out + 35 BraTS-Africa ---
    upenn_dir = os.path.join(NEUROSCOPE_BRAIN, "upenn_gbm_sample")
    for pid in sorted(os.listdir(upenn_dir)):
        copy_3d_patient(os.path.join(upenn_dir, pid), OUT_DIR, pid, "glioma", "upenn_gbm_heldout40", "3d_dicom")

    brats_glioma_dir = os.path.join(NEUROSCOPE_BRAIN, "eval_brats_africa")
    brats_glioma_all = sorted(os.listdir(brats_glioma_dir))
    for pid in random.sample(brats_glioma_all, 35):
        copy_3d_patient(os.path.join(brats_glioma_dir, pid), OUT_DIR, pid, "glioma", "brats_africa", "3d_nifti")

    # --- notumor: 75 from AOMIC's 200 held-out subjects ---
    with open(os.path.join(BRAIN_DIR, "aomic_heldout_subjects.json")) as f:
        aomic_heldout = json.load(f)
    aomic_dir = os.path.join(BRAIN_DIR, "data", "aomic_notumor")
    for sid in random.sample(aomic_heldout, 75):
        copy_3d_patient(os.path.join(aomic_dir, sid), OUT_DIR, sid, "notumor", "aomic_id1000", "3d_nifti")

    # --- meningioma: 75 from Nickparvar's real held-out Testing/ split ---
    men_dir = os.path.join(BRAIN_DIR, "data", "Testing", "meningioma")
    men_files = sorted(os.listdir(men_dir))
    for fn in random.sample(men_files, 75):
        copy_2d_image(os.path.join(men_dir, fn), OUT_DIR, "meningioma", "nickparvar_test", fn)

    # --- pituitary: 45 from Nickparvar's real held-out Testing/ split ---
    pit_dir = os.path.join(BRAIN_DIR, "data", "Testing", "pituitary")
    pit_files = sorted(os.listdir(pit_dir))
    for fn in random.sample(pit_files, 45):
        copy_2d_image(os.path.join(pit_dir, fn), OUT_DIR, "pituitary", "nickparvar_test", fn)

    # --- not_4_classes: 21 ReMIND + 9 BraTS-Africa OtherNeoplasms ---
    not4_dir = os.path.join(BRAIN_DIR, "data", "remind_not4classes")
    for pid in sorted(os.listdir(not4_dir)):
        copy_3d_patient(os.path.join(not4_dir, pid), OUT_DIR, pid, "not_4_classes", "remind_excluded", "3d_dicom")

    other_dir = os.path.join(DOWNLOADS, "PKG - BraTS-Africa", "BraTS-Africa", "51_OtherNeoplasms")
    other_all = sorted(os.listdir(other_dir))
    for pid in other_all[:9]:
        copy_3d_patient(os.path.join(other_dir, pid), OUT_DIR, pid, "not_4_classes",
                         "brats_africa_otherneoplasms", "3d_nifti")

    with open(os.path.join(HERE, "eval_300_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    from collections import Counter
    counts = Counter(m["truth"] for m in manifest)
    print("Final composition:")
    for k, v in counts.items():
        print(f"  {k:15s} {v}")
    print(f"  {'TOTAL':15s} {len(manifest)}")


if __name__ == "__main__":
    main()
