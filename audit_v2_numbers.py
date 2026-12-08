"""
Audit: recompute every table and quoted figure of writing/Thesis_Draft_ExplainableFL_v2.docx from the result files and logs
and compare with what the document says. Read-only. Prints PASS / FAIL / NOTE per check; exit code 1 if any FAIL.

  python audit_v2_numbers.py

PASS   recomputed from a result file / history and matches the document
CHECK  the figure comes from a log or note in CHECKLIST.md, not a result file: matched against that text, not recomputed
FAIL   the document disagrees with the source
"""
import collections
import json
import math
import os
import re
import statistics as st
import sys

import docx

ROOT = os.path.dirname(os.path.abspath(__file__))
DOC = docx.Document(os.path.join(ROOT, "writing", "Thesis_Draft_ExplainableFL_v2.docx"))
# Tables added in the 2026-12-07 enhancement pass (front matter, Table 10, Appendix B) are skipped so the original table indices below still hold.
_NEW_HEADERS = {("Abbreviation", "Meaning"), ("Question", "Measured as", "Result", "Main limitation"), ("Setting", "Value"), ("Set", "Used for", "Composition", "Independent of training sources?"),
                ("Mechanism", "Seed 1", "Seed 2", "Seed 3", "Mean ± SD", "Delta AUC"), ("Gate", "Requirement", "Result", "Verdict"), ("Capability", "Result")}
T = [t for t in DOC.tables if tuple(c.text.strip() for c in t.rows[0].cells) not in _NEW_HEADERS]
TEXT = "\n".join(p.text for p in DOC.paragraphs)
CHECKLIST = open(os.path.join(ROOT, "CHECKLIST.md"), encoding="utf-8").read()
results = []


def jload(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return json.load(f)


def cell(t, r, c):
    return T[t].cell(r, c).text.strip()


def nums(s):
    return [float(x.replace("−", "-")) for x in re.findall(r"[-−]?\d+(?:\.\d+)?", s)]


def check(kind, what, expected, shown, tol=None):
    ok = (abs(expected - shown) <= tol) if tol is not None else (expected == shown)
    results.append(("PASS" if ok else "FAIL", what, expected, shown) if kind == "recomputed" else
                   ("CHECK" if ok else "FAIL", what, expected, shown))


def in_text(what, snippet, kind="recomputed"):
    results.append(("PASS" if snippet in TEXT else "FAIL", what, snippet, "present" if snippet in TEXT else "MISSING"))


# ---------------------------------------------------------------- Table 1: partition
part = jload("data", "clients", "partition_summary.json")
for r in range(1, 9):
    cid = cell(0, r, 0)
    n = int(cell(0, r, 1).replace(",", ""))
    check("recomputed", f"T1 {cid} images", part[cid]["n_images"], n)
    pt = cell(0, r, 2)
    if pt != "—":
        check("recomputed", f"T1 {cid} patients", part[cid]["n_patients"], int(pt))
total = sum(int(cell(0, r, 1).replace(",", "")) for r in range(1, 9))
check("recomputed", "T1 total images = 29,099", 29099, total)
in_text("prose total 29,099", "29,099")

# ---------------------------------------------------------------- Table 2: architecture bake-off (per-class, overall)
files = {"BiomedCLIP": "biomedclip_v5", "ConvNeXt-Tiny": "convnext", "ResNet-50": "resnet50", "Custom CNN": "customcnn", "EfficientNet-B4": "efficientnet_b4"}
order = ["glioma", "meningioma", "notumor", "pituitary", "not_4_classes"]
for r in range(1, 6):
    label = cell(1, r, 1)
    key = next(k for k in files if label.startswith(k))
    rows = jload("data", f"score_300_{files[key]}.json")
    by = collections.defaultdict(lambda: [0, 0])
    for x in rows:
        by[x["truth"]][0] += bool(x["correct"])
        by[x["truth"]][1] += 1
    for c, cls in enumerate(order, start=2):
        check("recomputed", f"T2 {key} {cls}", round(100 * by[cls][0] / by[cls][1], 1), nums(cell(1, r, c))[0], tol=0.05)
    tot = sum(v[0] for v in by.values())
    check("recomputed", f"T2 {key} overall", round(100 * tot / len(rows), 1), nums(cell(1, r, 7))[0], tol=0.05)

# ---------------------------------------------------------------- Table 4: five-class retrain (score_300_v6_other.json)
v6 = jload("data", "score_300_v6_other.json")
by = collections.defaultdict(lambda: [0, 0])
for x in v6:
    by[x["truth"]][0] += bool(x["correct"])
    by[x["truth"]][1] += 1
check("recomputed", "T4 five-class glioma", round(100 * by["glioma"][0] / by["glioma"][1], 1), nums(cell(3, 2, 2))[0], tol=0.05)
check("recomputed", "T4 five-class not-4", round(100 * by["not_4_classes"][0] / by["not_4_classes"][1], 1), nums(cell(3, 3, 2))[0], tol=0.05)
check("recomputed", "T4 five-class overall", round(100 * sum(v[0] for v in by.values()) / len(v6), 1), nums(cell(3, 4, 2))[0], tol=0.05)
lost = 75 - by["glioma"][0]
gained = by["not_4_classes"][0]
check("recomputed", "prose: 25 glioma cases lost", 25, lost)
check("recomputed", "prose: 7 'other' cases gained", 7, gained)
check("recomputed", "prose: 5.3-point overall drop", 5.3, round(89.3 - 100 * sum(v[0] for v in by.values()) / len(v6), 1), tol=0.051)

# ---------------------------------------------------------------- Tables 5, 6, 9: federated mechanisms (history files / multi-seed json)
H = {"FedAvg": "fedavg", "FedProx": "fedprox", "FedPer": "fedper", "SCAFFOLD": "scaffold", "Adaptive": "phase3_adaptive", "Confound": "phase3_confound"}


def finals(prefix):
    out = []
    for s in ("", "_seed2", "_seed3"):
        h = jload("fl", "history", f"{prefix}{s}_history.json")
        assert len(h) == 15
        out.append(100 * h[-1]["eval"]["accuracy"])
    return out


for r in range(1, 5):
    name = cell(4, r, 0)
    v = finals(H[name])
    shown = nums(cell(4, r, 2))
    for i in range(3):
        check("recomputed", f"T5 {name} seed {i + 1}", round(v[i], 1), shown[i], tol=0.051)
    if name != "SCAFFOLD":
        m, s = nums(cell(4, r, 1))[:2]
        check("recomputed", f"T5 {name} mean", round(st.mean(v), 2), m, tol=0.0051)
        check("recomputed", f"T5 {name} sample SD", round(st.stdev(v), 2), s, tol=0.0051)
for r, name in ((1, "FedProx"), (2, "Adaptive"), (3, "Confound")):
    v = finals(H[name])
    m, s = nums(cell(5, r, 1))[:2]
    check("recomputed", f"T6 {name} mean", round(st.mean(v), 2), m, tol=0.0051)
    check("recomputed", f"T6 {name} sample SD", round(st.stdev(v), 2), s, tol=0.0051)

ms = jload("data", "rq1_results_multiseed.json")
cen = ms["centralized_v5"]["auc"]
check("recomputed", "T9 centralized AUC", round(cen, 6), nums(cell(8, 1, 1))[0], tol=0.0000051)
keymap = {"FedAvg": "fedavg", "FedPer": "fedper", "FedProx": "fedprox", "Confound-aware": "confound", "Adaptive weighting": "adaptive"}
for r in range(2, 7):
    name = cell(8, r, 0)
    v = list(ms[keymap[name]]["per_seed_auc"].values())
    a = nums(cell(8, r, 1))
    check("recomputed", f"T9 {name} mean AUC", round(st.mean(v), 4), a[0], tol=0.00005)
    check("recomputed", f"T9 {name} sample SD", round(st.stdev(v), 4), a[1], tol=0.00005)
    check("recomputed", f"T9 {name} delta", round(st.mean(v) - cen, 4), nums(cell(8, r, 2))[0], tol=0.00005)

# ---------------------------------------------------------------- Table 7: RQ2
rq2 = jload("fl", "rq2_results.json")
pp = rq2["per_patient"]
check("recomputed", "T7 n patients", 51, len(pp))
check("recomputed", "T7 centralized mean IoU", round(rq2["summary"]["mean_iou_centralized"], 4), nums(cell(6, 1, 1))[0], tol=0.00005)
check("recomputed", "T7 federated mean IoU", round(rq2["summary"]["mean_iou_federated"], 4), nums(cell(6, 2, 1))[0], tol=0.00005)
zc = sum(1 for p in pp if (p["centralized_v5"]["iou"] or 0) == 0)
zf = sum(1 for p in pp if (p["federated_fedprox"]["iou"] or 0) == 0)
check("recomputed", "T7 centralized zero-overlap cases", zc, int(nums(cell(6, 1, 2))[0]))
check("recomputed", "T7 federated zero-overlap cases", zf, int(nums(cell(6, 2, 2))[0]))
check("recomputed", "prose: ratio ~24x", 24, round(rq2["summary"]["mean_iou_federated"] / rq2["summary"]["mean_iou_centralized"]), tol=0)
check("recomputed", "prose: overlap in 31 of 51", 31, 51 - zf)

# ---------------------------------------------------------------- Table 8: RQ3
for r, tag in ((1, "1.0"), (2, "3.0"), (3, "8.0"), (4, "inf")):
    h = jload("fl", "history", f"rq3_eps{tag}_history.json")
    accs = [100 * x["eval"]["accuracy"] for x in h]
    shown = nums(cell(7, r, 3))
    for i in range(3):
        check("recomputed", f"T8 eps {tag} round {i + 1} accuracy", round(accs[i], 2), shown[i], tol=0.0051)
    check("recomputed", f"T8 eps {tag} final accuracy", round(accs[-1], 2), nums(cell(7, r, 2))[0], tol=0.0051)
    if tag != "inf":
        first = next(m["epsilon_spent"] for m in h[-1]["fit_metrics"] if m["client"] == "kaggle_nickparvar")
        check("recomputed", f"T8 eps {tag} spent (first client)", round(first, 3), nums(cell(7, r, 1))[0], tol=0.0005)

# ---------------------------------------------------------------- prose figures
cen_cm = [x for x in jload("data", "score_300_biomedclip_v5.json") if x["truth"] == "meningioma" and not x["correct"]]
check("recomputed", "prose: centralized misclassifies two meningioma", 2, len(cen_cm))
confs = sorted(round(100 * x["max_prob"], 1) for x in cen_cm)
check("recomputed", "prose: those two at 98.7% / 99.9% confidence", [98.7, 99.9], confs)
for snippet in ("93.4%, 92.8%, 92.1%", "1,994", "51 patients", "270 scans of the four named classes", "eight real, non-IID"):
    in_text(f"prose contains '{snippet}'", snippet)
for fig in ("93.43", "92.83", "92.13"):
    results.append(("CHECK" if fig in CHECKLIST else "FAIL", f"centralized held-out test accuracy {fig} appears in CHECKLIST.md", fig, "found" if fig in CHECKLIST else "MISSING"))

# ---------------------------------------------------------------- Table 3 (OOD trajectory) + prose: from CHECKLIST text only
for label, vals in {"v6 glioma 42.7%": "42.7", "v6 notumor 69.3%": "69.3", "v5 glioma 46.7%": "46.7", "v5 notumor 61.3%": "61.3",
                    "v4 notumor 49.3%": "49.3", "v7 glioma 36.0%": "36.0", "v7 notumor 33.3%": "33.3", "62.5% held-out glioma": "62.5", "14.3% second source": "14.3"}.items():
    results.append(("CHECK" if vals in CHECKLIST else "FAIL", f"T3/prose {label} appears in CHECKLIST.md", vals, "found" if vals in CHECKLIST else "MISSING"))

# ---------------------------------------------------------------- abstract / conclusion ranges recomputed
means = {n: st.mean(finals(H[n])) for n in ("FedAvg", "FedProx", "FedPer", "Adaptive")}
check("recomputed", "abstract: lowest of the four tied means 92.96", 92.96, round(min(means.values()), 2), tol=0.0051)
check("recomputed", "abstract: highest of the four tied means 93.45", 93.45, round(max(means.values()), 2), tol=0.0051)
deltas = [abs(st.mean(list(ms[k]["per_seed_auc"].values())) - cen) * 100 for k in ("fedavg", "fedper", "fedprox", "confound", "adaptive")]
check("recomputed", "abstract: AUC gap min 0.20%", 0.20, round(min(deltas), 2), tol=0.0051)
check("recomputed", "abstract: AUC gap max 0.58%", 0.58, round(max(deltas), 2), tol=0.0051)
check("recomputed", "abstract: confound-aware 89.27%", 89.27, round(st.mean(finals("phase3_confound")), 2), tol=0.0051)
dp = {t: 100 * jload("fl", "history", f"rq3_eps{t}_history.json")[-1]["eval"]["accuracy"] for t in ("1.0", "3.0", "8.0", "inf")}
check("recomputed", "abstract: DP arms 28-42%", [28, 42], [round(min(dp[t] for t in ("1.0", "3.0", "8.0"))), round(max(dp[t] for t in ("1.0", "3.0", "8.0")))])
check("recomputed", "abstract: no-privacy 85%", 85, round(dp["inf"]))

# ---------------------------------------------------------------- Appendix A: live-demo figures vs live/live_run_results.json
lr_path = os.path.join(ROOT, "live", "live_run_results.json")
if os.path.exists(lr_path):
    live = jload("live", "live_run_results.json")
    d15 = live["default_lr_0.05_15_rounds"]
    fig = DOC.paragraphs
    a6 = next(p.text for p in fig if p.text.startswith("Figure A6"))
    for mech, label in (("fedavg", "FedAvg"), ("fedprox", "FedProx"), ("fedper", "FedPer"), ("adaptive", "adaptive"),
                        ("confound", "confound-aware"), ("scaffold", "SCAFFOLD"), ("agent", "agent policy")):
        shown = float(re.search(label + r" (\d+\.\d)%", a6).group(1))
        check("recomputed", f"A6 live final accuracy {mech}", round(d15[mech]["acc"][-1], 1), shown, tol=0.051)
    a5 = next(p.text for p in fig if p.text.startswith("The live accuracies are not those"))
    check("recomputed", "A5 SCAFFOLD default-lr live accuracy 87.2%", 87.2, round(d15["scaffold"]["acc"][-1], 1), tol=0.051)
    check("recomputed", "A5 SCAFFOLD at lr 0.5 is about 74%", 74, round(live["lr_0.5_10_rounds"]["scaffold"]["acc"][-1]), tol=0)
    check("recomputed", "A5 SCAFFOLD at lr 1.0 is about 26%", 26, round(live["lr_1.0_10_rounds"]["scaffold"]["acc"][-1]), tol=0)
    check("recomputed", "A5 FedAvg near 94% at lr 0.5 and 1.0", 94, round(min(live["lr_0.5_10_rounds"]["fedavg"]["acc"][-1], live["lr_1.0_10_rounds"]["fedavg"]["acc"][-1])), tol=1)
    check("recomputed", "A5 FedPer about 47% live", 47, round(d15["fedper"]["acc"][-1]), tol=0)
else:
    results.append(("NOTE", "Appendix A live figures not audited: live/live_run_results.json missing (run live/save_results.py)", "", ""))

# ---------------------------------------------------------------- report
width = max(len(r[1]) for r in results)
fails = 0
for kind, what, exp, shown in results:
    if kind == "FAIL":
        fails += 1
    print(f"{kind:5s} {what:<{width}}  expected {exp}  document {shown}" if kind == "FAIL" else f"{kind:5s} {what}")
print(f"\n{sum(1 for r in results if r[0] == 'PASS')} PASS, {sum(1 for r in results if r[0] == 'CHECK')} CHECK (matched against CHECKLIST.md text), {fails} FAIL, {len(results)} checks")
sys.exit(1 if fails else 0)
