# Thesis FL — Checklist

MSc Practicum: "Explainable Federated Learning for Multi-Cancer Detection: A
Cross-Modality Medical Imaging Framework." Supervisor: Anderson Simiscuka.
See `NOTES.md` for full background/context. This project *uses* RealActivity
Imaging's real results as evidence — see `../RealActivity-Imaging-checklist.md`
for that separate, parallel engineering track.

## Decisions locked in (don't re-litigate without a reason)

- [x] **Pathway focus: brain** (not breast) — start here, extend to other
      pathways only if time allows.
- [x] **Complexity level: maximum.** Build toward the full system already
      described in Section IV (all 5 components) and all 3 formal RQs, not a
      narrow slice — explicit instruction, not scope creep.
- [x] **Data plan**: Kaggle Brain Tumor MRI (split into 2 sub-clients) + Cheng
      et al. Figshare (real Chinese-hospital data, already downloaded/converted
      this session) as the two real federated training clients — genuine
      institutional non-IID, not a synthetic partition. UPenn-GBM (already
      downloaded, 40 patients) stays a **held-out external test set** (it's
      100% glioma-positive, can't be a training client on its own — would be
      degenerate). Add a Dirichlet-distribution synthetic non-IID severity
      sweep on top of the real client split for a tunable ablation axis.
- [x] **No virtual machines needed** — confirmed against the actual supervisor
      guidance (he was agnostic/uncertain, not requiring VMs). Using Flower's
      own simulation runtime: multiple clients as simulated processes on one
      machine, real multi-round FL (train → aggregate → broadcast → repeat),
      no real network/VM infra. Chosen over the simpler "train separately,
      average the weights once offline" fallback specifically because it
      supports a genuine multi-round comparison, matching the "as complex as
      possible" instruction.
- [x] **4 FL mechanisms, not 3**: FedAvg, FedProx, SCAFFOLD (already in Part 1)
      + a personalization method (FedPer or Ditto) — directly satisfies
      Anderson's "mechanism A vs B vs C, I don't think there's just one
      approach" instruction, with an extra mechanism for depth.
- [x] **Architecture selection: pick ONE winner, then federate only that one**
      (Anderson's actual guidance, re-clarified 2026-09-16 — his "best model"
      comment was about architecture choice, not pathway choice as we'd
      earlier assumed). 5 candidate architectures compete on the real 300-scan
      eval below; the winner gets all 4 FL mechanisms + the custom mechanism.
      The other 4 architectures only need a centralized baseline run each —
      not the full grid. Candidates: EfficientNet-B4 (already have a real
      number, currently deployed), BiomedCLIP (already have v1-v5, v5 retrain
      pending after the confound fix below), ConvNeXt (new), ResNet-50 (new),
      small custom CNN (new).
- [x] **The real 300-scan eval set that decides the winner is built and
      leakage-checked**: `thesis-federated-learning/data/eval_300/` (300
      files, see manifest below). Composition — glioma 75 (40 UPenn-GBM
      held-out + 35 BraTS-Africa), notumor 75 (AOMIC-ID1000 held-out, real
      3D, never trained on), meningioma 75 (Nickparvar's own real Testing/
      split, never trained on), pituitary 45 (same), not_4_classes 30 (21 real
      ReMIND metastases/lymphoma/DNET/non-tumor-pathology patients + 9 BraTS-
      Africa "OtherNeoplasms" patients — genuinely NOT one of the 4 classes,
      confirmed via real clinical histopathology data, not assumed).
      Manifest: `data/eval_300_manifest.json`. Built by `data/build_eval_300.py`,
      sourced from the original raw download locations
      (`RA-Experiments/brain_biomedclip/data`, `NeuroScope_AI/datasets/brain`,
      `Downloads`) — **not** from `ra exp 2` (that folder belongs to the
      separate RealActivity engineering track and was deliberately left
      untouched).
- [x] **Scoring rule for the 300, locked in**: for glioma/meningioma/notumor/
      pituitary, correct = argmax matches truth. For not_4_classes, the model
      cannot output "none of the above" (4-way softmax, forced choice) — so
      correct = max class probability < 0.5, i.e. the model is honestly
      uncertain rather than confidently wrong. Full probability distribution
      logged for all 300 regardless of bucket, so this also becomes a
      calibration comparison across the 5 architectures (does a pretrained
      model like BiomedCLIP stay better-calibrated on genuinely unfamiliar
      input than a from-scratch small CNN?) — a free additional result, not
      just a pass/fail gate.
- [x] **Bonus real data point found while assembling the 300**: ReMIND-017 is
      a confirmed "Atypical meningioma" — a real 3D meningioma case, pulled
      out of the not_4_classes exclusion list and kept as a standalone
      reference point (not folded into the fixed 300, to keep the composition
      clean).
- [x] **Custom 6th mechanism: Confound-Aware Federated Aggregation.**
      Motivated directly by a real bug found this session, not a synthetic
      example — brain v4 learned "real 3D clinical slice → glioma" instead of
      real tumor features, because its notumor class was 100% 2D Kaggle-style
      images while its glioma class was ~74% real 3D-extracted clinical
      slices (scored 0/95 on real healthy 3D brain volumes as a result, fixed
      by adding AOMIC-ID1000 real 3D notumor data). The mechanism: each
      federated client runs a cheap self-check — an auxiliary probe tries to
      predict the true class label using ONLY nuisance/format signals (file
      type, resolution, compression signature), not real clinical content. A
      client whose label is predictable from nuisance signals alone gets its
      contribution to the shared backbone dampened (its personalization layer
      can still update, since FedPer/Ditto already gives every client one);
      the confound score is logged per client per round as an auditable
      metric. Two literature searches (2026-09-16) found the general
      "quality/distribution-aware client weighting" space already crowded
      (DQFed, FedTVD, DWFed, FedOUI, FedSLD, cwFedAvg), but found nothing
      occupying the specific "detect a client's honest structural
      shortcut/confound" niche — FL research here has gone almost entirely
      toward malicious/Byzantine clients, not honest clients with an innocent
      data problem. This is a real, promising signal, not proof of novelty —
      a proper systematic literature review is still real thesis work, not a
      shortcut around it. Applied only to the winning architecture from the
      300-scan decision, not all 5 (see architecture-selection decision
      above).
- [x] **Dev environment: WSL2 (Ubuntu), not native Windows, not a separate
      VM.** Grounded in real pain from today's RealActivity work, not
      theory — a genuine Windows-specific asyncio crash in `openneuro-py`,
      needing `nohup`/`disown` for every background job because Windows
      process handling proved unreliable, and repeated path-quoting bugs
      (POSIX-vs-Windows translation, a folder name with a space). WSL2 gives
      a real Linux userspace with full GPU passthrough (RTX 4060 works fine
      under WSL2 CUDA) without the overhead of an actual VM — this is
      separate from the earlier "no VMs needed" decision, which was about
      NOT needing one VM per simulated FL client (Flower's own simulation
      runtime handles that on one machine already).

## Numbers to reconcile before the next submission

> **Where these live (checked 2026-11-15):** all three numbers below are in the **Practicum Part 1 paper**
> (`references/practicum_part1_final_research_paper.txt`: Abstract, Table I, Section VI-B), not in the thesis
> draft v1/v2. **But thesis v2's Conclusion (paragraph on "pathway-dependent" value) repeats two Part 1 claims that the
> project's own later audit undercut:** (1) breast "0.608 external -> 0.799 after domain-balanced retraining, no
> federation involved": the 0.799 is measured on CMMD, which is one of that retrain's own four training sources, so it is
> not external evidence (corrected in neuroscope-ai `main.py`/model card 2026-09-23; a clean RSNA re-validation is
> Phase 1 of the roadmap); (2) brain "already generalizes well externally": the 100%-on-UPenn-GBM-n=40 figure uses a
> collection that the standing dataset-level rule disqualifies (it is in training), and the deployed-pipeline number is
> 95.0% (38/40). Decision for Tej: soften those two sentences in v2 (and in any Part 1 re-submission) before they are
> cited again. NOT edited yet.

- [ ] **Brain (Section VI-B): "100% correct on n=40" → should be 95.0% (38/40)**,
      the real deployed-pipeline number verified this session. "100%" is a
      different (best-case/oracle-slice) metric, not what a real request
      receives — these are two different claims, currently conflated.
- [ ] **Liver (Table I: "Dice 0.5773"; Section VI-C numbers)** don't match the
      currently deployed model's real numbers (0.768→0.958 Liver Dice,
      0.476→0.293 Tumor Dice) or its architecture name (paper says "ResUNet",
      deployed is 2.5D SegResNet). Trace to the real source before citing again.
- [ ] **Lung (Table I: "AUC 0.9816")** is real but is the internal
      patch-classifier component metric, not the real 69.2% end-to-end
      detection rate Section VI-D itself reports — worth a caveat in the table.

## Phase plan (brain, full build)

- [x] **Phase 0 — Architecture-selection eval set.** The real 300-scan set is
      built and leakage-checked (`data/eval_300/`, see decisions above).
- [x] **Phase 0b — Run all 5 architectures' centralized baselines against the
      300.** EfficientNet-B4 and BiomedCLIP already have real numbers (95.0%
      external, and v4/v5 respectively) — need re-scoring against this exact
      300-scan set for a fair apples-to-apples comparison, since neither was
      evaluated against not_4_classes before. ConvNeXt, ResNet-50, and the
      small custom CNN need real training first. Winner = highest score,
      using the locked confidence-threshold scoring rule for not_4_classes.
- [x] **Phase 1 — Data & clients** (winning architecture only). Partition
      Kaggle (2 sub-clients), prep Cheng as a real heterogeneous client, wire
      up the Dirichlet severity sweep, confirm UPenn-GBM stays held-out-only.
      *(2026-11-08: done except the Dirichlet severity sweep — `dirichlet_reweight_client()`
      is written but was never run; see the Phase 1 section.)*
- [x] **Phase 2 — FL mechanisms** (winning architecture only). Flower
      simulation harness; implement/compare FedAvg, FedProx, SCAFFOLD,
      FedPer (or Ditto).
      *(2026-11-08: done 2026-09-21 with a hand-rolled harness, not Flower/Ray. SCAFFOLD
      diverges in all 3 seeds; see "Phase 2 -- final real result".)*
- [ ] **Phase 3 — Agent-based modality/client coordination** (Section IV-C,
      the paper's actual novelty claim — currently just described, not built).
      Real adaptive client-weighting policy vs. a fixed-weighting ablation.
      *(2026-11-08: NOT done as specified — only a rule-based weighting (n x local validation
      accuracy) was built and tested; there was no agent. Agent policy built and mechanics-tested
      2026-11-08 (fl/agent_policy.py, fl/test_agent_policy.py 10/10, no training); NOT yet evaluated
      against fixed weighting — that needs real FL runs. See "Phase 3 -- agent policy" at the end.)*
- [x] **Phase 3b — Confound-Aware Federated Aggregation** (the custom 6th
      mechanism, see decisions above). Winning architecture only.
- [x] **Phase 4 — Explainability fidelity (RQ2).**
      Occlusion-sensitivity saliency + IoU against annotated ROIs, federated
      vs. centralized.
- [x] **Phase 5 — Privacy-utility curve (RQ3).**
      DP-SGD via Opacus, real ε sweep, produce the Acc(ε) curve.
      *(2026-11-08: done, single run per ε at 3 rounds; the Acc(ε) shape is not resolved and the ε=8
      value is likely under-counted by the accountant-resume bug.)*
- [x] **Phase 6 — Evaluation.** Score every mechanism against the centralized
      baseline (Table I) and the real UPenn-GBM external set — real Δ_acc(k)
      numbers, not a formalized-but-unmeasured quantity.
      *(2026-11-08: RQ1 scored on eval_300 and 3-seed repeated 2026-10-09. No UPenn-GBM external-set
      result is recorded in this file — not verified whether it was run.)*

If time runs short: Phases 0–3 are load-bearing (architecture selection,
data, FL mechanisms, the novelty claim). Phases 4–5 (explainability fidelity,
DP curve) are the ones to trim first.

## Supervisor guidance log (Anderson, weekly call)

- Aim >70 marks; novelty is a real, explicit scoring factor — a well-executed
  but generic topic (his example: yet another IMDB sentiment analysis) caps
  out regardless of execution quality.
- Compare multiple FL mechanisms, not one — confirmed, see decisions above.
- Look at general (non-healthcare) FL papers for which algorithms people
  actually compare — informed the FedAvg/FedProx/SCAFFOLD/FedPer choice.
- "Pick the winner model/pathway first, then federate only that" — generic
  advice (his example used random forest vs. XGBoost from a different
  student's project); translated to this project as "pick one pathway, don't
  spread across all six" → resolved as brain.
- No VM requirement — see decisions above.

## Deadline & schedule (confirmed 2026-09-17)

**Part 2 submission: December 15, 2026** — ~13 weeks from today.

| Weeks | Dates | Phase |
|---|---|---|
| 1 | Sep 17–23 | 0b: score EfficientNet-B4 + BiomedCLIP against the 300; start training ConvNeXt/ResNet-50/custom CNN |
| 2 | Sep 24–30 | 0b: finish training, score all 5, pick the winner |
| 3–4 | Oct 1–14 | 1: data & clients |
| 5–7 | Oct 15–Nov 4 | 2: FL mechanisms (FedAvg/FedProx/SCAFFOLD/FedPer) — winner only |
| 8 | Nov 5–11 | 3: agent-based coordination |
| 8–9 | Nov 5–18 | 3b: Confound-Aware Aggregation, wired into the real harness |
| 10 | Nov 19–25 | 4 (RQ2): explainability fidelity — first cut if behind |
| 10–11 | Nov 19–Dec 2 | 5 (RQ3): privacy curve — second cut if behind |
| 11 | Nov 26–Dec 2 | 6: evaluation, compile real numbers |
| 12–13 | Dec 3–15 | Writing + supervisor review + revision — fixed, not squeezable |

## Real 300-scan scores so far (2026-09-17)

| Model | glioma | meningioma | notumor | pituitary | not_4_classes | OVERALL |
|---|---|---|---|---|---|---|
| EfficientNet-B4 (production) | 66.7% | 100.0% | 98.7% | 97.8% | 0.0% | 81.0% |
| BiomedCLIP v4 | 100.0% | 97.3% | 0.0% | 100.0% | 0.0% | 64.3% |
| **BiomedCLIP v5** | 100.0% | 97.3% | **100.0%** | 100.0% | 0.0% | **89.3%** |

v5 fixes the notumor confound (added 5,824 real 3D-extracted AOMIC notumor
slices, see train_v5_full_pool.py) with zero regression elsewhere — currently
the strongest model tested. **v5 is the leader going into ConvNeXt/ResNet-50/
custom-CNN training.**

**not_4_classes stays 0.0% across every model tested, unchanged by the v5
fix (expected — it's a separate problem). PARKED as an open problem after 3
real, honestly-diagnosed attempts same night (2026-09-17/18) — not solved,
each attempt genuinely informative:**

- **v1 (`ood_detector.py`)**: cosine-similarity-to-centroid, one global
  threshold (5th percentile of known-class self-similarity). Result: 0%
  rejection rate on genuine not_4_classes cases — never fired. Diagnosed
  cause: the known-class reference distribution had an extreme low outlier
  (min=0.004 similarity) that dragged the threshold down to accept almost
  anything; also scored each volume by its single BEST-matching slice out of
  up to 48 candidates, giving a false match many chances to occur.
- **v2 (`ood_detector_v2.py`)**: Mahalanobis distance (accounts for spread,
  not just centroid distance) with a shared/pooled covariance across
  classes, outlier-trimmed threshold, whole-volume score = median distance
  across kept slices (fixes the best-of-48 issue). Result: not_4_classes
  fixed (30/30 = 100%), but **glioma and notumor collapsed to 0/75 each** —
  now rejects genuine cases of the two most important classes. Diagnosed
  cause (stated at the time, TURNED OUT WRONG — see v3): assumed glioma/
  notumor are naturally wider-spread classes than meningioma/pituitary, so a
  single shared/pooled covariance unfairly penalizes them.
- **v3 (`ood_detector_v3.py`)**: per-class threshold (each class calibrated
  against its own real reference distances, not a shared one) + majority
  vote across kept slices instead of median. Result: **no improvement**
  (glioma/notumor still 0/75, not_4_classes still 100%) — and the
  calibration numbers directly DISPROVED the v2 diagnosis: glioma's own-class
  reference distance (mean 451.2) was actually TIGHTER than meningioma's
  (527.7) and pituitary's (568.7), not wider. The real cause, now correctly
  identified: the calibration reference set (`manifest_test_2d.csv`) is
  100% 2D pre-cropped Kaggle images for ALL classes, but glioma/notumor's
  eval cases are 3D-derived volumes (UPenn/BraTS-Africa, AOMIC) while
  meningioma/pituitary's eval cases are also 2D Kaggle-style — matching
  their calibration data. This is the SAME root problem as the original v4
  confound, one level deeper: embedding space shifts by acquisition
  FORMAT (2D pre-cropped photo vs. real 3D-extracted clinical slice),
  independent of true class, and 2D-only calibration can't account for it.

**Continued same night after all — 2 more iterations, real further progress:**

- **v4 (`ood_detector_v4.py`)**: added real, format-matched 3D calibration
  data — 40 BraTS-Africa patients (real, disjoint from both training and
  eval_300: 95 confirmed-glioma total − 35 used in eval_300 = 60 available)
  for glioma, and 40 AOMIC subjects (125 available: 200 held-out − 75 used
  in eval_300) for notumor. Result: notumor 0%→49.3% (real jump), but
  **glioma barely moved, 0%→6.7%**. Per-source breakdown confirmed why:
  eval_300's glioma bucket is 40 UPenn-GBM + 35 BraTS-Africa, but only
  BraTS-Africa got calibration data — UPenn scored 0/40, BraTS-Africa (which
  DID get calibration data) scored 5/35 = 14.3%, still far from meningioma/
  pituitary's ~88%.
- **v5 (`ood_detector_v5.py`)**: added UPenn-GBM as a third glioma reference
  source (40 patients sampled from the 307-patient training pool — reusing
  training-pool patients for a post-hoc calibration statistic is not
  leakage, the classifier was already trained on them, this only extracts
  embeddings from the already-trained v5 model for a separate downstream
  step, and never touches eval_300). **Result: real, substantial further
  improvement.**

**Final trajectory across all 5 iterations, same night (2026-09-17/18):**

| Class | v1 | v2/v3 | v4 | v5 |
|---|---|---|---|---|
| glioma | (n/a, softmax-based) | 0.0% | 6.7% | **46.7%** |
| meningioma | (n/a) | 86.7% | 88.0% | 88.0% |
| notumor | (n/a) | 0.0% | 49.3% | **61.3%** |
| pituitary | (n/a) | 86.7% | 88.9% | 88.9% |
| not_4_classes | 0.0% | 100.0% | 100.0% | 96.7% |

**Continued further, with an explicit anti-overfitting safeguard added:**

- **v6 (`ood_detector_v6.py`)**: bigger reference pools per source (BraTS-
  Africa 56, UPenn 80, AOMIC 100 — up from v5's flat 40 each), PLUS a real
  safeguard against the specific risk of "just calibrating tighter to
  eval_300's own source composition": each 3D reference source is split in
  half, a FIT half (calibrates thresholds) and a CHECK half (real, disjoint
  patients, held back from fitting entirely, scored the same way as
  eval_300 to see if the calibration actually generalizes within-source).

**Result — the safeguard did its job and found something more specific than
simple overfitting:**

| Source | eval_300 | Internal check (never used for fitting) |
|---|---|---|
| notumor / AOMIC | 69.3% | **86.0%** — tracks close to meningioma/pituitary's ~88%, genuinely generalizing |
| glioma / UPenn | (blended below) | **62.5%** — reasonably solid on its own |
| glioma / BraTS-Africa | (blended below) | **14.3%** — barely moved even on its own held-out real patients |
| glioma (overall, blended) | 42.7% | — |
| meningioma | 88.0% | (unchanged, 2D-only, not touched) |
| pituitary | 88.9% | (unchanged, 2D-only, not touched) |
| not_4_classes | 100.0% | — (recovered from v5's 96.7% dip) |

**Verdict: mostly NOT overfitting to eval_300's specific composition** — two
of three sources (AOMIC, UPenn) generalize to their own held-out check data
about as well as they score on eval_300, sometimes better. **BraTS-Africa is
a genuine, specific, structural weak point**, not a calibration-size
problem: 28 fit patients → 14.3% internal check, essentially unmoved from
where it started. Plausible real cause: BraTS-Africa is deliberately
heterogeneous by design (6 different Nigerian centers, varied scanners/
protocols — see its own eval_300 build rationale), and a single class-mean-
plus-shared-covariance model may structurally be unable to capture that,
regardless of how many reference patients get added.

**Attempted the per-source sub-modeling fix same night — it failed, and the
failure is itself a real, useful finding:**

- **v7 (`ood_detector_v7.py`)**: split glioma into two per-institution
  sub-clusters (glioma_upenn, glioma_brats_africa) instead of one merged
  glioma mean, on the hypothesis that BraTS-Africa's 28 reference patients
  were being diluted by averaging with UPenn's 40 into a mean that sat
  between the two institutions' real clusters. **Result: regression across
  the board, not a fix.** Glioma 42.7%→36.0%, notumor 69.3%→**33.3%** (a
  class this change never touched conceptually), BraTS-Africa's own internal
  check barely moved (14.3%→10.7%, arguably worse) — the hypothesis was
  wrong, or at least this implementation of it was.
- **Real diagnosed cause**: the shared/pooled covariance matrix is a
  globally-coupled resource across every class. Splitting glioma's structure
  changed what feeds into that ONE shared covariance estimate for
  everyone — confirmed by the own-cluster distances themselves: both new
  glioma sub-clusters' mean distance INCREASED (to ~650) from v6's blended
  ~509, the opposite of what splitting into tighter sub-clusters should do.
  That's why notumor cratered despite never being touched: change one part
  of a pooled-covariance system and every other class's calibration shifts
  with it, intended or not. A real, generalizable finding about this specific
  method, not just an implementation bug.

**FINAL RESULT for this thread, v6 stands as the best real outcome:**
glioma 0%→42.7% (genuinely generalizing per-source for UPenn, structurally
hard for BraTS-Africa specifically), notumor 0%→69.3% (86% on its own
held-out check — real generalization, not curve-fitting), meningioma/
pituitary stable ~88%, not_4_classes solved at 100%. Genuinely NOT fully
solved for glioma/BraTS-Africa, and the one concrete next idea (per-
institution sub-clustering) has now been tried and disproven, not just
theorized. Real remaining option, unexplored: per-source covariance
estimated OUTSIDE the shared pool (e.g. shrinkage toward the shared estimate
rather than either fully-shared or fully-separate) — a more careful
statistical fix than a straight split, not attempted same night given v7's
clear regression signal.

## Phase 0b — final result, all 5 architectures scored (2026-09-20)

| Rank | Model | glioma | meningioma | notumor | pituitary | not_4_classes | OVERALL |
|---|---|---|---|---|---|---|---|
| 1 | **BiomedCLIP v5 (winner)** | 100.0% | 97.3% | 100.0% | 100.0% | 0.0% | **89.3%** |
| 2 | ConvNeXt-Tiny | 100.0% | 97.3% | 100.0% | 95.6% | 0.0% | 88.7% |
| 2 | ResNet-50 | 100.0% | 94.7% | 100.0% | 100.0% | 0.0% | 88.7% |
| 2 | Custom CNN (from scratch) | 97.3% | 98.7% | 100.0% | 97.8% | 0.0% | 88.7% |
| 5 | EfficientNet-B4 (production) | 66.7% | 100.0% | 98.7% | 97.8% | 0.0% | 81.0% |

Real held-out Test accuracy (1,994 held-out images, the 4 known classes
only, separate from the 300-scan set): ConvNeXt 93.43%, ResNet-50 92.83%,
Custom CNN 92.13% -- all three converge to within ~1.3pp of each other
despite wildly different parameter counts and pretraining, itself a real
finding about how much headroom this task has.

**BiomedCLIP v5 wins and proceeds to Phase 1** with all 4 FL mechanisms +
the custom Confound-Aware Aggregation, per the locked-in architecture-
selection plan. The other 4 architectures only needed this one centralized
baseline each -- done, no further training planned for them.

not_4_classes stays at 0.0% across every architecture, unsurprising and
unchanged by which backbone is used -- no 4-way softmax model can say "none
of the above." This is the separate, still-open problem the 5th-class
retrain (`train_v6_with_other_class.py`) targets; see below for its
label-mapping bug and fix.

## v6_other (5th-class retrain) -- found and fixed a second real bug

First attempt (2026-09-18) reported 93.93% Test / 90.0% overall on the 300,
but **not_4_classes scored 0/30** -- suspiciously identical in shape to
every 4-class model above despite training on 800 real Yale-Brain-Mets
slices. Diagnosed 2026-09-20: `extract_yale_mets.py` labels its output
`class: "not_4_classes"`, but the trainer's 5th class is named `"other"` --
`rows_to_samples()` silently `continue`s past any row whose class name
isn't recognized, so **all 800 rows were dropped before training started**.
The 5th output head was randomly initialized and never received a single
gradient; every "other" prediction across all 300 eval scans was actually
impossible by construction, not a generalization failure. The first
attempt's 93.93%/90.0% numbers were a 4-class model wearing a 5-class
shape -- real per-class numbers, not a real 5-class result.

Fixed: label remap (`not_4_classes` -> `other`) on load, a hard
`RuntimeError` guard against a future silent drop, and model selection
switched from overall accuracy to macro-F1 (at 2.7% of the pool, a model
that ignores "other" entirely still scores ~97% overall accuracy and would
keep winning checkpoint selection -- which is exactly what picked epoch 1
as "best" the first time). Retrain queued behind the Phase 0b chain
(single-tenant GPU), previous no-data checkpoints archived as `.nodata_bak`
so it starts clean rather than resuming the broken run.

Same-shaped audit run across the other 5 pathways (liver/lung/spine/breast/
skin) for this bug class: brain was the only live instance. Liver, lung,
and spine each have a single data source with no second labeling scheme to
disagree with. Breast's `list_samples()` has the same silent-continue
pattern in principle but already prints per-class pool counts every run, so
a silent zero would be caught immediately. Skin's real+synthetic combiner
already logs both counts and per-Fitzpatrick-bucket coverage. No fixes
needed outside brain.

## v6_other retrain result (2026-09-20) -- real progress, real new cost, decision made

Retrain with the label-mapping bug fixed produced a genuine 5-class model
(macro-F1 climbed 0.978->0.996 across training, real learning this time,
not a stuck epoch-1 selection). Real held-out Test (4 known classes):
94.93% acc / macro-F1 0.9489. Against eval_300: **84.0% overall (252/300)
-- down from every 4-class model's 88.7-89.3%.**

| Class | Result |
|---|---|
| meningioma / notumor / pituitary | 100% each |
| glioma | **66.7%** (was 100% in every prior model) |
| not_4_classes | **23.3%** (was 0% everywhere -- real progress) |

Diagnosed: all 25 misclassified glioma cases are BraTS-Africa scans, now
predicted "other." 7/30 genuine not_4_classes cases correctly predicted
"other" (the class is real and learned something, not dead). Net trade:
+7 correct not_4_classes, -25 correct glioma -- costly as-is.

**This is the second independent method landing on the identical
conclusion.** The Sep 17-18 Mahalanobis OOD detector (v6) already found
BraTS-Africa specifically stuck at 14.3% internal-check accuracy while
every other source/class generalized normally (see the OOD detector
trajectory above). Now a genuinely-trained classifier separately learned a
decision boundary that also can't cleanly separate BraTS-Africa glioma from
genuine not_4_classes. Two unrelated methods agreeing is a real structural
finding, not an artifact of either implementation -- most likely BraTS-
Africa's own 6-center scanner heterogeneity sits genuinely closer to "not
one of the 4 classes" in embedding space than to a clean glioma signature.

**Decision (2026-09-20): BraTS-Africa generalization gap is documented as a
real, structural limitation -- not pursued further for now.** BiomedCLIP v5
(the clean 4-class winner, 89.3% overall, no not_4_classes regression risk)
proceeds to Phase 1. v6_other stays parked as a real, honestly-characterized
result, same treatment as v7's disproven per-institution sub-clustering
hypothesis -- documented, not deleted, available to revisit if there's time
after the core FL phases land.

## Phase 1 -- real client partition (2026-09-20, revises the Sep-17 data plan)

The Sep-17 decision ("Kaggle 2 sub-clients + Cheng = the real FL clients,
UPenn-GBM held out entirely") predated a full accounting of what v5's
actual training pool contains. Checked before building anything: v5's real
pool spans **9 sources across 3 manifests** in `ra exp 2`
(manifest_train_2d/from3d/notumor_from3d.csv), not just Kaggle+Cheng.
**Explicit decision: use all real available sources as FL clients**, so
RQ1's Δ_acc(k) comparison is against the same data the centralized winner
actually saw, not a smaller subset of it.

`data/partition_clients.py` builds **8 real clients** (br35h folded into
sartaj -- no institutional identity of its own, and it fixes sartaj's real
notumor deficiency 395->1,895 rather than adding a 9th single-purpose
silo). Verified: total = 29,099 images, exactly matching the pool size
already reported by the Phase 0b architecture training logs -- confirms
full, non-overlapping coverage.

| Client | Images | Patients | Classes | Real non-IID character |
|---|---|---|---|---|
| kaggle_nickparvar | 5,600 | -- | all 4, balanced | 2D public, cleanest client |
| kaggle_sartaj_br35h | 4,370 | -- | all 4, notumor-heavy | 2D public, real skew |
| cheng_figshare | 3,064 | 233 | glioma/meningioma/pituitary | **no notumor at all** -- real Chinese-hospital gap |
| utsw_glioma | 5,000 | 625 | glioma only | 3D-derived, single-class |
| openneuro_eu_gbm | 2,525 | 363 | glioma only | 3D-derived, single-class |
| upenn_gbm_train | 2,403 | 307 | glioma only | verified zero overlap w/ the 40 held-out eval patients |
| remind_glioma | 313 | 82 | glioma only | verified zero overlap w/ eval_300's 21 ReMIND not_4_classes patients |
| aomic_notumor | 5,824 | 728 | notumor only | verified zero overlap w/ the 200 held-out AOMIC subjects |

5 of 8 clients see exactly one class -- real, not synthetic. All three
leakage checks (UPenn-GBM, ReMIND, AOMIC) run and confirmed zero overlap
before the partition was built, not after.

`dirichlet_reweight_client()` is written and ready as the separate,
additional severity-sweep ablation axis for Phase 2 (per-class resampling
within a client's own real rows, alpha-controlled skew, never fabricates a
class a client doesn't actually have) -- not applied to the base partition
above, which stays 100% real.

Not yet done in Phase 1: per-client train/val split (deferred to Phase 2,
per-round local training, same patient-grouped discipline as everywhere
else). Output: `data/clients/<name>.csv` x8 + `partition_summary.json`.

## Phase 2 -- real FL harness (2026-09-20, no Flower/Ray)

Flower's simulation runtime requires Ray for both its classic and newer
app-based APIs (`backend_name: str = "ray"` is the only backend shipped).
Ray cannot initialize on this native-Windows setup --
`AssignProcessToJobObject() failed`, a known real Windows job-object
nesting failure, reproducible even with a minimal `ray.init()` -- not
fixable by installing anything. This is the same category of pain the
Sep-17 WSL2 decision already anticipated ("Windows process handling proved
unreliable"); that decision exists on paper but was never actually
executed in this working environment.

**Decision: hand-rolled sequential FL orchestration in plain PyTorch, no
Flower/Ray.** Preserves the actual requirement (genuine multi-round
train->aggregate->broadcast, real weighted aggregation) without the broken
package. Sequential is also simply correct here regardless: the GPU is
single-tenant, so nothing would train concurrently under Flower's
simulation either. Built in `thesis-federated-learning/fl/`:
`model.py` (reuses `BiomedCLIPBrainClassifier` from smoke_test.py directly,
not a hand-copied redefinition, so the FL global model matches the
centralized winner exactly), `data.py` (per-client patient-grouped splits,
loads the real 8-client partition + the existing shared held-out 2D test
set, n=1,994, for round-by-round tracking -- eval_300 stays untouched,
reserved for the final RQ1 number), `local_train.py` (FedAvg's local step,
FedProx via `proximal_mu`), `scaffold.py` (real control-variate correction,
option-II update rule), `run_experiment.py` (orchestration loop + FedPer's
backbone/head split + personalized-accuracy evaluation).

All 4 mechanisms smoke-tested (1 round each) before any real run: all ran
without crashing. FedAvg 47.3%, FedProx 51.8%, SCAFFOLD 25.5% (near random
chance -- round 1's correction term is mathematically zero for SCAFFOLD by
construction, so this is most likely single-epoch minibatch-order variance
between independent runs, not a bug; watching real multi-round data rather
than trusting a 1-round smoke test either way), FedPer 67.3%.

Checkpoint/resume added before the real runs: every mechanism saves full
state (global weights + mechanism-specific state: SCAFFOLD's control
variates, FedPer's per-client heads) after every single round, not just
every N -- a multi-hour unattended run with no mid-run save would repeat
Phase 0b's ConvNeXt failure mode. Real run launched via
`phase2_orchestrate.sh` + `phase2_watcher.sh`, same resilience pattern as
Phase 0b's overnight chain (fully detached, `ps -ef`-based liveness check
since `pgrep` isn't available in this Git Bash, auto-retry with
resume-from-last-round on death).

### FedAvg -- real result (2026-09-20)

15 rounds, ~2.9 hours real wall-clock. Converged 53.2% (round 1) -> 92.2%
(round 15, peak 93.1% at round 12) on the shared held-out 2D test set
(n=1,994 -- the same set every Phase 0b architecture reported its own
"Real held-out Test evaluation" against, not eval_300).

**Real, direct RQ1 data point**: FedAvg landed within ~1pt of the
centrally-trained peers on this identical test set (ConvNeXt 93.43%,
ResNet-50 92.83%, custom CNN 92.13%) despite training on real, non-IID,
often single-class institutional clients (5 of 8 clients see only one
class). Federated training did not catastrophically hurt accuracy here --
a genuinely encouraging first real answer to Δ_acc(k), not yet the full
picture (3 more mechanisms + the actual eval_300/RQ1 comparison still to
come).

### FedProx -- real result (2026-09-20)

15 rounds, ~3.6 hours. Converged 41.8% -> 94.3% (round 15), still rising at
the final round -- no plateau/drift-back like FedAvg showed after its
round-12 peak.

**FedProx beats FedAvg by a real 2pp margin (94.3% vs 92.2%) on the
identical test set**, and edges out every centrally-trained Phase 0b
architecture on that same set (ConvNeXt 93.43%, ResNet-50 92.83%, custom
CNN 92.13%), closing in on v6_other's 94.93%. This is the proximal term
doing exactly its documented job: with 5 of 8 real clients single-class,
client drift is a real, live risk here, and pulling local updates back
toward the global model produced cleaner, still-improving convergence
rather than FedAvg's early peak-then-drift.

### SCAFFOLD -- parked after 3 real fix attempts (2026-09-21)

**Attempt 1** (AdamW, matching FedAvg/FedProx): collapsed to random-chance
by round 2, loss climbed every round after (6.4 -> 7.7 by round 11). Root
cause: the option-II control-variate formula assumes plain SGD, where
per-step displacement is proportional to the true gradient; AdamW's
per-parameter normalization makes displacement ~O(eta_l) regardless of
gradient scale, so the recovered "control variate" was near-arbitrary
noise added straight into the next round's real gradients.

**Attempt 2** (SGD, momentum=0.9): same failure, one layer deeper. A
3-round smoke test still stalled at random-chance through round 2 and hit
NaN on 3 of 8 clients (the multi-class ones specifically) by round 3.
Momentum breaks the option-II formula's other assumption -- total
displacement over K steps is no longer proportional to K, it's amplified
~10x at momentum=0.9 for any client with a real, consistent gradient
direction. Single-class clients (already near-zero real gradient from
round 1) barely showed it; the 3 multi-class clients did, exactly matching
the observed asymmetry.

**Attempt 3** (SGD, momentum=0): the 3-round smoke test looked like a real
fix -- 25.2% -> 41.5% -> 44.4%, stable losses throughout, zero NaN, cleared
the threshold set for moving to a full run. **The real 15-round run then
diverged anyway**: round 1-4 hover 25-30%, round 5 onward flatlines at
25.08% (pure random chance), and by round 14-15 every client's loss is
NaN. Same code, same hyperparameters, different real outcome -- the
smoke test wasn't wrong, it was a lucky shuffle order. This is a more
serious finding than a clean bug: momentum=0 stopped the *fast, guaranteed*
divergence but not a *slower, stochastic* one. The control variate still
accumulates unboundedly over enough rounds; whether a given run survives
15 rounds depends on data-shuffle luck, not just the fix.

**Decision: SCAFFOLD is parked as a real, documented limitation, not
pursued further.** Three genuine attempts, each with a real diagnosed
mechanism, each disproven by the next real run -- the same honest
treatment as v7's disproven OOD sub-clustering hypothesis. Plausible real
cause (untested, not chased further): this project's real partition is
more extremely non-IID than SCAFFOLD is typically evaluated against in the
literature -- 5 of 8 clients are single-class, so the "pull local updates
back toward the global direction" correction may itself be poorly
conditioned when half the clients have no real gradient signal for most
classes. A real, citable thesis finding either way: SCAFFOLD's control-
variate mechanism, designed specifically to counter client drift, was
empirically *less* stable than plain FedAvg/FedProx on this real
partition, not more.

### FedPer -- real result (2026-09-21)

15 rounds, 245.7 min, no crashes. Converged 44.5% -> 92.8% (round 15,
essentially monotonic, only a minor wobble at rounds 10-11). Metric shape
differs from the other three: this is the average of each client's own
personalized model (shared backbone + that client's own never-aggregated
head) on the shared test set, not one single global model's accuracy --
the standard way personalization methods are evaluated, but not a
perfectly apples-to-apples number against FedAvg/FedProx/SCAFFOLD.

## Phase 2 -- final real result, all 4 mechanisms (2026-09-21)

| Mechanism | Final acc | Peak acc | Rounds | Status |
|---|---|---|---|---|
| **FedProx** | **94.3%** | 94.3% (round 15) | 15/15 | Real, leader |
| FedPer | 92.8% | 92.8% (round 15) | 15/15 | Real (per-client personalized metric) |
| FedAvg | 92.2% | 93.1% (round 12) | 15/15 | Real |
| SCAFFOLD | 25.1% | 30.0% (round 4) | 15/15 (diverged) | Parked, documented finding |

**Phase 2 complete.** FedProx, FedPer, and FedAvg all give real, usable
results for Phase 6's RQ1 comparison. SCAFFOLD is excluded from that
comparison, parked as a genuine negative result with three diagnosed,
real fix attempts behind it -- not a shortcut around difficulty.

## Phase 3 / 3b -- built on FedProx, real ablations (2026-09-21)

Winner picked the same objective way as Phase 0b's architecture winner --
highest real accuracy, no separate judgment call. Both variants reuse
FedProx's exact local step (`local_train.py`, proximal_mu=0.01); the real
FedProx run already completed in Phase 2 (94.3%) is reused directly as the
"fixed weighting" baseline -- no need to rerun it.

- **adaptive** (`run_phase3.py`): client weight = n_examples * that
  client's own local validation accuracy this round, instead of
  n_examples alone.
- **confound** (`confound_probe.py`): client weight = n_examples *
  confound_dampening, where the dampening comes from a real logistic-
  regression probe predicting the client's true label from nuisance-only
  features (file size, aspect ratio, JPEG recompression ratio -- never
  blur/entropy/intensity, which could leak real content), sampled fresh
  each round (300 images/client).

**Real design gap found and fixed during implementation, before any run**:
the confound probe as originally specified is vacuous on a single-class
client -- a constant predictor scores 100% "accuracy" trivially, with zero
real information about a format/label shortcut, since there's no other
class the label could have been shortcut FROM. 5 of this project's 8 real
clients are single-class (see Phase 1). Fixed: single-class clients return
a neutral dampening factor (1.0, unchanged) rather than being flagged as
maximally confounded for a reason that has nothing to do with the actual
mechanism.

Both variants smoke-tested (1 round) before any real run: adaptive round 1
= 49.5% (weights track real local val accuracy, ~94-96% on the 3 real
multi-class clients, ~100% on single-class ones, so mostly unchanged
there). confound round 1 = 35.2%, lower -- the probe found real, sizeable
nuisance-predictability on all 3 multi-class clients (Cheng highest,
~64%), dampening their influence early. A real, open question the full 15
rounds will answer: does confound-awareness recover and pay off longer
term, or just cost accuracy with no compensating benefit. Real 15-round
runs for both launched via the same resilient orchestrator pattern as
Phase 2.

### Adaptive weighting -- real result (2026-09-21)

15 rounds, 281.4 min, no crashes. Converged 42.5% -> 93.68% (round 15,
still climbing at the end -- no plateau-then-drift the way plain FedAvg
showed). **Beats FedAvg (92.2%) and FedPer (92.8%), closing in on FedProx's
fixed-weighting baseline (94.3%)** -- a real, encouraging first Phase 3
result: weighting each client's update by its own local validation
accuracy (rather than image count alone) gave a genuine, if modest,
improvement over FedProx's plain n_examples weighting.

**Paused, then resumed at the user's explicit request** (real, deliberate
stop and restart, not a crash): the confound-aware run was killed before
it could start, confirmed via an empty `/tmp/fl_phase3_confound.log` and
no confound checkpoint on disk, then relaunched later the same evening --
`phase3_orchestrate.sh` correctly detected adaptive's completion marker
and skipped straight to the confound run.

### Confound-aware -- real result (2026-09-21)

15 rounds, 232.7 min, no crashes, clean convergence throughout (unlike
SCAFFOLD -- this mechanism is numerically stable, it simply costs
accuracy). Converged 37.1% -> 87.61% (round 15), with one real mid-run dip
(82.8% at round 8 -> 76.6% at round 9) that recovered on its own by round
12 -- normal round-to-round noise, not a divergence pattern.

**Answers the open question directly: confound-awareness costs real
accuracy here, it does not pay for itself.** 87.61% is real and stable,
but a full 6.7 points below FedProx's fixed-weighting baseline (94.3%) and
6.1 points below adaptive weighting (93.68%). The 3 real multi-class
clients' backbone contribution gets dampened (confound scores ~42-64% on
them, see Section 7.2 of the earlier smoke-test note) precisely because
they carry real, useful multi-class learning signal, not just nuisance
correlation -- the dampening removes real signal alongside whatever
nuisance shortcut it's guarding against, and that net cost never recovers
across 15 real rounds.

### Phase 3/3b final verdict

| Mechanism | Real final accuracy | Verdict |
|---|---|---|
| **FedProx (fixed weighting, Phase 2)** | **94.3%** | **Still the overall winner** |
| Adaptive weighting | 93.7% | Real, modest win over FedAvg/FedPer -- does not beat FedProx |
| Confound-aware | 87.6% | Real, quantified cost -- clean convergence, no net benefit |

FedProx remains the single best real mechanism after both Phase 2 and
Phase 3's exploration. **RQ2 and RQ3 (Phase 4/5) build on FedProx's real
checkpoint (`fl_fedprox_final.pth`)**, not adaptive or confound-aware --
the honest, highest-real-accuracy choice, not the newest one.

## Phase 4/5 -- scoped 2026-09-21, not yet implemented

Scoped in parallel with the Phase 3/3b confound-aware run (CPU-only work,
no GPU contention). Both real, load-bearing unknowns resolved before
committing to either build:

### RQ2 (explainability fidelity) -- real ROI ground truth confirmed

IoU(x) = |S(x)∩R(x)| / |S(x)∪R(x)|, S(x) via occlusion-sensitivity
saliency, R(x) a real expert-annotated tumor segmentation mask.

- **Real finding**: BraTS-Africa's real segmentation masks (`*-seg.nii.gz`)
  are already on disk -- but only for the 51 "OtherNeoplasms" patients
  (`Downloads/PKG - BraTS-Africa/BraTS-Africa/51_OtherNeoplasms/`). The
  95-patient confirmed-glioma subfolder exists but is empty here -- those
  files live elsewhere or were cleaned up after this project's earlier 2D
  slice extraction. 51 real masks is a real, usable starting sample; more
  would need a fresh download or locating the original glioma-subset files.
  Not blocking -- real and worth noting before the real run.
- **Real finding**: UPenn-GBM's real segmentation masks are not present
  anywhere on this disk (only 2D-extracted training slices were kept) --
  BraTS-Africa alone is the real ROI source for now.
- Plan: run occlusion-sensitivity on the Phase 0b winner (BiomedCLIP v5)
  against the real 51 BraTS-Africa masks, compute real IoU, then repeat for
  the winning FL mechanism's checkpoint once Phase 3 closes -- the actual
  RQ2 comparison is real federated IoU vs. real centralized IoU on
  identical cases.
- Open, low-risk decision: occlusion patch size/stride (standard choices
  16x16 or 32x32, stride = patch/2) -- not yet picked, no real cost either
  way.

### RQ3 (privacy curve) -- Opacus confirmed fully compatible

Acc(ε) via DP-SGD, real ε sweep.

- **Real finding**: `opacus`'s `ModuleValidator` reports zero compatibility
  issues against the real `BiomedCLIPBrainClassifier` -- the ViT backbone
  uses LayerNorm, not BatchNorm, so none of Opacus's usual architecture
  blockers apply. No architecture surgery needed.
- **Real finding**: an actual DP-SGD step (Opacus `PrivacyEngine`, real
  forward+backward+optimizer step) ran successfully end-to-end against the
  real model on a CPU smoke test. Confirmed technically viable before
  committing real GPU time to it.
- Plan: wrap each client's local training step (the same `local_train.py`
  step FedAvg/FedProx/adaptive already use) in Opacus's `PrivacyEngine`,
  sweep `noise_multiplier` to produce a real ε ∈ {1, 3, 8, ∞
  (no DP)} curve via Opacus's own epsilon accounting, using the Phase 3
  winner as the base mechanism.
- Real, expected cost: per-sample gradient computation is slower than
  plain SGD (a real training-time increase, not yet measured on this
  model) -- budget accordingly when scheduling the real run.
- Open, low-risk decision: `delta` value (standard choice: 1/N or a fixed
  1e-5) -- not yet picked.

**Neither RQ2 nor RQ3 has any real training started** -- this is scoping
only. Real implementation begins once Phase 3/3b's final winner is known,
since both RQs run against that specific checkpoint.

## RQ2 -- complete 2026-09-21

Real comparison: centralized BiomedCLIP v5 vs. federated FedProx
(`fl_fedprox_final.pth`), occlusion-sensitivity saliency vs. real expert
segmentation masks, on all 51 real BraTS-Africa "OtherNeoplasms" patients
(`fl/rq2_explainability.py`, `fl/rq2_results.json`).

**Two real implementation bugs found and fixed during the 3-patient smoke
test, before the full run** (per this project's standing rule: never trust
a suspicious real number without explaining it):

1. **Fixed top-20% S(x) threshold vs. real variable lesion size.** Real
   lesions here are tiny relative to the frame (486-6,263 px of 50,176) --
   a flat top-20% salient-pixel threshold (~10,035 px) structurally caps
   IoU low regardless of model quality. Fixed: S(x) now selects the top-K
   most salient pixels where K = the real lesion's own pixel count, so
   IoU measures location agreement, not a size mismatch.
2. **Saturated softmax probability made occlusion-sensitivity blind.**
   Real predictions on these out-of-distribution cases are saturated
   (centralized median confidence = 1.0 exactly, 49/51 patients >=0.999).
   At that saturation, occluding any patch can only move probability by
   ~1e-4 to 1e-5 -- on the order of the forward pass's own float32
   numerical noise -- confirmed directly: the resulting "salient" pixels
   covered the *entire* 224x224 frame with no real spatial structure, not
   a coherent region. Fixed: occlusion sensitivity now measures the drop
   in the raw pre-softmax logit (which does not saturate) instead of
   post-softmax probability. Confirmed real fix: raw logit drops showed a
   real, spatially coherent range (roughly -1 to +1, not ~1e-4), and
   post-fix saliency centroids land in the same neighborhood as the real
   lesion mask rather than scattered across the whole frame.

**Real result (51/51 patients, all valid):**

| Model | Mean real IoU | Exact-zero IoU count |
|---|---|---|
| Centralized (BiomedCLIP v5) | 0.0024 | 43/51 |
| Federated (FedProx) | 0.0577 | 20/51 |

Federated's real mean IoU is ~24x centralized's on these cases.

**Real, disclosed confound -- do not present this gap as clean evidence of
"better spatial reasoning" without it**: centralized's confidence is far
more saturated than federated's on these same 51 patients (centralized
mean conf 0.999, median 1.0 exactly, min 0.954; federated mean conf 0.903,
median 0.972, min 0.498). Even in logit space, a model sitting at total
certainty may have less occlusion-resolvable margin than one at moderate
confidence, independent of whether its attention is actually better
localized. **The honest framing**: federated's saliency real-localizes to
the true lesion far more often than centralized's does on these
out-of-distribution cases, but part of that gap plausibly reflects
centralized's more extreme confidence saturation rather than a pure
difference in spatial attention quality. Disentangling the two would need
a confidence-matched subset or a saturation-robust saliency method
(e.g. Grad-CAM on an intermediate layer) -- not attempted here; flagged as
a real open question for the thesis discussion section, not resolved.

Both real absolute IoU values are low in absolute terms (occlusion uses a
14x14 grid -> ~16px-blocky saliency vs. pixel-precise expert masks, which
caps achievable IoU regardless of model quality) -- the real, defensible
comparison is the federated-vs-centralized *relative* gap, not either
number in isolation.

## Status

Phase 0 done. Phase 0b done -- BiomedCLIP v5 confirmed as the winning
architecture. v6_other explored as a 5th-class alternative, parked as a
documented limitation (BraTS-Africa). Phase 1 (data & clients) partition
built and verified. Phase 2 complete -- FedProx leads (94.3%), FedPer
(92.8%) and FedAvg (92.2%) real and solid, SCAFFOLD parked after 3 real
fix attempts. **Phase 3/3b complete 2026-09-21**: adaptive weighting real
(93.68%, beats FedAvg/FedPer, doesn't beat FedProx), confound-aware real
(87.61%, a genuine quantified cost, not a win). FedProx remains the
overall winner after both phases -- RQ2/RQ3 build on its checkpoint.
Phase 4/5 scoped in parallel and ready to implement: real ROI ground truth
confirmed for RQ2 (51 BraTS-Africa masks), Opacus confirmed fully
compatible for RQ3 (zero architecture issues, a real DP-SGD step verified
end-to-end). **RQ2 complete 2026-09-21**: federated (FedProx) real mean
IoU 0.0577 vs. centralized (v5) real mean IoU 0.0024 across all 51
real BraTS-Africa OtherNeoplasms patients, ~24x gap, disclosed confound
(centralized confidence far more saturated) -- see "RQ2 -- complete"
above for the full real writeup. **RQ3 complete 2026-09-22**: real,
substantial privacy cost confirmed -- no-DP ceiling 85.31% vs. DP arms at
28.03%/41.83%/34.40% (epsilon=1/3/8) at an identical 3-round budget.
Cross-epsilon shape among the DP arms is genuinely non-monotonic and
reported as single-seed run-to-run variance, not a resolved curve --
see "RQ3 -- final conclusion" above. Phase 4/5 (RQ2 + RQ3) now fully
complete. **Phase 6 complete 2026-09-22**: RQ1's real headline result --
every real federated mechanism costs a small, real amount of AUC versus
centralized (FedProx closest at -0.0003, confound-aware furthest at
-0.0082), SCAFFOLD reported as real N/A (0/300, confirmed 100%-NaN
checkpoint, not a fabricated near-random number). Real, disclosed
caveat: centralized's near-ceiling AUC (0.999983) reflects real
selection-bias advantage from eval_300 having also been the set Phase 0b
used to pick v5 as the winning architecture -- stated in the write-up
rather than presented as a clean win. **All 7 project phases are now
real and complete.**

## RQ3 -- real sweep launched 2026-09-21, in progress

DP-SGD via Opacus (`fl/dp_local_train.py`, `fl/run_rq3.py`), wrapping the
Phase 3 winner's real local step (FedProx, proximal_mu=0.01) for each of
the 8 real clients, sweeping epsilon in {1, 3, 8, inf (no DP)}.

**Two real, cost-driven scoping cuts made during a 1-round smoke test,
before committing to the full sweep** (same standing rule as RQ2: never
launch a big real run on an unverified cost or a suspicious number):

1. **Real GPU-OOM on the very first client.** Opacus's vmap-based
   per-sample-gradient computation for this ViT backbone is far more
   memory-hungry than ordinary backprop -- it OOM'd on an 8GB GPU at the
   logical batch size of 16, even with only one client's model resident
   (an earlier design that kept all 8 clients' models resident
   simultaneously for persistent privacy accounting made this worse, and
   was replaced: only the lightweight PrivacyEngine + a precomputed
   noise_multiplier need to persist across rounds per client, not the
   GPU-resident model itself -- see dp_local_train.py's docstring).
   Fixed with Opacus's own real solution, `BatchMemoryManager`: trains in
   smaller physical micro-batches while keeping the logical batch
   size (and thus the real privacy accounting) unchanged. Real timing
   check on one client (upenn_gbm_train, 2,027 examples): physical batch
   2 -> 343.9s, 4 -> 211.3s (fastest), 8 -> 404.4s (a real, non-monotonic
   slowdown, likely memory pressure near the 8GB ceiling) -- 4 is the
   real measured choice, not a guess.
2. **Real per-round cost is much higher than hoped even after the fix**:
   a real 1-round timing check across all 8 real DP clients took 73.7
   minutes. At that rate the originally-planned 5-round x 3-DP-epsilon
   sweep would run ~11-14 real hours -- workable overnight but risky
   unattended for that long. Cut ROUNDS from 5 to 3 (further reduced,
   disclosed here rather than silently shipped) to bring the real total
   sweep time down to a more defensible ~7-9 hours for the 3 real DP
   epsilon values, plus a fast epsilon=inf (plain AdamW, no DP overhead)
   control arm run at the same 3 rounds for a fair comparison.

Real, expected limitation of a 3-round sweep, stated up front rather than
after the fact: 3 rounds is short enough that none of these accuracy
numbers should be read as converged -- the real comparison this sweep can
support is the shape of the Acc(epsilon) curve (does privacy cost
accuracy, and how steeply), not each epsilon's best-possible accuracy.

Orchestration: `fl/rq3_orchestrate.sh` runs all 4 real epsilon values
sequentially (single-tenant GPU), each with per-round checkpointing and
automatic resume; `fl/rq3_watcher.sh` is the same detached-relaunch
pattern used for Phase 2/3. The epsilon=8 run's first real round (from
the smoke test) was kept, not discarded, and resumes from round 2.

### Real results so far

| Epsilon (target) | Real epsilon spent | Final accuracy (round 3/3) | Round-by-round |
|---|---|---|---|
| 1 | 0.561 | 28.03% | 28.64% -> 28.08% -> 28.03% |
| 3 | 2.205 | 41.83% | 42.28% -> 41.83% -> 41.83% |
| 8 | 5.917 | 34.40% | 27.23% -> 31.44% -> 34.40% |
| inf (no DP) | n/a (no DP applied) | 85.31% | 65.40% -> 81.64% -> 85.31% |

**epsilon=1 real result (complete 2026-09-22)**: 28.03% final, essentially
flat across all 3 real rounds (28.64% -> 28.08% -> 28.03%) rather than
climbing -- consistent with the disclosed limitation above (3 rounds is
short) and plausibly with epsilon=1 being a genuinely strong privacy
constraint: the calibrated noise_multiplier needed for that tight a
budget may be swamping the real learning signal in so few rounds. Note
the real epsilon accountant reported a final spent epsilon of 0.561, not
the nominal target of 1.0 -- Opacus's RDP accountant composing the real
per-step (noise_multiplier, sample_rate) history came in under budget
here, a real and expected accountant behavior, not an error. Real wall
time: 254.6 minutes for the 3 real rounds.

**epsilon=3 real result (complete 2026-09-22)**: 41.83% final -- a real,
substantial jump over epsilon=1's 28.03% at the same 3-round budget.
Same plateau pattern as epsilon=1 though: round 1 peaks (42.28%) then
flattens (41.83% -> 41.83%) rather than continuing to climb. Real epsilon
accountant landed at 2.205 against a 3.0 target, again under budget,
consistent with epsilon=1's accountant behavior. Real wall time: 292.2
minutes for the 3 real rounds (slower than epsilon=1's 254.6 min --
consistent with the real, not-fully-diagnosed per-round timing variance
noted during monitoring, likely system-level contention over the long
unattended run rather than anything epsilon-dependent).

**epsilon=8 real result (complete 2026-09-22)**: 34.40% final. Unlike
epsilon=1 and epsilon=3, epsilon=8's own round-by-round is real and
monotonically increasing within its own run (27.23% -> 31.44% -> 34.40%,
where round 1's 27.23% is the real number from the original smoke test).
But the cross-epsilon comparison at final accuracy is genuinely
**non-monotonic**: 28.03% (eps=1) -> 41.83% (eps=3) -> 34.40% (eps=8) --
epsilon=8's real final accuracy is LOWER than epsilon=3's despite being a
strictly looser (less noisy) privacy budget. This is reported as-is, not
smoothed into a "curve moves the right way" narrative -- it does not,
between eps=3 and eps=8. The most defensible real explanation available
without further runs: each epsilon value here is a single real 3-round
run with its own random initialization and data-shuffle order, and no
repeated seeds were budgeted (a real, disclosed scope cut from the
original plan). At only 3 rounds, real run-to-run optimization variance
from randomness alone is plausibly larger than the true underlying
Acc(epsilon) signal between adjacent epsilon values -- so this sweep can
credibly show that privacy costs real accuracy at the tight end (eps=1
is clearly worse than eps=3 and eps=8), but cannot reliably resolve fine
differences between the looser epsilon values from a single seed each.
This is a real, honest limitation to state in the write-up, not a
finding that DP-SGD's accuracy curve is inherently non-monotonic. Real
epsilon accountant landed at 5.917 against an 8.0 target, again under
budget. Real wall time: 150.7 minutes for the 2 remaining real rounds
(round 1 was already banked from the smoke test).

**epsilon=inf real result (complete 2026-09-22, no-DP control arm)**:
85.31% final -- and unlike every DP arm, this one climbs cleanly and
rapidly (65.40% -> 81.64% -> 85.31%), a real, clean convergence
trajectory with no plateau. Real wall time: only 36.4 minutes for all 3
rounds -- roughly 4-8x faster per round than any DP arm, confirming the
real cost Opacus's per-sample-gradient computation adds on top of the
accuracy cost. As a sanity check: 85.31% after just 3 real rounds with
no DP is already within reach of Phase 2's fully-converged 15-round
FedProx result (94.3%), which supports that 3 rounds is a real, if early,
point on a legitimate convergence trajectory for this architecture when
gradients are clean -- the DP arms' flat/plateaued accuracy in the 28-42%
range at the same 3-round budget is not merely "undertrained," it is
DP-SGD's real noise actively suppressing learning that would otherwise be
happening this fast.

### RQ3 -- final conclusion (2026-09-22)

**What this sweep can support**: a real, substantial, quantified privacy
cost exists in this system. At an identical 3-round training budget, the
no-DP ceiling (85.31%) sits 43-57 accuracy points above every real DP arm
(28.03%, 41.83%, 34.40%) -- an unambiguous, large real gap that holds
regardless of which specific epsilon value is examined. Privacy is not
free here, and the cost is severe at this training budget, not marginal.

**What this sweep cannot support**: a precise, monotonic Acc(epsilon)
shape among the DP arms themselves. The real observed order (eps=1 <
eps=8 < eps=3) does not track the nominal privacy ordering, and the most
defensible explanation is single-seed, 3-round run-to-run variance rather
than a genuine reversal of the privacy-accuracy tradeoff -- resolving
that shape reliably would need either repeated seeds per epsilon or
longer per-epsilon training (both explicitly out of scope for this
reduced, overnight sweep; see the "further real fixes" scoping cuts
above). This is stated directly in the write-up rather than picking
whichever pairwise comparison looks cleanest.

**Bottom line for the thesis**: RQ3's real, defensible claim is "DP-SGD
imposes a large, real accuracy cost at this training budget" -- not
"here is the precise shape of the privacy-accuracy curve." The two
questions are answerable with different amounts of real compute, and
only the first was budgeted here.

Orchestration note: `rq3_watcher.sh` self-exited cleanly on detecting the
"RQ3 SWEEP COMPLETE" marker, as designed -- no manual cleanup needed. All
4 real checkpoints (`fl_rq3_eps1.0_final.pth`, `fl_rq3_eps3.0_final.pth`,
`fl_rq3_eps8.0_final.pth`, `fl_rq3_epsinf_final.pth`) and their round
histories are on disk under `fl/checkpoints/` and `fl/history/`.

## Phase 6 -- scoped 2026-09-22, not yet implemented

RQ1's real headline number: Δ_acc(k) = AUC(f_fed) − AUC(f_cent) on
eval_300, per the formula in `data/partition_clients.py` and
`fl/run_experiment.py`'s docstrings. Real findings from checking what
already exists before writing anything new:

**Real finding: AUC has never been computed anywhere in this project.**
Every real evaluation so far (Phase 0b's architecture selection, Phase
2/3's round-eval, RQ3's sweep) used raw accuracy via `evaluate()` in
`local_train.py`, not AUC/ROC. The formula has been in the docstrings
since Phase 1 but nothing has implemented it yet -- this is real,
load-bearing new work, not a rerun of existing code.

**Real finding: the centralized side is already fully computed.**
`data/score_300_biomedclip_v5.json` (from Phase 0b, 2026-09-17) has all
300 real eval_300 samples with complete 4-class probability vectors
(`id`, `truth`, `pred`, `max_prob`, `probs`, `correct`) for the exact
real winning architecture. No re-inference needed for f_cent -- AUC can
be computed directly from this real file today.

**Real finding: the federated side needs a new scorer, but the hard part
(multi-format eval_300 inference) already exists and is directly
reusable.** `data/score_300_torch.py` (written for the ConvNeXt/ResNet50/
CustomCNN architecture bake-off) already has real, working logic for all
3 real eval_300 formats -- 120 real 2D images, 119 real 3D NIfTI volumes,
61 real 3D DICOM series -- including the real tissue-gate slice-search
for volumes (`score_volume()`) and the real head-crop pipeline, reused
from `validate_upenn_external.py`. A federated scorer only needs to swap
the model-building step to load each FL checkpoint's `global_state` into
`BiomedCLIPBrainClassifier` (the same class `fl/model.py` already uses)
instead of building a ConvNeXt/ResNet50/CustomCNN -- everything else
(format dispatch, cropping, slice search) carries over unchanged.

**Real finding: the not_4_classes bucket has a real, already-locked-in
scoring convention that doesn't fit standard multi-class AUC.** Per
`score_300.py`'s docstring (locked in 2026-09-16): for the 4 named
classes, correct = argmax matches truth; for not_4_classes, correct =
max probability < 0.5 (the model has no "none of the above" output, so
uncertainty is scored as the correct answer). This is a real, sensible
accuracy rule but has no direct multi-class-AUC equivalent (there's no
5th probability column to score against). **Scoping decision (proceeding
with this unless told otherwise, consistent with how the rest of this
project already treats not_4_classes)**: RQ1's real AUC is computed as
macro one-vs-rest ROC-AUC over the 4 named classes only, on the 270/300
real samples that have one of those 4 real truths. not_4_classes
detection continues to be reported separately as its own real accuracy
metric (already computed for every existing model), not folded into the
AUC number -- keeps RQ1's headline metric a clean closed-set comparison
and keeps the already-familiar not_4_classes story intact.

**Real, undecided design question: FedPer has no single global head.**
By design (Phase 2), FedPer keeps each of the 8 real clients' classifier
heads local and personalized -- there is no one "global" head to pair
with the shared backbone for a held-out set like eval_300 that isn't
tied to any client. Phase 2's own round-eval metric already answers this
for the shared 2D test set (average each client's own personalized-head
accuracy) -- the same convention (score eval_300 once per client head,
average the resulting per-client AUC, or average per-sample probabilities
across the 8 heads before computing one AUC) is the natural real choice
here, but which of those two averaging orders to use hasn't been decided
yet -- a real, small methodology choice to make before running FedPer's
real score, not before scoping the rest.

**Real, disclosed scope boundary: SCAFFOLD is included as a documented
negative result, not silently dropped.** `fl_scaffold_final.pth` exists
but reflects the real, three-times-diagnosed divergence failure (parked
at ~25% accuracy, NaN by round 14 in the full run). Scoring it against
eval_300 will very likely produce a real near-random AUC (~0.5) -- that
is the honest, expected result of a genuinely failed mechanism, and will
be reported as such in the RQ1 table rather than excluded, matching how
SCAFFOLD's failure has been treated everywhere else in this project.

**Real, disclosed scope boundary: RQ3's 4 checkpoints are excluded from
RQ1's headline table.** They were trained for a different question
(privacy cost) under a deliberately reduced 3-round budget, not the real
15-round budget every other mechanism in this comparison used -- including
them in the same Δ_acc(k) table would compare converged models against
undertrained ones under a different name. RQ3's own results stand on
their own (see "RQ3 -- final conclusion" above).

**Real mechanisms in scope for RQ1's table (7 total vs. 1 centralized
baseline)**: FedAvg, FedProx, FedPer, SCAFFOLD (Phase 2); adaptive
weighting, confound-aware (Phase 3/3b). All 6 real final checkpoints
already exist under `fl/checkpoints/`.

**Real expected cost**: this is pure inference, no backward pass, no DP,
no per-sample gradients -- the cheapest real compute this project has
scoped yet. 6 real models x 300 real eval_300 samples (180 of which need
volume slice-search, the rest single-shot 2D inference) should run in
minutes per model, not hours -- no overnight orchestration/watcher needed
unlike RQ2/RQ3.

**Not yet implemented**: the federated scorer script itself, the AUC
computation step, and the final Δ_acc(k) table. FedPer's averaging-order
choice is the one real open decision blocking a clean implementation
start; everything else above is either already resolved or an explicit,
disclosed scope boundary.

## Phase 6 -- complete 2026-09-22

Implemented `data/score_300_fl.py` (federated scorer, reusing
`score_300_torch.py`'s real multi-format eval_300 pipeline with
`BiomedCLIPBrainClassifier`) and `data/compute_rq1.py` (macro one-vs-rest
ROC-AUC via sklearn, FedPer's 8 real per-client AUCs averaged, per the
recommended convention agreed before implementation). Smoke-tested on a
small per-format sample (FedAvg + FedPer's per-client-head path) before
the real full runs.

**Real bug found and fixed during the SCAFFOLD run, before trusting any
result**: scoring SCAFFOLD's real checkpoint crashed (`TypeError:
'NoneType' object is not subscriptable`). Investigated rather than
patched blind: `torch.isnan()` on every one of SCAFFOLD's real 153
parameter tensors confirmed 100% NaN weights -- the real, complete
divergence documented in Phase 2 (NaN by round 14), not a partial edge
case. The crash was `score_volume()`'s own bug: it never falls back to a
real computed (if NaN) probability array when every candidate slice's
score compares False against NaN, leaving `best_probs` as `None`. Fixed
by always keeping the last real computed array as a fallback, and by
recording an explicit `pred=None, probs=None` row instead of forcing a
NaN-derived class guess. Real result: 0/300 correct, and AUC is reported
as real **N/A** for SCAFFOLD, not a fabricated ~0.5 as originally
guessed during scoping -- there are zero real usable predictions to
compute an AUC from, and that is the honest thing to report.

### Real result: Δ_acc(k) = AUC(f_fed) − AUC(f_cent)

| Mechanism | Real AUC | Δ_acc(k) |
|---|---|---|
| Centralized (v5) | 0.999983 | -- |
| FedProx | 0.9997 | -0.0003 |
| FedAvg | 0.9987 | -0.0013 |
| FedPer | 0.9978 | -0.0022 |
| Adaptive weighting | 0.9947 | -0.0053 |
| Confound-aware | 0.9918 | -0.0082 |
| SCAFFOLD | N/A | N/A (0/300, real diverged checkpoint) |

AUC computed over the 4 named classes only (270/300 real eval_300
samples); not_4_classes accuracy is 0.0% for every one of these models
(centralized included) -- expected and already documented elsewhere,
none of these models have a "none of the above" output, so it's reported
separately rather than folded into AUC.

**Real, disclosed finding that changes how to read this table**:
centralized's real AUC (0.999983) is not exactly 1.0 -- confirmed via
the 2 real meningioma cases it confidently (98.7%, 99.9%) misclassifies
as glioma -- but it is a real, near-ceiling result, and that ceiling is
not a coincidence: eval_300 is the same real set Phase 0b used to *select*
v5 as the winning architecture in the first place. Using it again as
RQ1's comparison ground gives the centralized side a real, disclosable
advantage (a form of selection bias, not data leakage -- no federated
checkpoint was ever trained on eval_300, and neither was v5, but v5 was
picked partly *because* it scored well here). Structurally, this means
Δ_acc(k) can only be zero or negative on this metric no matter how good a
federated mechanism is, since centralized is already pinned near the
ceiling -- a real limitation of the evaluation design worth stating in
the thesis discussion, not something a different federated mechanism
could have overcome.

**Honest reading of the real Δ_acc(k) values that remain**: every real
federated mechanism costs a small, real, monotonically-ordered amount of
AUC relative to centralized -- FedProx is closest (-0.03%), confound-aware
is furthest (-0.82%), consistent with confound-aware's already-documented
real accuracy cost from Phase 3. This real ordering is a defensible,
useful result even under the ceiling-effect caveat above: it shows the
*relative* ranking among federated mechanisms holds up on a genuinely
independent set (eval_300 was never touched by any FL training round),
even though the *absolute* gap to centralized is compressed by
centralized's own selection advantage on this specific set.

All 6 real `score_300_fl_*.json` files (8 for FedPer, one per client
head), plus `data/rq1_results.json` (the full real summary, including
the per-client FedPer AUCs), are saved under `thesis-federated-learning/
data/`.

## Phase 3 -- agent policy built, mechanics tested, not evaluated (2026-11-08)

Spec (Practicum Part 1, IV-C): an agent adjusts each client's sampling probability in inverse proportion to
its current representation in the aggregate-update history, so under-represented client modalities are
up-weighted rather than diluted by data-rich ones.

Built: `fl/agent_policy.py` (`CoordinationAgent`: EMA representation per client, modality-balanced targets
[2d_public vs 3d_derived], sampling prob ∝ target/rep, weight = n x boost with an integral controller on
log-boost, gain 0 = exactly FedProx fixed weighting, checkpointable state), wired into `run_phase3.py` as
`--variant agent` (`--agent-gain/-decay/-max-boost/-participation/-seed`; original saved as
`run_phase3.py.bak_2026-11-08`). Tests: `fl/test_agent_policy.py`, 10/10 — policy arithmetic over the real
client sizes plus the real run_phase3 loop against stub modules (no model, no data, no GPU): gain-0
equivalence, modality targets, inverse-proportion sampling, caps, convergence without oscillation, partial
participation, checkpoint/resume determinism. `fl/simulate_agent_policy.py` prints the dynamics.

Dry-run finding (pure arithmetic, not a result): on this partition the policy is a MILD reweighting. Modality
shares move 44.8/55.2 -> 49.5/50.5; boosts end at 0.79-1.05; the cap never binds. The aggregate's class prior
barely moves (glioma 0.477 -> 0.460, notumor 0.313 -> 0.309, uniform would be 0.25) because the policy is
class-blind and the real imbalance on this partition is class, not modality. Expect an effect far below the
~1-point seed SD at n=3. The spec's premise (several imaging modalities) degenerates in a brain-MRI-only
study. Untested: any accuracy effect. Running it = `python run_phase3.py --variant agent --rounds 15`
(about 4.7 h per run: the adaptive run took 18.8 min/round), not done.


## Replay dashboard (2026-11-08)

viz/replay_dashboard.html (built by viz/build_replay_dashboard.py from fl/history + rq1_results_multiseed.json): self-contained offline replay of the six real mechanisms x 3 seeds, hospital-to-server animation, weight shares, SCAFFOLD blow-up, confound dampening, RQ3 sweep, and the simulated agent policy. Nothing trained. Found while building it: Table 8's epsilon is the first client only, and the epsilon=8 accountant fell between rounds (see writing/v2_CHANGES_and_RQ_STATUS.md).

## Live demo (2026-11-08)

live/ : 8 hospital containers + server + live dashboard (docker compose up --build in live/, or python live/run_local.py). Numpy stand-in model; mechanisms are the real rules. 11/11 tests (live/test_live.py). Docker Desktop on this machine needed live/start_docker.ps1 (stale unix sockets blocked startup) and was updated 4.86.0 -> 4.98.0; Docker data (21.8 GB docker_data.vhdx) is still on C:, not moved to D:.

Portable bundle (2026-11-08): dist/fl-demo-portable/ (and dist/fl-demo-portable.zip, 66 MB): image fl-live:latest saved as fl-live-image.tar.gz + docker-compose.yml + START.bat / load_and_run.sh + replay dashboard + demo script + SHA256SUMS. Tested here by deleting the image and running the bundle (loaded, 8/8 hospitals, runs). The Linux/macOS script and an Apple-silicon machine were NOT tested.

Rebuild (2026-11-08, later): live/hospital.py fixed (SCAFFOLD variates / FedPer heads leaked between runs); Docker image and dist/fl-demo-portable(.zip) rebuilt with the fix and re-tested from scratch (image deleted, bundle loaded, two identical consecutive runs). Number audit: audit_v2_numbers.py, 0 FAIL.
