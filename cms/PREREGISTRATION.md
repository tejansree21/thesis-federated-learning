# CMS Medicare inpatient payments on fedplug: pre-registration (written 2026-11-23, before any result was produced)

Anything below that is changed after the commit that adds this file is recorded in `cms/DEVIATIONS.md` with the reason. Results are reported whether or not they
support the hypotheses.

## What this is and is not
A **heterogeneity test bench** for fedplug's mechanisms on a real, public, non-image, hospital-side dataset. It is **not** a privacy demonstration (the data is public and
already aggregated), not evidence about real hospital finance systems, and not a transport/deployment test (fedplug runs in-process). Differential privacy is not used.

## Data
CMS "Medicare Inpatient Hospitals - by Provider and Service" (data.cms.gov, public). One row = (hospital, DRG) average for one calendar year.
- **DY2019**: public reference only. Fits the shared preprocessing (DRG vocabulary = top 200 DRGs by row count; scalers for log discharges, log charge, log payment; state and RUCA vocabularies). Never trained or tested on.
- **DY2023**: training, validation and the T1/T2 tests. 146,427 rows, 2,945 hospitals.
- **DY2024**: temporal test (T3). 145,879 rows, 2,906 hospitals.
- Rows are not weighted by discharges. Fee-for-service Medicare only; small cells are suppressed by CMS.

## Task, clients, splits
- Target: log average total payment (standardised by the DY2019 scaler; errors reported in log units, which approximate relative error).
- Clients: the 51 states (50 + DC). Each seed 0 to 4 gives a different split and initialisation.
- Per state and seed: 20% of hospitals (at least one) are held out entirely = **T2, unseen hospitals**. Of the remaining hospitals' DY2023 rows, 15% = **T1, seen hospitals (held-out rows)**; of the rest 10% = local validation (used only by Adaptive weighting and the lr choice); the rest train. **T3** = DY2024 rows of the hospitals that are in the federation (not the T2 hospitals).
- Feature sets: **A** = DRG one-hot (200 + other), log discharges, RUCA one-hot. **A_state** = A + state one-hot (the global model is told the state). **B** = A + log average submitted charge (a strong, hospital-specific predictor).

## Model and training (fixed before any result)
numpy MLP, 64 hidden ReLU units, linear output, MSE, SGD batch 64; 30 rounds x 2 local epochs; FedProx mu = 0.01 (thesis default) for FedProx/Adaptive/Agent; Agent groups = Census region. lr is chosen once from {0.01, 0.03, 0.1} by the lowest pooled local-validation MSE of the centralised model on the seed-0 split, feature set A, and then frozen for every method and set. Centralised and local-only baselines use the same total number of passes (60).
- Mechanisms compared: FedAvg, FedProx, Adaptive, AgentPolicy, FedPer (head = tensors 2 and 3, per-state), SCAFFOLD. **ConfoundAware is excluded**: its probe is defined for a class label and not for a continuous target.
- Baselines: **DRG-mean** (not a learner: per-DRG mean of the pooled training rows; the bar a model must clear), centralised, local-only.
- Evaluation: FedPer is scored with each state's own head, on that state's T1/T2/T3 rows (for T2, the state's head applied to hospitals it never trained on); every other method with the global model.

## Metrics and inference
- **Primary metric: macro RMSE** = mean over states of each state's RMSE in log-payment units (states are the clients, so each counts once). Secondary: pooled RMSE, pooled R^2, mean absolute log error, worst-state RMSE (states with at least 30 test rows).
- Comparisons are **paired by state and seed against FedAvg**. For each comparison: per-state RMSE difference, averaged over the 5 seeds, then a 10,000-resample bootstrap over states for a 95% CI. An effect counts as **supported** only if the CI excludes 0 **and** the sign of the all-state mean difference is the same in at least 4 of the 5 seeds.
- Only H1 is confirmatory. Everything else is exploratory, reported with 95% CIs and labelled exploratory, with no multiplicity adjustment.
- Runs that diverge are reported as diverged, never dropped.

## Hypotheses and what would falsify them
- **H1 (confirmatory).** Feature set A, test T2: FedPer macro RMSE is lower than FedAvg's. Falsified if the CI includes 0, or favours FedAvg, or fewer than 4 of 5 seeds agree.
- **H1b (explains H1).** Feature set A_state: the FedPer-vs-FedAvg gap shrinks by more than half relative to set A, or its CI includes 0. This tests whether personalisation is only substituting for knowing the state. Falsified if the gap persists at more than half its size.
- **H2.** Mechanism ranking (6 mechanisms, by T2 macro RMSE) is stable across sets A and B: Spearman rank correlation >= 0.6. Falsified below 0.6. (With six near-tied methods this is a weak test, and a failure would mostly show that the order is noise.)
- **H3.** Local-only has higher macro RMSE than FedAvg on T1 and T2 for set A (CI excludes 0).
- **H4 (descriptive).** Worst-state RMSE: report mean and range over seeds per mechanism; no inferential claim (a maximum over 51 states does not bootstrap cleanly).
- **H5 (informativeness).** Every learned method beats DRG-mean on T1 macro RMSE for sets A and B. Where one does not, the write-up says it did not beat a lookup table.
- **H6 (descriptive).** T3 error exceeds T1 error for every method (drift between 2023 and 2024); report the size.
- **Null rule.** If no mechanism beats FedAvg by the supported criterion on T1 or T2, the result is reported as a tie, as on the digits demo.

## Not in this pre-registration
By-hospital client split, other years, a second model family, hospital cost-report data (HCRIS). Those would be separate, later, pre-registered additions.

## Reproduction
`python cms/download_cms.py`, `python cms/prepare_cms.py`, `python cms/run_cms.py` (resumable; about 50 minutes of CPU, measured at about 23 s per training run), `python cms/analyze_cms.py`.
