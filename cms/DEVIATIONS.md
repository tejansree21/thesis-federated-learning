# CMS study: deviations and post-hoc observations (2026-11-23)

## Deviations from the pre-registration
None. All 15 runs (feature sets A, A_state, B x seeds 0 to 4) were produced by the code committed with the pre-registration (`da37247`), with the frozen settings
(hidden 64, batch 64, 30 rounds x 2 epochs, FedProx mu 0.01, lr 0.01 chosen by the centralised validation MSE: 0.2690 / 0.2692 / 0.2694 for lr 0.01 / 0.03 / 0.1).
`analyze_cms.py` was written after the runs started but before any result was read, and implements the registered rules; it was exercised only on the first finished
run (seed 0, set A) to catch bugs. One registered rule was implemented as written even though it looks harsh in hindsight (macro RMSE weights every state equally, including
states with a few hundred rows).

## Observations made after seeing the results (NOT pre-registered; treat as hypotheses for a follow-up)
1. **The fixed-budget comparison favours centralised training.** The learning rate was chosen on the centralised model, where the validation MSE was flat across the
   grid. FedAvg-style averaging makes far fewer effective optimiser steps than 60 centralised epochs (an averaged update of ~50 clients is about one client's worth of steps
   per round: a rough count is ~2,700 effective steps versus ~120,000). So "FedAvg is worse than centralised and than the DRG lookup" may partly reflect optimisation budget, not the
   federated setting. A follow-up that tunes lr and rounds per method on the local validation sets would test this.
2. **SCAFFOLD on feature set A_state reaches R^2 of about -1.1** (macro RMSE about 0.91 to 0.95) without producing non-finite weights, so it is not flagged "diverged" by the
   runner's finiteness check. The cause is not investigated. It did not fail on A or B. It should be reported as a failure of that configuration, not hidden.
3. **Feature set A carries almost no signal beyond the DRG.** The per-DRG lookup (not a learner) matches the centralised MLP on T1 (macro RMSE 0.3003 vs 0.2995; difference
   -0.0008, CI [-0.0046, +0.0033]). Mechanism comparisons on set A are therefore comparisons of how closely each method reproduces a lookup table.
4. **Significance versus size.** The paired design gives very narrow CIs, so tiny differences are flagged "supported" (for example FedProx versus FedAvg, +0.0005 in log units,
   about 0.05%). These are statistically detectable and practically negligible.

## Outcome of the exploratory budget check (2026-11-23; not pre-registered, see `EXPLORATORY_BUDGET.md`, `results_budget/analysis_budget.md`)
With a per-method learning rate and number of rounds chosen on local validation rows (tuning split 100), seeds 0 to 4:
- **The FedAvg-vs-centralised gap closes.** Tuned FedAvg minus tuned centralised: A +0.0004 (T1), B +0.0015 (T1), all CIs include 0. Tuning improved FedAvg by 0.02 (set A) and 0.085 (set B) log units over the registered run.
- **Tuned FedAvg beats the DRG lookup on set B** (-0.057, supported) and ties it on set A (-0.0004, CI includes 0), where the model has no signal beyond the DRG.
- **The registered "FedPer is worse than FedAvg on set A" does not survive tuning.** Tuned FedPer minus tuned FedAvg: A -0.039 (T1) and -0.021 (T2), B -0.059 and -0.032, all supported, 5/5 seeds. The registered result (+0.031 / +0.039 on A) was a budget artefact: FedPer was under-trained at lr 0.01 and 30 rounds.
- **Local-only no longer beats FedAvg on set B** once FedAvg is tuned (local minus tuned FedAvg +0.037 T1, +0.071 T2, supported).
- SCAFFOLD vs tuned FedAvg: no reliable difference. FedProx, Adaptive and Agent were not re-tuned (they tied with FedAvg in the registered runs).
- Caveats: hyperparameters were chosen on one tuning split whose rows can overlap other splits' test rows (two scalars per method; effect should be small, not zero); A_state was not re-run; seeds vary init and order only within one split family.
The registered results in `results/` and `analysis.md` stand as pre-registered and are reported as such. The thesis must present both and say which conclusions were budget-dependent: H1 (FedPer worse on A) and the "FedAvg below the lookup" finding were.
