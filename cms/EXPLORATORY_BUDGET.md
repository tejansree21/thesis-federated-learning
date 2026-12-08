# CMS study, exploratory follow-up: does the optimisation budget explain the federated-vs-centralised gap? (written 2026-11-23, before it was run)

**Status: EXPLORATORY.** It is not part of the pre-registration (`PREREGISTRATION.md`), which stays as run. It exists because of post-hoc observation 1 in `DEVIATIONS.md`: the
registered runs used one learning rate chosen on the centralised model and a fixed 30 rounds x 2 epochs, which gives FedAvg-style methods far fewer effective optimiser steps
than the 60 centralised epochs. The question: **if each method gets its own tuned learning rate and number of rounds, do the registered conclusions survive?**

## Design
- **Methods tuned:** FedAvg, FedPer, SCAFFOLD (the three that behaved differently in the registered runs; FedProx, Adaptive and AgentPolicy tied with FedAvg to within about 0.001 and are not re-tuned), plus centralised (learning rate only, 60 epochs) for a like-for-like reference.
- **Feature sets:** A and B. A_state is skipped (it is dominated by the unexplained SCAFFOLD failure; that gets its own investigation).
- **Grid:** lr in {0.01, 0.03, 0.1, 0.3}; rounds in {30, 100, 300} (federated), 2 local epochs per round as registered. Validation is recorded at rounds 30, 100 and 300 of a single 300-round run.
- **Selection:** per (feature set, method), the (lr, rounds) with the lowest **macro RMSE on the clients' local validation rows**, which are never test rows. FedPer is validated with each state's own head. Runs that become non-finite are excluded.
- **Tuning split:** split seed **100**, which none of the evaluation seeds (0 to 4) uses. Caveat: rows can still fall in a validation set in the tuning split and a test set in another split, so the hyperparameters are not independent of all test rows. Two numbers per method, so the effect should be small, but it is not zero.
- **Final evaluation:** with the chosen settings, seeds 0 to 4, same splits, metrics and paired bootstrap as the registered analysis (T1, T2, T3). Baselines are the registered DRG-mean and the **registered** centralised and local-only numbers plus the re-tuned centralised.
- **Sanity check before launching:** the new training loop must reproduce the registered FedAvg numbers exactly at lr 0.01 and 30 rounds (set A, seed 0).

## Questions and how they will be read (no thresholds beyond the registered CI rule)
1. Does tuned FedAvg beat the DRG-mean lookup on set A and B T1 macro RMSE (the registered H5, now with tuned budgets)?
2. Is tuned FedAvg within a small margin of tuned centralised? (Reported as a gap with CI, no pass/fail.)
3. Does the registered finding "FedPer is worse than FedAvg on set A and much better on set B" survive tuning?
4. Does local-only still beat FedAvg on set B?
5. Does SCAFFOLD change relative to FedAvg?

If a registered conclusion flips, the thesis must say it was budget-dependent. If it survives, it is stronger. Either way both sets of numbers are reported side by side, labelled registered and exploratory.
