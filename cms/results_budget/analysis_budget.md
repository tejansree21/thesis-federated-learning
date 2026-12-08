# CMS study, EXPLORATORY budget check: results

Exploratory: not pre-registered (see `EXPLORATORY_BUDGET.md`). Registered numbers (no suffix) are from `results/`; `_tuned` use a per-method lr and rounds chosen on the local validation rows of tuning split 100. Macro RMSE in log-payment units, mean +- SD over seeds 0 to 4.

## Chosen settings (lowest local-validation macro RMSE)

| set | method | lr | rounds | validation macro RMSE |
|---|---|---|---|---|
| A | fedavg | 0.3 | 100 | 0.2903 |
| A | fedper | 0.03 | 300 | 0.2491 |
| A | scaffold | 0.01 | 300 | 0.2907 |
| A | centralised | 0.01 | 60 epochs | 0.2906 |
| B | fedavg | 0.1 | 300 | 0.2434 |
| B | fedper | 0.03 | 300 | 0.1847 |
| B | scaffold | 0.01 | 300 | 0.2409 |
| B | centralised | 0.01 | 60 epochs | 0.2431 |

## Feature set A, test T1

| method | macro RMSE |
|---|---|
| drg_mean | 0.3003 +- 0.0053 (n=5) |
| local | 0.4642 +- 0.0083 (n=5) |
| centralised | 0.2995 +- 0.0058 (n=5) |
| centralised_tuned | 0.2995 +- 0.0058 (n=5) |
| fedavg | 0.3204 +- 0.0050 (n=5) |
| fedavg_tuned | 0.2999 +- 0.0046 (n=5) |
| fedper | 0.3510 +- 0.0047 (n=5) |
| fedper_tuned | 0.2607 +- 0.0037 (n=5) |
| scaffold | 0.3231 +- 0.0041 (n=5) |
| scaffold_tuned | 0.3088 +- 0.0228 (n=5) |

## Feature set A, test T2

| method | macro RMSE |
|---|---|
| drg_mean | 0.2817 +- 0.0072 (n=5) |
| local | 0.4495 +- 0.0163 (n=5) |
| centralised | 0.2812 +- 0.0077 (n=5) |
| centralised_tuned | 0.2812 +- 0.0077 (n=5) |
| fedavg | 0.2996 +- 0.0053 (n=5) |
| fedavg_tuned | 0.2804 +- 0.0078 (n=5) |
| fedper | 0.3386 +- 0.0151 (n=5) |
| fedper_tuned | 0.2599 +- 0.0089 (n=5) |
| scaffold | 0.3034 +- 0.0097 (n=5) |
| scaffold_tuned | 0.2872 +- 0.0184 (n=5) |

## Feature set A, test T3

| method | macro RMSE |
|---|---|
| drg_mean | 0.3055 +- 0.0015 (n=5) |
| local | 0.4502 +- 0.0089 (n=5) |
| centralised | 0.3067 +- 0.0021 (n=5) |
| centralised_tuned | 0.3067 +- 0.0021 (n=5) |
| fedavg | 0.3248 +- 0.0023 (n=5) |
| fedavg_tuned | 0.3058 +- 0.0012 (n=5) |
| fedper | 0.3513 +- 0.0066 (n=5) |
| fedper_tuned | 0.2667 +- 0.0037 (n=5) |
| scaffold | 0.3268 +- 0.0030 (n=5) |
| scaffold_tuned | 0.3160 +- 0.0248 (n=5) |

## Feature set B, test T1

| method | macro RMSE |
|---|---|
| drg_mean | 0.3003 +- 0.0053 (n=5) |
| local | 0.2801 +- 0.0022 (n=5) |
| centralised | 0.2416 +- 0.0024 (n=5) |
| centralised_tuned | 0.2416 +- 0.0024 (n=5) |
| fedavg | 0.3277 +- 0.0026 (n=5) |
| fedavg_tuned | 0.2431 +- 0.0036 (n=5) |
| fedper | 0.2707 +- 0.0025 (n=5) |
| fedper_tuned | 0.1841 +- 0.0027 (n=5) |
| scaffold | 0.3189 +- 0.0044 (n=5) |
| scaffold_tuned | 0.2413 +- 0.0036 (n=5) |

## Feature set B, test T2

| method | macro RMSE |
|---|---|
| drg_mean | 0.2817 +- 0.0072 (n=5) |
| local | 0.3092 +- 0.0097 (n=5) |
| centralised | 0.2360 +- 0.0081 (n=5) |
| centralised_tuned | 0.2360 +- 0.0081 (n=5) |
| fedavg | 0.3258 +- 0.0052 (n=5) |
| fedavg_tuned | 0.2380 +- 0.0077 (n=5) |
| fedper | 0.2920 +- 0.0088 (n=5) |
| fedper_tuned | 0.2064 +- 0.0068 (n=5) |
| scaffold | 0.3160 +- 0.0033 (n=5) |
| scaffold_tuned | 0.2387 +- 0.0069 (n=5) |

## Feature set B, test T3

| method | macro RMSE |
|---|---|
| drg_mean | 0.3055 +- 0.0015 (n=5) |
| local | 0.2782 +- 0.0024 (n=5) |
| centralised | 0.2470 +- 0.0011 (n=5) |
| centralised_tuned | 0.2470 +- 0.0011 (n=5) |
| fedavg | 0.3300 +- 0.0019 (n=5) |
| fedavg_tuned | 0.2473 +- 0.0024 (n=5) |
| fedper | 0.2712 +- 0.0034 (n=5) |
| fedper_tuned | 0.1898 +- 0.0023 (n=5) |
| scaffold | 0.3217 +- 0.0027 (n=5) |
| scaffold_tuned | 0.2476 +- 0.0028 (n=5) |

## Paired comparisons (difference = first minus second; negative favours the first; 95% bootstrap CI over states)

### Q1 tuned FedAvg vs DRG-mean lookup

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | -0.0004 [-0.0029, +0.0024] | 3/5 | no |
| B | T1 | -0.0572 [-0.0705, -0.0432] | 5/5 | yes |

### Q2 tuned FedAvg vs tuned centralised

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | +0.0004 [-0.0018, +0.0024] | 3/5 | no |
| A | T2 | -0.0008 [-0.0040, +0.0022] | 4/5 | no |
| B | T1 | +0.0015 [-0.0037, +0.0069] | 4/5 | no |
| B | T2 | +0.0020 [-0.0038, +0.0082] | 4/5 | no |

### Q3 tuned FedPer vs tuned FedAvg

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | -0.0391 [-0.0513, -0.0280] | 5/5 | yes |
| A | T2 | -0.0205 [-0.0342, -0.0082] | 5/5 | yes |
| A | T3 | -0.0390 [-0.0524, -0.0270] | 5/5 | yes |
| B | T1 | -0.0590 [-0.0843, -0.0408] | 5/5 | yes |
| B | T2 | -0.0316 [-0.0568, -0.0128] | 5/5 | yes |
| B | T3 | -0.0575 [-0.0858, -0.0387] | 5/5 | yes |

### Q3b registered FedPer vs registered FedAvg (for reference)

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | +0.0306 [+0.0136, +0.0480] | 5/5 | yes |
| A | T2 | +0.0390 [+0.0224, +0.0564] | 5/5 | yes |
| B | T1 | -0.0570 [-0.0908, -0.0335] | 5/5 | yes |
| B | T2 | -0.0338 [-0.0679, -0.0084] | 5/5 | yes |

### Q4 local-only (registered) vs tuned FedAvg

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | +0.1643 [+0.1318, +0.1970] | 5/5 | yes |
| A | T2 | +0.1691 [+0.1390, +0.2003] | 5/5 | yes |
| B | T1 | +0.0370 [+0.0050, +0.0600] | 5/5 | yes |
| B | T2 | +0.0712 [+0.0403, +0.0947] | 5/5 | yes |

### Q5 tuned SCAFFOLD vs tuned FedAvg

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | +0.0089 [+0.0046, +0.0141] | 3/5 | no |
| A | T2 | +0.0068 [+0.0017, +0.0125] | 3/5 | no |
| B | T1 | -0.0018 [-0.0047, +0.0011] | 5/5 | no |
| B | T2 | +0.0007 [-0.0023, +0.0037] | 3/5 | no |

### Effect of tuning: tuned FedAvg minus registered FedAvg

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | -0.0205 [-0.0238, -0.0176] | 5/5 | yes |
| A | T2 | -0.0191 [-0.0215, -0.0169] | 5/5 | yes |
| B | T1 | -0.0846 [-0.0993, -0.0714] | 5/5 | yes |
| B | T2 | -0.0877 [-0.1031, -0.0738] | 5/5 | yes |

### Tuned centralised vs DRG-mean lookup

| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |
|---|---|---|---|---|
| A | T1 | -0.0008 [-0.0045, +0.0033] | 4/5 | no |
| B | T1 | -0.0587 [-0.0702, -0.0469] | 5/5 | yes |

