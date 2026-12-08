# CMS inpatient payments on fedplug: results (analysis follows cms/PREREGISTRATION.md)

Runs found: A x 5 seeds, A_state x 5 seeds, B x 5 seeds. Errors are in log-payment units (about relative error: 0.10 is roughly 10%). Lower is better. Mean +- SD over seeds of the macro RMSE (mean over states).

## Feature set A, test T1

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.3003 +- 0.0053 | 0.3301 | 0.748 | 0.531 (range 0.486 to 0.572) | -0.0201 [-0.0237, -0.0168] (5/5 seeds agree) | yes |
| local | 0.4642 +- 0.0083 | 0.3980 | 0.634 | 0.751 (range 0.661 to 0.799) | +0.1438 [+0.1109, +0.1760] (5/5 seeds agree) | yes |
| centralised | 0.2995 +- 0.0058 | 0.3277 | 0.752 | 0.521 (range 0.488 to 0.555) | -0.0209 [-0.0242, -0.0177] (5/5 seeds agree) | yes |
| fedavg | 0.3204 +- 0.0050 | 0.3478 | 0.720 | 0.540 (range 0.505 to 0.592) |  |  |
| fedprox | 0.3209 +- 0.0050 | 0.3483 | 0.719 | 0.541 (range 0.505 to 0.593) | +0.0005 [+0.0005, +0.0006] (5/5 seeds agree) | yes |
| adaptive | 0.3199 +- 0.0050 | 0.3478 | 0.720 | 0.542 (range 0.508 to 0.597) | -0.0005 [-0.0011, +0.0001] (5/5 seeds agree) | no |
| agent | 0.3203 +- 0.0050 | 0.3463 | 0.723 | 0.525 (range 0.482 to 0.572) | -0.0001 [-0.0028, +0.0025] (3/5 seeds agree) | no |
| fedper | 0.3510 +- 0.0047 | 0.3366 | 0.738 | 0.552 (range 0.467 to 0.606) | +0.0306 [+0.0134, +0.0480] (5/5 seeds agree) | yes |
| scaffold | 0.3231 +- 0.0041 | 0.3530 | 0.712 | 0.549 (range 0.512 to 0.603) | +0.0027 [+0.0006, +0.0045] (5/5 seeds agree) | yes |

## Feature set A, test T2

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.2817 +- 0.0072 | 0.3144 | 0.761 | 0.683 (range 0.526 to 0.819) | -0.0179 [-0.0208, -0.0150] (5/5 seeds agree) | yes |
| local | 0.4495 +- 0.0163 | 0.4068 | 0.601 | 0.776 (range 0.688 to 0.878) | +0.1499 [+0.1191, +0.1802] (5/5 seeds agree) | yes |
| centralised | 0.2812 +- 0.0077 | 0.3130 | 0.764 | 0.668 (range 0.589 to 0.773) | -0.0183 [-0.0213, -0.0153] (5/5 seeds agree) | yes |
| fedavg | 0.2996 +- 0.0053 | 0.3314 | 0.735 | 0.675 (range 0.535 to 0.776) |  |  |
| fedprox | 0.3000 +- 0.0054 | 0.3319 | 0.734 | 0.675 (range 0.535 to 0.776) | +0.0005 [+0.0004, +0.0005] (5/5 seeds agree) | yes |
| adaptive | 0.2990 +- 0.0053 | 0.3315 | 0.735 | 0.678 (range 0.539 to 0.774) | -0.0005 [-0.0012, +0.0001] (5/5 seeds agree) | no |
| agent | 0.2999 +- 0.0064 | 0.3297 | 0.738 | 0.663 (range 0.509 to 0.789) | +0.0003 [-0.0022, +0.0027] (2/5 seeds agree) | no |
| fedper | 0.3386 +- 0.0151 | 0.3381 | 0.724 | 0.644 (range 0.541 to 0.786) | +0.0390 [+0.0222, +0.0562] (5/5 seeds agree) | yes |
| scaffold | 0.3034 +- 0.0097 | 0.3365 | 0.727 | 0.709 (range 0.556 to 0.851) | +0.0039 [+0.0027, +0.0051] (4/5 seeds agree) | yes |

## Feature set A, test T3

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.3055 +- 0.0015 | 0.3358 | 0.734 | 0.575 (range 0.563 to 0.595) | -0.0193 [-0.0225, -0.0164] (5/5 seeds agree) | yes |
| local | 0.4502 +- 0.0089 | 0.3863 | 0.648 | 0.677 (range 0.646 to 0.731) | +0.1254 [+0.0947, +0.1572] (5/5 seeds agree) | yes |
| centralised | 0.3067 +- 0.0021 | 0.3349 | 0.735 | 0.574 (range 0.550 to 0.594) | -0.0181 [-0.0201, -0.0162] (5/5 seeds agree) | yes |
| fedavg | 0.3248 +- 0.0023 | 0.3524 | 0.707 | 0.597 (range 0.572 to 0.629) |  |  |
| fedprox | 0.3253 +- 0.0023 | 0.3528 | 0.706 | 0.597 (range 0.572 to 0.630) | +0.0005 [+0.0004, +0.0005] (5/5 seeds agree) | yes |
| adaptive | 0.3248 +- 0.0023 | 0.3529 | 0.706 | 0.600 (range 0.577 to 0.632) | -0.0001 [-0.0006, +0.0005] (2/5 seeds agree) | no |
| agent | 0.3230 +- 0.0026 | 0.3488 | 0.713 | 0.578 (range 0.556 to 0.607) | -0.0018 [-0.0043, +0.0007] (5/5 seeds agree) | no |
| fedper | 0.3513 +- 0.0066 | 0.3364 | 0.733 | 0.524 (range 0.476 to 0.597) | +0.0264 [+0.0092, +0.0442] (5/5 seeds agree) | yes |
| scaffold | 0.3268 +- 0.0030 | 0.3573 | 0.699 | 0.600 (range 0.569 to 0.629) | +0.0020 [+0.0001, +0.0036] (5/5 seeds agree) | yes |

## Feature set A_state, test T1

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.3003 +- 0.0053 | 0.3301 | 0.748 | 0.531 (range 0.486 to 0.572) | -0.0426 [-0.0550, -0.0305] (5/5 seeds agree) | yes |
| local | 0.4569 +- 0.0083 | 0.3920 | 0.645 | 0.737 (range 0.635 to 0.776) | +0.1140 [+0.0847, +0.1419] (5/5 seeds agree) | yes |
| centralised | 0.2595 +- 0.0031 | 0.2947 | 0.799 | 0.415 (range 0.399 to 0.441) | -0.0835 [-0.0990, -0.0691] (5/5 seeds agree) | yes |
| fedavg | 0.3429 +- 0.0081 | 0.3511 | 0.715 | 0.654 (range 0.580 to 0.853) |  |  |
| fedprox | 0.3433 +- 0.0081 | 0.3515 | 0.714 | 0.654 (range 0.580 to 0.853) | +0.0004 [+0.0003, +0.0004] (5/5 seeds agree) | yes |
| adaptive | 0.3428 +- 0.0079 | 0.3509 | 0.715 | 0.654 (range 0.582 to 0.857) | -0.0001 [-0.0009, +0.0007] (3/5 seeds agree) | no |
| agent | 0.3423 +- 0.0077 | 0.3499 | 0.717 | 0.661 (range 0.580 to 0.849) | -0.0006 [-0.0024, +0.0013] (5/5 seeds agree) | no |
| fedper | 0.3461 +- 0.0077 | 0.3355 | 0.740 | 0.536 (range 0.429 to 0.593) | +0.0032 [-0.0104, +0.0173] (4/5 seeds agree) | no |
| scaffold | 0.9249 +- 0.3265 | 0.9042 | -1.074 | 1.145 (range 0.717 to 1.535) | +0.5820 [+0.5592, +0.6030] (5/5 seeds agree) | yes |

## Feature set A_state, test T2

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.2817 +- 0.0072 | 0.3144 | 0.761 | 0.683 (range 0.526 to 0.819) | -0.0433 [-0.0566, -0.0302] (5/5 seeds agree) | yes |
| local | 0.4423 +- 0.0156 | 0.4001 | 0.614 | 0.767 (range 0.680 to 0.876) | +0.1174 [+0.0891, +0.1450] (5/5 seeds agree) | yes |
| centralised | 0.2571 +- 0.0083 | 0.2974 | 0.786 | 0.493 (range 0.411 to 0.583) | -0.0679 [-0.0821, -0.0546] (5/5 seeds agree) | yes |
| fedavg | 0.3249 +- 0.0130 | 0.3492 | 0.705 | 0.718 (range 0.624 to 0.846) |  |  |
| fedprox | 0.3253 +- 0.0130 | 0.3495 | 0.705 | 0.718 (range 0.624 to 0.846) | +0.0003 [+0.0003, +0.0004] (5/5 seeds agree) | yes |
| adaptive | 0.3247 +- 0.0126 | 0.3494 | 0.705 | 0.712 (range 0.615 to 0.849) | -0.0002 [-0.0010, +0.0006] (3/5 seeds agree) | no |
| agent | 0.3247 +- 0.0126 | 0.3479 | 0.707 | 0.729 (range 0.620 to 0.869) | -0.0002 [-0.0021, +0.0016] (3/5 seeds agree) | no |
| fedper | 0.3348 +- 0.0173 | 0.3386 | 0.723 | 0.637 (range 0.515 to 0.794) | +0.0098 [-0.0039, +0.0239] (3/5 seeds agree) | no |
| scaffold | 0.9097 +- 0.3234 | 0.9084 | -1.186 | 1.248 (range 0.808 to 1.598) | +0.5848 [+0.5583, +0.6102] (5/5 seeds agree) | yes |

## Feature set A_state, test T3

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.3055 +- 0.0015 | 0.3358 | 0.734 | 0.575 (range 0.563 to 0.595) | -0.0432 [-0.0558, -0.0310] (5/5 seeds agree) | yes |
| local | 0.4433 +- 0.0071 | 0.3812 | 0.657 | 0.665 (range 0.641 to 0.705) | +0.0946 [+0.0679, +0.1206] (5/5 seeds agree) | yes |
| centralised | 0.2712 +- 0.0055 | 0.3002 | 0.787 | 0.408 (range 0.386 to 0.417) | -0.0775 [-0.0945, -0.0629] (5/5 seeds agree) | yes |
| fedavg | 0.3488 +- 0.0102 | 0.3547 | 0.703 | 0.725 (range 0.559 to 0.958) |  |  |
| fedprox | 0.3491 +- 0.0103 | 0.3551 | 0.702 | 0.725 (range 0.559 to 0.958) | +0.0003 [+0.0003, +0.0004] (5/5 seeds agree) | yes |
| adaptive | 0.3491 +- 0.0102 | 0.3548 | 0.703 | 0.729 (range 0.565 to 0.961) | +0.0003 [-0.0005, +0.0011] (5/5 seeds agree) | no |
| agent | 0.3475 +- 0.0097 | 0.3522 | 0.707 | 0.726 (range 0.550 to 0.953) | -0.0012 [-0.0031, +0.0007] (4/5 seeds agree) | no |
| fedper | 0.3473 +- 0.0062 | 0.3356 | 0.734 | 0.509 (range 0.475 to 0.566) | -0.0015 [-0.0151, +0.0123] (2/5 seeds agree) | no |
| scaffold | 0.9528 +- 0.3263 | 0.9305 | -1.234 | 1.153 (range 0.766 to 1.532) | +0.6041 [+0.5811, +0.6264] (5/5 seeds agree) | yes |

## Feature set B, test T1

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.3003 +- 0.0053 | 0.3301 | 0.748 | 0.531 (range 0.486 to 0.572) | -0.0274 [-0.0523, -0.0052] (5/5 seeds agree) | yes |
| local | 0.2801 +- 0.0022 | 0.2871 | 0.809 | 0.430 (range 0.412 to 0.464) | -0.0476 [-0.0842, -0.0217] (5/5 seeds agree) | yes |
| centralised | 0.2416 +- 0.0024 | 0.2646 | 0.838 | 0.573 (range 0.546 to 0.598) | -0.0861 [-0.1024, -0.0711] (5/5 seeds agree) | yes |
| fedavg | 0.3277 +- 0.0026 | 0.3611 | 0.698 | 0.843 (range 0.827 to 0.860) |  |  |
| fedprox | 0.3281 +- 0.0026 | 0.3616 | 0.698 | 0.844 (range 0.828 to 0.861) | +0.0004 [+0.0004, +0.0004] (5/5 seeds agree) | yes |
| adaptive | 0.3287 +- 0.0028 | 0.3652 | 0.692 | 0.843 (range 0.827 to 0.860) | +0.0010 [-0.0005, +0.0027] (5/5 seeds agree) | no |
| agent | 0.3281 +- 0.0030 | 0.3627 | 0.696 | 0.837 (range 0.823 to 0.854) | +0.0004 [-0.0008, +0.0015] (4/5 seeds agree) | no |
| fedper | 0.2707 +- 0.0025 | 0.2939 | 0.800 | 0.402 (range 0.388 to 0.428) | -0.0570 [-0.0906, -0.0336] (5/5 seeds agree) | yes |
| scaffold | 0.3189 +- 0.0044 | 0.3579 | 0.704 | 0.783 (range 0.755 to 0.801) | -0.0088 [-0.0135, -0.0042] (5/5 seeds agree) | yes |

## Feature set B, test T2

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.2817 +- 0.0072 | 0.3144 | 0.761 | 0.683 (range 0.526 to 0.819) | -0.0441 [-0.0730, -0.0178] (5/5 seeds agree) | yes |
| local | 0.3092 +- 0.0097 | 0.3066 | 0.773 | 0.622 (range 0.523 to 0.715) | -0.0165 [-0.0559, +0.0120] (5/5 seeds agree) | no |
| centralised | 0.2360 +- 0.0081 | 0.2580 | 0.839 | 0.592 (range 0.492 to 0.727) | -0.0897 [-0.1083, -0.0734] (5/5 seeds agree) | yes |
| fedavg | 0.3258 +- 0.0052 | 0.3592 | 0.689 | 0.809 (range 0.756 to 0.917) |  |  |
| fedprox | 0.3262 +- 0.0051 | 0.3597 | 0.688 | 0.810 (range 0.758 to 0.918) | +0.0004 [+0.0004, +0.0005] (5/5 seeds agree) | yes |
| adaptive | 0.3270 +- 0.0054 | 0.3630 | 0.682 | 0.810 (range 0.757 to 0.915) | +0.0012 [-0.0002, +0.0028] (4/5 seeds agree) | no |
| agent | 0.3258 +- 0.0049 | 0.3606 | 0.686 | 0.803 (range 0.751 to 0.911) | -0.0000 [-0.0012, +0.0012] (3/5 seeds agree) | no |
| fedper | 0.2920 +- 0.0088 | 0.3090 | 0.769 | 0.535 (range 0.511 to 0.556) | -0.0338 [-0.0686, -0.0079] (5/5 seeds agree) | yes |
| scaffold | 0.3160 +- 0.0033 | 0.3534 | 0.699 | 0.752 (range 0.710 to 0.846) | -0.0097 [-0.0145, -0.0051] (5/5 seeds agree) | yes |

## Feature set B, test T3

| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |
|---|---|---|---|---|---|---|
| drg_mean | 0.3055 +- 0.0015 | 0.3358 | 0.734 | 0.575 (range 0.563 to 0.595) | -0.0245 [-0.0494, -0.0014] (5/5 seeds agree) | yes |
| local | 0.2782 +- 0.0024 | 0.2834 | 0.811 | 0.426 (range 0.385 to 0.459) | -0.0517 [-0.0893, -0.0260] (5/5 seeds agree) | yes |
| centralised | 0.2470 +- 0.0011 | 0.2719 | 0.826 | 0.617 (range 0.570 to 0.634) | -0.0830 [-0.0992, -0.0685] (5/5 seeds agree) | yes |
| fedavg | 0.3300 +- 0.0019 | 0.3657 | 0.684 | 0.876 (range 0.847 to 0.912) |  |  |
| fedprox | 0.3304 +- 0.0019 | 0.3661 | 0.684 | 0.877 (range 0.848 to 0.912) | +0.0004 [+0.0003, +0.0004] (5/5 seeds agree) | yes |
| adaptive | 0.3313 +- 0.0017 | 0.3700 | 0.677 | 0.875 (range 0.847 to 0.911) | +0.0013 [-0.0004, +0.0030] (5/5 seeds agree) | no |
| agent | 0.3304 +- 0.0020 | 0.3673 | 0.682 | 0.869 (range 0.840 to 0.906) | +0.0004 [-0.0008, +0.0015] (4/5 seeds agree) | no |
| fedper | 0.2712 +- 0.0034 | 0.2941 | 0.796 | 0.404 (range 0.376 to 0.429) | -0.0587 [-0.0941, -0.0354] (5/5 seeds agree) | yes |
| scaffold | 0.3217 +- 0.0027 | 0.3623 | 0.690 | 0.814 (range 0.772 to 0.843) | -0.0082 [-0.0130, -0.0038] (5/5 seeds agree) | yes |

## Pre-registered hypotheses

- **H1 (confirmatory, set A, T2: FedPer < FedAvg):** NOT SUPPORTED (difference +0.0390 [+0.0222, +0.0562], 5/5 seeds agree).
- **H1b (gap shrinks by more than half, or CI includes 0, when the global model is told the state):** SUPPORTED (gap +0.0390 on A, +0.0098 [-0.0039, +0.0239] on A_state); note H1 itself was not supported, so this is interpretive only.
- **H3 (local-only worse than FedAvg, set A, T1 and T2):** SUPPORTED (T1 +0.1438, T2 +0.1499).
- **H2 (mechanism ranking stable across A and B, Spearman >= 0.6):** NOT SUPPORTED (rho = -0.83; six near-tied methods, so this is a weak test).
- **H5 (every learned method beats the DRG-mean lookup on T1 macro RMSE, sets A and B):** NOT SUPPORTED for: A/local (+0.1639 [+0.1309, +0.1975]); A/centralised (-0.0008 [-0.0046, +0.0033]); A/fedavg (+0.0201 [+0.0168, +0.0237]); A/fedprox (+0.0206 [+0.0173, +0.0244]); A/adaptive (+0.0196 [+0.0160, +0.0234]); A/agent (+0.0200 [+0.0166, +0.0237]); A/fedper (+0.0507 [+0.0328, +0.0694]); A/scaffold (+0.0228 [+0.0196, +0.0263]); B/local (-0.0202 [-0.0468, +0.0043]); B/fedavg (+0.0274 [+0.0053, +0.0514]); B/fedprox (+0.0278 [+0.0057, +0.0524]); B/adaptive (+0.0284 [+0.0063, +0.0530]); B/agent (+0.0278 [+0.0058, +0.0520]); B/scaffold (+0.0186 [-0.0021, +0.0414]). Where a method does not beat a lookup table, the write-up must say so.
- **H6 (descriptive, set A, T3 minus T1 macro RMSE, i.e. 2024 vs held-out 2023 rows):** drg_mean +0.0052, local -0.0140, centralised +0.0072, fedavg +0.0044, fedprox +0.0044, adaptive +0.0049, agent +0.0027, fedper +0.0003, scaffold +0.0037.

- **H4 (descriptive):** worst-state RMSE is in the tables above (mean and range over seeds); no inferential claim.

Exploratory: every comparison other than H1 carries no multiplicity adjustment and is labelled exploratory. Diverged runs would show as 'diverged or missing'.
