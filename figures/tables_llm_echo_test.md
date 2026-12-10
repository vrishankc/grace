# GRACE: foundation-model and echo results (test split, admitted stays)

AUROC [95% patient-clustered bootstrap CI]; n = scored stays with a label (positives).

## ED arrival + 6 h

| model | AMI | AHF | AFib | In-hospital death | LVEF < 40% |
|---|---|---|---|---|---|
| Structured (triage, vitals, CC) | 0.803 [0.787, 0.821]<br>n=16,515 (841) | 0.847 [0.836, 0.858]<br>n=16,515 (1,730) | 0.811 [0.797, 0.822]<br>n=16,515 (3,169) | — | — |
| Labs | 0.893 [0.881, 0.907]<br>n=15,989 (809) | 0.880 [0.868, 0.891]<br>n=15,989 (1,689) | 0.738 [0.727, 0.748]<br>n=15,989 (3,086) | — | — |
| ECG intervals | 0.705 [0.681, 0.727]<br>n=14,116 (651) | 0.800 [0.785, 0.813]<br>n=14,116 (1,386) | 0.838 [0.824, 0.852]<br>n=14,116 (2,590) | — | — |
| Structured + labs + ECG | 0.920 [0.910, 0.929]<br>n=16,515 (841) | 0.916 [0.908, 0.924]<br>n=16,515 (1,730) | 0.874 [0.864, 0.884]<br>n=16,515 (3,169) | — | — |
| MedGemma zero-shot | 0.817 [0.778, 0.850]<br>n=3,332 (192) | 0.867 [0.842, 0.886]<br>n=3,332 (370) | 0.635 [0.611, 0.659]<br>n=3,332 (618) | 0.782 [0.734, 0.827]<br>n=3,332 (113) | 0.629 [0.571, 0.694]<br>n=870 (141) |
| Gemma 3 zero-shot | 0.806 [0.768, 0.842]<br>n=3,332 (192) | 0.841 [0.822, 0.861]<br>n=3,332 (370) | 0.660 [0.639, 0.689]<br>n=3,332 (618) | 0.780 [0.748, 0.814]<br>n=3,332 (113) | 0.696 [0.652, 0.744]<br>n=870 (141) |
| MedGemma embedding + LR | 0.902 [0.881, 0.923]<br>n=3,332 (192) | 0.903 [0.883, 0.918]<br>n=3,332 (370) | 0.825 [0.806, 0.843]<br>n=3,332 (618) | 0.885 [0.851, 0.918]<br>n=3,332 (113) | 0.745 [0.696, 0.785]<br>n=870 (141) |
| Gemma 3 embedding + LR | 0.899 [0.878, 0.924]<br>n=3,332 (192) | 0.896 [0.881, 0.910]<br>n=3,332 (370) | 0.825 [0.805, 0.842]<br>n=3,332 (618) | 0.881 [0.843, 0.911]<br>n=3,332 (113) | 0.771 [0.727, 0.807]<br>n=870 (141) |

## ED arrival + 24 h

| model | AMI | AHF | AFib | In-hospital death | LVEF < 40% |
|---|---|---|---|---|---|
| Structured (triage, vitals, CC) | 0.817 [0.801, 0.831]<br>n=18,339 (874) | 0.852 [0.842, 0.862]<br>n=18,339 (1,807) | 0.814 [0.803, 0.826]<br>n=18,339 (3,419) | — | — |
| Labs | 0.899 [0.885, 0.910]<br>n=17,746 (843) | 0.885 [0.875, 0.894]<br>n=17,746 (1,764) | 0.742 [0.730, 0.752]<br>n=17,746 (3,332) | — | — |
| ECG intervals | 0.714 [0.694, 0.733]<br>n=14,545 (659) | 0.802 [0.789, 0.815]<br>n=14,545 (1,402) | 0.838 [0.825, 0.852]<br>n=14,545 (2,640) | — | — |
| Structured + labs + ECG | 0.926 [0.918, 0.935]<br>n=18,339 (874) | 0.916 [0.908, 0.924]<br>n=18,339 (1,807) | 0.870 [0.861, 0.879]<br>n=18,339 (3,419) | — | — |
| MedGemma zero-shot | 0.825 [0.792, 0.857]<br>n=3,428 (180) | 0.865 [0.842, 0.888]<br>n=3,428 (356) | 0.659 [0.638, 0.684]<br>n=3,428 (616) | 0.772 [0.723, 0.824]<br>n=3,417 (101) | 0.666 [0.598, 0.723]<br>n=575 (80) |
| Gemma 3 zero-shot | 0.819 [0.786, 0.859]<br>n=3,428 (180) | 0.854 [0.832, 0.877]<br>n=3,428 (356) | 0.664 [0.639, 0.690]<br>n=3,428 (616) | 0.797 [0.763, 0.828]<br>n=3,417 (101) | 0.719 [0.669, 0.766]<br>n=575 (80) |
| MedGemma embedding + LR | 0.915 [0.894, 0.935]<br>n=3,428 (180) | 0.909 [0.893, 0.929]<br>n=3,428 (356) | 0.825 [0.806, 0.846]<br>n=3,428 (616) | 0.869 [0.829, 0.898]<br>n=3,417 (101) | 0.693 [0.632, 0.756]<br>n=575 (80) |
| Gemma 3 embedding + LR | 0.908 [0.885, 0.930]<br>n=3,428 (180) | 0.898 [0.881, 0.916]<br>n=3,428 (356) | 0.827 [0.809, 0.848]<br>n=3,428 (616) | 0.866 [0.828, 0.896]<br>n=3,417 (101) | 0.688 [0.619, 0.743]<br>n=575 (80) |

## Statistical tests

Paired, patient-clustered bootstrap of the AUROC difference on identical stays; two-sided Wald p from the bootstrap SE; Holm adjustment within each figure (adjusted p drives the stars).

### Embedding + LR minus zero-shot, same model (figure 1)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | MedGemma embedding + LR | MedGemma zero-shot | AMI | 3,332 (192) | 0.085 [0.055, 0.114] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | AHF | 3,332 (370) | 0.036 [0.018, 0.053] | 0.0001 | 0.0003 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | AFib | 3,332 (618) | 0.190 [0.165, 0.217] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | In-hospital death | 3,332 (113) | 0.103 [0.063, 0.147] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | LVEF < 40% | 870 (141) | 0.116 [0.052, 0.171] | 0.0002 | 0.0012 | ** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AMI | 3,332 (192) | 0.093 [0.062, 0.127] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AHF | 3,332 (370) | 0.055 [0.037, 0.075] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AFib | 3,332 (618) | 0.164 [0.136, 0.191] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | In-hospital death | 3,332 (113) | 0.101 [0.065, 0.140] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | LVEF < 40% | 870 (141) | 0.075 [0.025, 0.126] | 0.0056 | 0.0168 | * |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | AMI | 3,428 (180) | 0.089 [0.062, 0.119] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | AHF | 3,428 (356) | 0.044 [0.028, 0.062] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | AFib | 3,428 (616) | 0.166 [0.136, 0.193] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | In-hospital death | 3,417 (101) | 0.097 [0.061, 0.137] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | LVEF < 40% | 575 (80) | 0.027 [-0.053, 0.105] | 0.4932 | 0.7694 |  |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AMI | 3,428 (180) | 0.089 [0.056, 0.122] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AHF | 3,428 (356) | 0.044 [0.026, 0.063] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AFib | 3,428 (616) | 0.163 [0.133, 0.193] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | In-hospital death | 3,417 (101) | 0.069 [0.030, 0.106] | 0.0003 | 0.0014 | ** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | LVEF < 40% | 575 (80) | -0.031 [-0.104, 0.036] | 0.3847 | 0.7694 |  |

### MedGemma minus Gemma 3, same read-out (figure 2)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | AMI | 3,332 (192) | 0.011 [-0.012, 0.037] | 0.3753 | 1.0000 |  |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | AHF | 3,332 (370) | 0.026 [0.010, 0.040] | 0.0008 | 0.0156 | * |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | AFib | 3,332 (618) | -0.025 [-0.044, -0.006] | 0.0108 | 0.1938 |  |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | In-hospital death | 3,332 (113) | 0.002 [-0.052, 0.052] | 0.9532 | 1.0000 |  |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | LVEF < 40% | 870 (141) | -0.067 [-0.121, -0.017] | 0.0120 | 0.2034 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | AMI | 3,332 (192) | 0.003 [-0.006, 0.012] | 0.5141 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | AHF | 3,332 (370) | 0.007 [-0.001, 0.014] | 0.0577 | 0.8660 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | AFib | 3,332 (618) | 0.001 [-0.006, 0.008] | 0.8470 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | In-hospital death | 3,332 (113) | 0.004 [-0.006, 0.014] | 0.4473 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | LVEF < 40% | 870 (141) | -0.026 [-0.053, -0.001] | 0.0528 | 0.8448 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | AMI | 3,428 (180) | 0.006 [-0.019, 0.031] | 0.6294 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | AHF | 3,428 (356) | 0.011 [-0.004, 0.026] | 0.1762 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | AFib | 3,428 (616) | -0.005 [-0.022, 0.016] | 0.6132 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | In-hospital death | 3,417 (101) | -0.025 [-0.079, 0.027] | 0.3468 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | LVEF < 40% | 575 (80) | -0.053 [-0.121, 0.015] | 0.1231 | 1.0000 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | AMI | 3,428 (180) | 0.006 [-0.002, 0.016] | 0.1660 | 1.0000 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | AHF | 3,428 (356) | 0.011 [0.002, 0.019] | 0.0084 | 0.1597 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | AFib | 3,428 (616) | -0.002 [-0.009, 0.005] | 0.6439 | 1.0000 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | In-hospital death | 3,417 (101) | 0.003 [-0.007, 0.015] | 0.5188 | 1.0000 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | LVEF < 40% | 575 (80) | 0.005 [-0.037, 0.050] | 0.8204 | 1.0000 |  |

### LLM run minus the Structured + labs + ECG baseline, on the LLM's stays (figure 3b)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | MedGemma zero-shot | Structured + labs + ECG | AMI | 3,332 (192) | -0.117 [-0.145, -0.088] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma zero-shot | Structured + labs + ECG | AHF | 3,332 (370) | -0.046 [-0.063, -0.029] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma zero-shot | Structured + labs + ECG | AFib | 3,332 (618) | -0.240 [-0.266, -0.216] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 zero-shot | Structured + labs + ECG | AMI | 3,332 (192) | -0.128 [-0.162, -0.097] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 zero-shot | Structured + labs + ECG | AHF | 3,332 (370) | -0.073 [-0.091, -0.053] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 zero-shot | Structured + labs + ECG | AFib | 3,332 (618) | -0.215 [-0.241, -0.186] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | Structured + labs + ECG | AMI | 3,332 (192) | -0.032 [-0.050, -0.014] | 0.0005 | 0.0029 | ** |
| 6h | MedGemma embedding + LR | Structured + labs + ECG | AHF | 3,332 (370) | -0.011 [-0.024, 0.001] | 0.1007 | 0.2014 |  |
| 6h | MedGemma embedding + LR | Structured + labs + ECG | AFib | 3,332 (618) | -0.050 [-0.062, -0.038] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Structured + labs + ECG | AMI | 3,332 (192) | -0.035 [-0.054, -0.017] | 0.0002 | 0.0017 | ** |
| 6h | Gemma 3 embedding + LR | Structured + labs + ECG | AHF | 3,332 (370) | -0.018 [-0.030, -0.006] | 0.0049 | 0.0147 | * |
| 6h | Gemma 3 embedding + LR | Structured + labs + ECG | AFib | 3,332 (618) | -0.051 [-0.064, -0.039] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma zero-shot | Structured + labs + ECG | AMI | 3,428 (180) | -0.119 [-0.146, -0.090] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma zero-shot | Structured + labs + ECG | AHF | 3,428 (356) | -0.054 [-0.072, -0.037] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma zero-shot | Structured + labs + ECG | AFib | 3,428 (616) | -0.211 [-0.237, -0.183] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 zero-shot | Structured + labs + ECG | AMI | 3,428 (180) | -0.125 [-0.157, -0.095] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 zero-shot | Structured + labs + ECG | AHF | 3,428 (356) | -0.065 [-0.085, -0.045] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 zero-shot | Structured + labs + ECG | AFib | 3,428 (616) | -0.207 [-0.234, -0.178] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | Structured + labs + ECG | AMI | 3,428 (180) | -0.029 [-0.046, -0.012] | 0.0007 | 0.0037 | ** |
| 24h | MedGemma embedding + LR | Structured + labs + ECG | AHF | 3,428 (356) | -0.010 [-0.023, 0.004] | 0.1497 | 0.2014 |  |
| 24h | MedGemma embedding + LR | Structured + labs + ECG | AFib | 3,428 (616) | -0.045 [-0.057, -0.031] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Structured + labs + ECG | AMI | 3,428 (180) | -0.036 [-0.055, -0.019] | 0.0001 | 0.0006 | *** |
| 24h | Gemma 3 embedding + LR | Structured + labs + ECG | AHF | 3,428 (356) | -0.021 [-0.035, -0.008] | 0.0022 | 0.0089 | ** |
| 24h | Gemma 3 embedding + LR | Structured + labs + ECG | AFib | 3,428 (616) | -0.043 [-0.055, -0.031] | 0.0000 | 0.0000 | *** |

### Echo model minus the Structured + labs + ECG baseline, same stays (figure 4)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | Echo measurements (XGBoost) | Structured + labs + ECG | AMI | 4,058 (261) | -0.166 [-0.202, -0.133] | 0.0000 | 0.0000 | *** |
| 6h | Echo measurements (XGBoost) | Structured + labs + ECG | AHF | 4,058 (850) | -0.110 [-0.131, -0.092] | 0.0000 | 0.0000 | *** |
| 6h | Echo measurements (XGBoost) | Structured + labs + ECG | AFib | 4,058 (1,176) | -0.023 [-0.046, -0.001] | 0.0433 | 0.0867 |  |
| 6h | EchoCLIP embedding (LR) | Structured + labs + ECG | AMI | 230 (32) | -0.270 [-0.384, -0.147] | 0.0000 | 0.0001 | *** |
| 6h | EchoCLIP embedding (LR) | Structured + labs + ECG | AHF | 230 (47) | -0.291 [-0.411, -0.179] | 0.0000 | 0.0000 | *** |
| 6h | EchoCLIP embedding (LR) | Structured + labs + ECG | AFib | 230 (103) | -0.155 [-0.257, -0.064] | 0.0022 | 0.0086 | ** |
| 24h | Echo measurements (XGBoost) | Structured + labs + ECG | AMI | 4,548 (285) | -0.173 [-0.207, -0.138] | 0.0000 | 0.0000 | *** |
| 24h | Echo measurements (XGBoost) | Structured + labs + ECG | AHF | 4,548 (903) | -0.103 [-0.123, -0.082] | 0.0000 | 0.0000 | *** |
| 24h | Echo measurements (XGBoost) | Structured + labs + ECG | AFib | 4,548 (1,274) | -0.015 [-0.034, 0.005] | 0.1559 | 0.1559 |  |
| 24h | EchoCLIP embedding (LR) | Structured + labs + ECG | AMI | 268 (34) | -0.242 [-0.349, -0.118] | 0.0000 | 0.0001 | *** |
| 24h | EchoCLIP embedding (LR) | Structured + labs + ECG | AHF | 268 (52) | -0.297 [-0.422, -0.177] | 0.0000 | 0.0000 | *** |
| 24h | EchoCLIP embedding (LR) | Structured + labs + ECG | AFib | 268 (112) | -0.122 [-0.210, -0.033] | 0.0079 | 0.0236 | * |

## Echo models vs Structured + labs + ECG on the same stays

| window | echo model | target | n (pos.) | echo AUROC | baseline AUROC |
|---|---|---|---|---|---|
| 6h | Echo measurements (XGBoost) | AMI | 4,058 (261) | 0.702 [0.670, 0.734] | 0.868 [0.844, 0.892] |
| 6h | Echo measurements (XGBoost) | AHF | 4,058 (850) | 0.772 [0.747, 0.794] | 0.882 [0.863, 0.901] |
| 6h | Echo measurements (XGBoost) | AFib | 4,058 (1,176) | 0.817 [0.791, 0.838] | 0.839 [0.819, 0.858] |
| 6h | EchoCLIP embedding (LR) | AMI | 230 (32) | 0.634 [0.526, 0.732] | 0.905 [0.819, 0.971] |
| 6h | EchoCLIP embedding (LR) | AHF | 230 (47) | 0.614 [0.493, 0.727] | 0.904 [0.840, 0.955] |
| 6h | EchoCLIP embedding (LR) | AFib | 230 (103) | 0.652 [0.541, 0.760] | 0.807 [0.725, 0.884] |
| 24h | Echo measurements (XGBoost) | AMI | 4,548 (285) | 0.706 [0.673, 0.739] | 0.879 [0.856, 0.902] |
| 24h | Echo measurements (XGBoost) | AHF | 4,548 (903) | 0.783 [0.760, 0.807] | 0.886 [0.868, 0.904] |
| 24h | Echo measurements (XGBoost) | AFib | 4,548 (1,274) | 0.820 [0.798, 0.842] | 0.835 [0.815, 0.855] |
| 24h | EchoCLIP embedding (LR) | AMI | 268 (34) | 0.657 [0.553, 0.765] | 0.900 [0.821, 0.962] |
| 24h | EchoCLIP embedding (LR) | AHF | 268 (52) | 0.614 [0.502, 0.722] | 0.911 [0.856, 0.953] |
| 24h | EchoCLIP embedding (LR) | AFib | 268 (112) | 0.666 [0.566, 0.764] | 0.787 [0.712, 0.863] |
