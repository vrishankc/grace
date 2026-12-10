# GRACE: foundation-model and echo results (validation split, admitted stays)

AUROC [95% patient-clustered bootstrap CI]; n = scored stays with a label (positives).

## ED arrival + 6 h

| model | AMI | AHF | AFib | In-hospital death | LVEF < 40% |
|---|---|---|---|---|---|
| Structured (triage, vitals, CC) | 0.813 [0.796, 0.826]<br>n=16,545 (839) | 0.849 [0.839, 0.859]<br>n=16,545 (1,780) | 0.813 [0.800, 0.826]<br>n=16,545 (3,305) | — | — |
| Labs | 0.901 [0.889, 0.912]<br>n=16,040 (819) | 0.892 [0.883, 0.899]<br>n=16,040 (1,744) | 0.731 [0.715, 0.746]<br>n=16,040 (3,202) | — | — |
| ECG intervals | 0.712 [0.694, 0.732]<br>n=14,169 (677) | 0.793 [0.779, 0.811]<br>n=14,169 (1,473) | 0.842 [0.831, 0.855]<br>n=14,169 (2,802) | — | — |
| Radiology text (TF-IDF) | 0.752 [0.727, 0.770]<br>n=11,591 (527) | 0.895 [0.886, 0.904]<br>n=11,591 (1,434) | 0.762 [0.748, 0.776]<br>n=11,591 (2,409) | — | — |
| Structured + labs + ECG | 0.928 [0.919, 0.936]<br>n=16,545 (839) | 0.920 [0.914, 0.927]<br>n=16,545 (1,780) | 0.873 [0.863, 0.883]<br>n=16,545 (3,305) | — | — |
| MedGemma zero-shot | 0.843 [0.810, 0.875]<br>n=3,352 (171) | 0.872 [0.852, 0.894]<br>n=3,352 (332) | 0.642 [0.617, 0.666]<br>n=3,352 (670) | 0.776 [0.731, 0.829]<br>n=3,351 (115) | 0.633 [0.577, 0.690]<br>n=885 (125) |
| Gemma 3 zero-shot | 0.852 [0.824, 0.881]<br>n=3,352 (171) | 0.836 [0.818, 0.858]<br>n=3,352 (332) | 0.669 [0.644, 0.695]<br>n=3,352 (670) | 0.792 [0.755, 0.833]<br>n=3,351 (115) | 0.650 [0.597, 0.704]<br>n=885 (125) |
| MedGemma embedding + LR | 0.895 [0.869, 0.919]<br>n=3,352 (171) | 0.916 [0.898, 0.931]<br>n=3,352 (332) | 0.821 [0.801, 0.839]<br>n=3,352 (670) | 0.887 [0.855, 0.916]<br>n=3,351 (115) | 0.691 [0.636, 0.731]<br>n=885 (125) |
| Gemma 3 embedding + LR | 0.900 [0.878, 0.922]<br>n=3,352 (171) | 0.911 [0.891, 0.928]<br>n=3,352 (332) | 0.822 [0.803, 0.839]<br>n=3,352 (670) | 0.873 [0.835, 0.910]<br>n=3,351 (115) | 0.745 [0.700, 0.781]<br>n=885 (125) |

## ED arrival + 24 h

| model | AMI | AHF | AFib | In-hospital death | LVEF < 40% |
|---|---|---|---|---|---|
| Structured (triage, vitals, CC) | 0.824 [0.806, 0.837]<br>n=18,316 (862) | 0.854 [0.844, 0.863]<br>n=18,316 (1,862) | 0.817 [0.806, 0.827]<br>n=18,316 (3,573) | — | — |
| Labs | 0.906 [0.893, 0.917]<br>n=17,746 (841) | 0.895 [0.885, 0.903]<br>n=17,746 (1,826) | 0.733 [0.718, 0.747]<br>n=17,746 (3,467) | — | — |
| ECG intervals | 0.717 [0.696, 0.736]<br>n=14,544 (683) | 0.795 [0.774, 0.811]<br>n=14,544 (1,493) | 0.843 [0.828, 0.856]<br>n=14,544 (2,845) | — | — |
| Radiology text (TF-IDF) | 0.765 [0.746, 0.786]<br>n=13,472 (561) | 0.897 [0.889, 0.906]<br>n=13,472 (1,529) | 0.769 [0.757, 0.784]<br>n=13,472 (2,694) | — | — |
| Structured + labs + ECG | 0.935 [0.926, 0.944]<br>n=18,316 (862) | 0.921 [0.913, 0.928]<br>n=18,316 (1,862) | 0.872 [0.863, 0.880]<br>n=18,316 (3,573) | — | — |
| MedGemma zero-shot | 0.844 [0.809, 0.875]<br>n=3,447 (159) | 0.859 [0.834, 0.883]<br>n=3,447 (327) | 0.651 [0.628, 0.675]<br>n=3,447 (670) | 0.757 [0.716, 0.808]<br>n=3,433 (107) | 0.545 [0.481, 0.602]<br>n=609 (87) |
| Gemma 3 zero-shot | 0.857 [0.825, 0.885]<br>n=3,447 (159) | 0.849 [0.828, 0.870]<br>n=3,447 (327) | 0.668 [0.643, 0.691]<br>n=3,447 (670) | 0.770 [0.724, 0.816]<br>n=3,433 (107) | 0.645 [0.584, 0.698]<br>n=609 (87) |
| MedGemma embedding + LR | 0.910 [0.883, 0.932]<br>n=3,447 (159) | 0.914 [0.899, 0.931]<br>n=3,447 (327) | 0.820 [0.802, 0.839]<br>n=3,447 (670) | 0.888 [0.863, 0.910]<br>n=3,433 (107) | 0.663 [0.601, 0.716]<br>n=609 (87) |
| Gemma 3 embedding + LR | 0.906 [0.878, 0.928]<br>n=3,447 (159) | 0.907 [0.892, 0.925]<br>n=3,447 (327) | 0.823 [0.803, 0.842]<br>n=3,447 (670) | 0.872 [0.842, 0.899]<br>n=3,433 (107) | 0.707 [0.651, 0.753]<br>n=609 (87) |

## Statistical tests

Paired, patient-clustered bootstrap of the AUROC difference on identical stays; two-sided Wald p from the bootstrap SE; Holm adjustment within each figure (adjusted p drives the stars).

### Embedding + LR minus zero-shot, same model (figure 1)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | MedGemma embedding + LR | MedGemma zero-shot | AMI | 3,352 (171) | 0.052 [0.028, 0.078] | 0.0001 | 0.0009 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | AHF | 3,352 (332) | 0.044 [0.027, 0.063] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | AFib | 3,352 (670) | 0.178 [0.151, 0.205] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | In-hospital death | 3,351 (115) | 0.111 [0.064, 0.156] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | MedGemma zero-shot | LVEF < 40% | 885 (125) | 0.058 [-0.002, 0.127] | 0.0799 | 0.1599 |  |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AMI | 3,352 (171) | 0.048 [0.021, 0.076] | 0.0007 | 0.0036 | ** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AHF | 3,352 (332) | 0.075 [0.060, 0.091] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AFib | 3,352 (670) | 0.153 [0.127, 0.177] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | In-hospital death | 3,351 (115) | 0.081 [0.044, 0.118] | 0.0000 | 0.0002 | *** |
| 6h | Gemma 3 embedding + LR | Gemma 3 zero-shot | LVEF < 40% | 885 (125) | 0.095 [0.040, 0.145] | 0.0005 | 0.0029 | ** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | AMI | 3,447 (159) | 0.066 [0.038, 0.094] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | AHF | 3,447 (327) | 0.055 [0.035, 0.076] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | AFib | 3,447 (670) | 0.168 [0.140, 0.196] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | In-hospital death | 3,433 (107) | 0.131 [0.091, 0.172] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | MedGemma zero-shot | LVEF < 40% | 609 (87) | 0.118 [0.041, 0.196] | 0.0023 | 0.0070 | ** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AMI | 3,447 (159) | 0.050 [0.022, 0.081] | 0.0012 | 0.0047 | ** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AHF | 3,447 (327) | 0.058 [0.042, 0.075] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | AFib | 3,447 (670) | 0.155 [0.129, 0.181] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | In-hospital death | 3,433 (107) | 0.102 [0.064, 0.139] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Gemma 3 zero-shot | LVEF < 40% | 609 (87) | 0.062 [-0.008, 0.131] | 0.0822 | 0.1599 |  |

### MedGemma minus Gemma 3, same read-out (figure 2)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | AMI | 3,352 (171) | -0.010 [-0.035, 0.016] | 0.4621 | 1.0000 |  |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | AHF | 3,352 (332) | 0.036 [0.020, 0.052] | 0.0000 | 0.0002 | *** |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | AFib | 3,352 (670) | -0.026 [-0.045, -0.009] | 0.0048 | 0.0816 |  |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | In-hospital death | 3,351 (115) | -0.016 [-0.061, 0.028] | 0.4812 | 1.0000 |  |
| 6h | MedGemma zero-shot | Gemma 3 zero-shot | LVEF < 40% | 885 (125) | -0.017 [-0.070, 0.032] | 0.4942 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | AMI | 3,352 (171) | -0.006 [-0.014, 0.002] | 0.1702 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | AHF | 3,352 (332) | 0.005 [-0.001, 0.010] | 0.1168 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | AFib | 3,352 (670) | -0.001 [-0.008, 0.006] | 0.7749 | 1.0000 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | In-hospital death | 3,351 (115) | 0.014 [0.002, 0.027] | 0.0270 | 0.3514 |  |
| 6h | MedGemma embedding + LR | Gemma 3 embedding + LR | LVEF < 40% | 885 (125) | -0.054 [-0.083, -0.026] | 0.0003 | 0.0050 | ** |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | AMI | 3,447 (159) | -0.012 [-0.037, 0.014] | 0.3581 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | AHF | 3,447 (327) | 0.010 [-0.007, 0.028] | 0.2361 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | AFib | 3,447 (670) | -0.016 [-0.034, 0.001] | 0.0682 | 0.8183 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | In-hospital death | 3,433 (107) | -0.013 [-0.065, 0.036] | 0.6092 | 1.0000 |  |
| 24h | MedGemma zero-shot | Gemma 3 zero-shot | LVEF < 40% | 609 (87) | -0.100 [-0.170, -0.033] | 0.0033 | 0.0597 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | AMI | 3,447 (159) | 0.004 [-0.005, 0.013] | 0.3932 | 1.0000 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | AHF | 3,447 (327) | 0.007 [0.001, 0.013] | 0.0233 | 0.3264 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | AFib | 3,447 (670) | -0.003 [-0.010, 0.004] | 0.4146 | 1.0000 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | In-hospital death | 3,433 (107) | 0.016 [0.005, 0.028] | 0.0059 | 0.0951 |  |
| 24h | MedGemma embedding + LR | Gemma 3 embedding + LR | LVEF < 40% | 609 (87) | -0.045 [-0.079, -0.011] | 0.0113 | 0.1691 |  |

### LLM run minus the Structured + labs + ECG baseline, on the LLM's stays (figure 3b)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | MedGemma zero-shot | Structured + labs + ECG | AMI | 3,352 (171) | -0.101 [-0.129, -0.076] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma zero-shot | Structured + labs + ECG | AHF | 3,352 (332) | -0.050 [-0.071, -0.033] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma zero-shot | Structured + labs + ECG | AFib | 3,352 (670) | -0.219 [-0.246, -0.193] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 zero-shot | Structured + labs + ECG | AMI | 3,352 (171) | -0.091 [-0.120, -0.063] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 zero-shot | Structured + labs + ECG | AHF | 3,352 (332) | -0.086 [-0.104, -0.068] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 zero-shot | Structured + labs + ECG | AFib | 3,352 (670) | -0.193 [-0.219, -0.167] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | Structured + labs + ECG | AMI | 3,352 (171) | -0.049 [-0.070, -0.032] | 0.0000 | 0.0000 | *** |
| 6h | MedGemma embedding + LR | Structured + labs + ECG | AHF | 3,352 (332) | -0.006 [-0.019, 0.004] | 0.2706 | 0.4479 |  |
| 6h | MedGemma embedding + LR | Structured + labs + ECG | AFib | 3,352 (670) | -0.041 [-0.055, -0.028] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Structured + labs + ECG | AMI | 3,352 (171) | -0.044 [-0.062, -0.027] | 0.0000 | 0.0000 | *** |
| 6h | Gemma 3 embedding + LR | Structured + labs + ECG | AHF | 3,352 (332) | -0.011 [-0.024, 0.000] | 0.0666 | 0.1999 |  |
| 6h | Gemma 3 embedding + LR | Structured + labs + ECG | AFib | 3,352 (670) | -0.040 [-0.054, -0.028] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma zero-shot | Structured + labs + ECG | AMI | 3,447 (159) | -0.101 [-0.133, -0.072] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma zero-shot | Structured + labs + ECG | AHF | 3,447 (327) | -0.062 [-0.084, -0.041] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma zero-shot | Structured + labs + ECG | AFib | 3,447 (670) | -0.215 [-0.242, -0.187] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 zero-shot | Structured + labs + ECG | AMI | 3,447 (159) | -0.089 [-0.121, -0.060] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 zero-shot | Structured + labs + ECG | AHF | 3,447 (327) | -0.073 [-0.093, -0.054] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 zero-shot | Structured + labs + ECG | AFib | 3,447 (670) | -0.198 [-0.225, -0.172] | 0.0000 | 0.0000 | *** |
| 24h | MedGemma embedding + LR | Structured + labs + ECG | AMI | 3,447 (159) | -0.036 [-0.056, -0.016] | 0.0004 | 0.0021 | ** |
| 24h | MedGemma embedding + LR | Structured + labs + ECG | AHF | 3,447 (327) | -0.008 [-0.019, 0.004] | 0.2240 | 0.4479 |  |
| 24h | MedGemma embedding + LR | Structured + labs + ECG | AFib | 3,447 (670) | -0.046 [-0.060, -0.033] | 0.0000 | 0.0000 | *** |
| 24h | Gemma 3 embedding + LR | Structured + labs + ECG | AMI | 3,447 (159) | -0.039 [-0.058, -0.020] | 0.0001 | 0.0003 | *** |
| 24h | Gemma 3 embedding + LR | Structured + labs + ECG | AHF | 3,447 (327) | -0.015 [-0.028, -0.002] | 0.0258 | 0.1030 |  |
| 24h | Gemma 3 embedding + LR | Structured + labs + ECG | AFib | 3,447 (670) | -0.043 [-0.056, -0.030] | 0.0000 | 0.0000 | *** |

### Echo model minus the Structured + labs + ECG baseline, same stays (figure 4)

| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |
|---|---|---|---|---|---|---|---|---|
| 6h | Echo measurements (XGBoost) | Structured + labs + ECG | AMI | 4,145 (254) | -0.182 [-0.220, -0.147] | 0.0000 | 0.0000 | *** |
| 6h | Echo measurements (XGBoost) | Structured + labs + ECG | AHF | 4,145 (880) | -0.094 [-0.113, -0.076] | 0.0000 | 0.0000 | *** |
| 6h | Echo measurements (XGBoost) | Structured + labs + ECG | AFib | 4,145 (1,250) | -0.033 [-0.056, -0.011] | 0.0044 | 0.0107 | * |
| 6h | EchoCLIP embedding (LR) | Structured + labs + ECG | AMI | 319 (31) | -0.387 [-0.524, -0.217] | 0.0000 | 0.0000 | *** |
| 6h | EchoCLIP embedding (LR) | Structured + labs + ECG | AHF | 319 (97) | -0.210 [-0.286, -0.138] | 0.0000 | 0.0000 | *** |
| 6h | EchoCLIP embedding (LR) | Structured + labs + ECG | AFib | 319 (93) | -0.116 [-0.193, -0.037] | 0.0044 | 0.0107 | * |
| 24h | Echo measurements (XGBoost) | Structured + labs + ECG | AMI | 4,635 (272) | -0.197 [-0.232, -0.161] | 0.0000 | 0.0000 | *** |
| 24h | Echo measurements (XGBoost) | Structured + labs + ECG | AHF | 4,635 (931) | -0.095 [-0.113, -0.078] | 0.0000 | 0.0000 | *** |
| 24h | Echo measurements (XGBoost) | Structured + labs + ECG | AFib | 4,635 (1,359) | -0.033 [-0.054, -0.012] | 0.0013 | 0.0051 | ** |
| 24h | EchoCLIP embedding (LR) | Structured + labs + ECG | AMI | 368 (37) | -0.417 [-0.543, -0.272] | 0.0000 | 0.0000 | *** |
| 24h | EchoCLIP embedding (LR) | Structured + labs + ECG | AHF | 368 (103) | -0.228 [-0.305, -0.159] | 0.0000 | 0.0000 | *** |
| 24h | EchoCLIP embedding (LR) | Structured + labs + ECG | AFib | 368 (103) | -0.120 [-0.203, -0.042] | 0.0036 | 0.0107 | * |

## Echo models vs Structured + labs + ECG on the same stays

| window | echo model | target | n (pos.) | echo AUROC | baseline AUROC |
|---|---|---|---|---|---|
| 6h | Echo measurements (XGBoost) | AMI | 4,145 (254) | 0.710 [0.675, 0.745] | 0.892 [0.867, 0.914] |
| 6h | Echo measurements (XGBoost) | AHF | 4,145 (880) | 0.784 [0.764, 0.804] | 0.879 [0.864, 0.892] |
| 6h | Echo measurements (XGBoost) | AFib | 4,145 (1,250) | 0.802 [0.777, 0.825] | 0.834 [0.814, 0.853] |
| 6h | EchoCLIP embedding (LR) | AMI | 319 (31) | 0.462 [0.355, 0.576] | 0.849 [0.765, 0.913] |
| 6h | EchoCLIP embedding (LR) | AHF | 319 (97) | 0.680 [0.596, 0.758] | 0.889 [0.844, 0.933] |
| 6h | EchoCLIP embedding (LR) | AFib | 319 (93) | 0.756 [0.670, 0.836] | 0.871 [0.808, 0.916] |
| 24h | Echo measurements (XGBoost) | AMI | 4,635 (272) | 0.707 [0.669, 0.742] | 0.904 [0.882, 0.923] |
| 24h | Echo measurements (XGBoost) | AHF | 4,635 (931) | 0.791 [0.772, 0.808] | 0.886 [0.872, 0.899] |
| 24h | Echo measurements (XGBoost) | AFib | 4,635 (1,359) | 0.807 [0.784, 0.827] | 0.840 [0.820, 0.856] |
| 24h | EchoCLIP embedding (LR) | AMI | 368 (37) | 0.466 [0.360, 0.577] | 0.883 [0.820, 0.935] |
| 24h | EchoCLIP embedding (LR) | AHF | 368 (103) | 0.675 [0.591, 0.748] | 0.903 [0.859, 0.940] |
| 24h | EchoCLIP embedding (LR) | AFib | 368 (103) | 0.745 [0.665, 0.822] | 0.865 [0.804, 0.911] |
