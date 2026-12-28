# Official split experiments

Five seeds per arm. Mean and population SD use TDC rounding. Differences are raw candidate
minus reference. A smaller MAE is better. Violations count negative PK predictions
or PPBR predictions outside 0–100% across all seeds.
Rows show the test count per seed. A candidate needs full coverage, a better mean and at least
four wins. PK candidates also need zero negative predictions. Rebuilds count folds where
the tuner could not directly return a booster. An untuned fallback blocks a recommendation.

| Endpoint | Arm | Metric | Mean ± SD | Mean difference | Wins | Rows | Violations | Rebuilds | Recommend |
|---|---|---|---|---|---|---|---|---|---|
| caco2 | reference | mae | 0.329 ± 0.008 | — | — | 182/182 | — | 0 | baseline |
| caco2 | deduplicate | mae | 0.326 ± 0.004 | -0.00393 | 3 | 182/182 | — | 0 | no |
| hia | reference | auroc | 0.970 ± 0.005 | — | — | 117/117 | — | 0 | baseline |
| hia | binary_logloss | auroc | 0.971 ± 0.007 | +0.00058 | 2 | 117/117 | — | 0 | no |
| pgp | reference | auroc | 0.923 ± 0.002 | — | — | 245/245 | — | 0 | baseline |
| pgp | binary_logloss | auroc | 0.919 ± 0.003 | -0.00404 | 1 | 245/245 | — | 0 | no |
| pgp | deduplicate | auroc | 0.925 ± 0.006 | +0.00228 | 3 | 245/245 | — | 0 | no |
| bioavailability | reference | auroc | 0.715 ± 0.014 | — | — | 128/128 | — | 0 | baseline |
| bioavailability | binary_logloss | auroc | 0.692 ± 0.021 | -0.02281 | 1 | 128/128 | — | 0 | no |
| lipophilicity | reference | mae | 0.593 ± 0.005 | — | — | 840/840 | — | 0 | baseline |
| solubility | reference | mae | 0.960 ± 0.003 | — | — | 1995/1997 | — | 0 | baseline |
| bbb | reference | auroc | 0.887 ± 0.005 | — | — | 406/406 | — | 0 | baseline |
| bbb | binary_logloss | auroc | 0.890 ± 0.004 | +0.00333 | 4 | 406/406 | — | 0 | yes |
| bbb | deduplicate | auroc | 0.885 ± 0.009 | -0.00186 | 1 | 406/406 | — | 0 | no |
| ppbr | reference | mae | 8.170 ± 0.021 | — | — | 559/559 | 44 | 0 | baseline |
| vdss | reference | spearman | 0.369 ± 0.050 | — | — | 226/226 | 72 | 0 | baseline |
| vdss | log10_safe | spearman | 0.620 ± 0.010 | +0.25068 | 5 | 226/226 | 0 | 0 | yes |
| vdss | deduplicate | spearman | 0.376 ± 0.049 | +0.00719 | 3 | 226/226 | 82 | 0 | no |
| cyp2c9_veith | reference | auprc | 0.762 ± 0.008 | — | — | 2419/2419 | — | 0 | baseline |
| cyp2c9_veith | binary_logloss | auprc | 0.757 ± 0.004 | -0.00518 | 1 | 2419/2419 | — | 0 | no |
| cyp2d6_veith | reference | auprc | 0.697 ± 0.003 | — | — | 2626/2626 | — | 0 | baseline |
| cyp2d6_veith | binary_logloss | auprc | 0.690 ± 0.003 | -0.00746 | 0 | 2626/2626 | — | 0 | no |
| cyp3a4_veith | reference | auprc | 0.869 ± 0.004 | — | — | 2467/2467 | — | 0 | baseline |
| cyp3a4_veith | binary_logloss | auprc | 0.867 ± 0.001 | -0.00136 | 2 | 2467/2467 | — | 0 | no |
| cyp2c9_substrate | reference | auprc | 0.392 ± 0.019 | — | — | 135/135 | — | 0 | baseline |
| cyp2c9_substrate | binary_logloss | auprc | 0.398 ± 0.029 | +0.00643 | 3 | 135/135 | — | 0 | no |
| cyp2c9_substrate | deduplicate | auprc | 0.404 ± 0.026 | +0.01173 | 2 | 135/135 | — | 0 | no |
| cyp2d6_substrate | reference | auprc | 0.682 ± 0.028 | — | — | 135/135 | — | 0 | baseline |
| cyp2d6_substrate | binary_logloss | auprc | 0.676 ± 0.010 | -0.00510 | 2 | 135/135 | — | 0 | no |
| cyp2d6_substrate | deduplicate | auprc | 0.675 ± 0.014 | -0.00708 | 2 | 135/135 | — | 0 | no |
| cyp3a4_substrate | reference | auroc | 0.621 ± 0.012 | — | — | 135/135 | — | 0 | baseline |
| cyp3a4_substrate | binary_logloss | auroc | 0.619 ± 0.010 | -0.00278 | 2 | 135/135 | — | 0 | no |
| cyp3a4_substrate | deduplicate | auroc | 0.606 ± 0.014 | -0.01521 | 1 | 135/135 | — | 0 | no |
| half_life | reference | spearman | 0.308 ± 0.029 | — | — | 135/135 | 80 | 0 | baseline |
| half_life | log10_safe | spearman | 0.545 ± 0.015 | +0.23731 | 5 | 135/135 | 0 | 0 | yes |
| half_life | deduplicate | spearman | 0.278 ± 0.038 | -0.03016 | 1 | 135/135 | 133 | 0 | no |
| clearance_hepatocyte | reference | spearman | 0.333 ± 0.038 | — | — | 243/243 | 1 | 0 | baseline |
| clearance_hepatocyte | log10_safe | spearman | 0.373 ± 0.012 | +0.03987 | 5 | 243/243 | 0 | 0 | yes |
| clearance_hepatocyte | deduplicate | spearman | 0.297 ± 0.021 | -0.03572 | 1 | 243/243 | 9 | 0 | no |
| clearance_microsome | reference | spearman | 0.508 ± 0.041 | — | — | 221/221 | 15 | 0 | baseline |
| clearance_microsome | log10_safe | spearman | 0.542 ± 0.014 | +0.03411 | 5 | 221/221 | 0 | 0 | yes |
| ld50 | reference | mae | 0.642 ± 0.001 | — | — | 1478/1478 | — | 0 | baseline |
| ld50 | deduplicate | mae | 0.643 ± 0.003 | +0.00070 | 2 | 1478/1478 | — | 0 | no |
| herg | reference | auroc | 0.855 ± 0.008 | — | — | 132/132 | — | 0 | baseline |
| herg | binary_logloss | auroc | 0.864 ± 0.002 | +0.00878 | 4 | 132/132 | — | 0 | yes |
| herg | deduplicate | auroc | 0.858 ± 0.018 | +0.00212 | 3 | 132/132 | — | 0 | no |
| ames | reference | auroc | 0.844 ± 0.002 | — | — | 1457/1457 | — | 0 | baseline |
| ames | binary_logloss | auroc | 0.843 ± 0.002 | -0.00040 | 4 | 1457/1457 | — | 0 | no |
| ames | deduplicate | auroc | 0.844 ± 0.003 | -0.00002 | 2 | 1457/1457 | — | 0 | no |
| dili | reference | auroc | 0.879 ± 0.026 | — | — | 96/96 | — | 0 | baseline |
| dili | binary_logloss | auroc | 0.903 ± 0.013 | +0.02374 | 5 | 96/96 | — | 0 | yes |

## Paired differences by seed

| Endpoint | Arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| caco2 | deduplicate | -0.01919 | +0.00062 | -0.00147 | +0.00864 | -0.00828 |
| hia | binary_logloss | +0.00905 | -0.00288 | -0.00206 | +0.00741 | -0.00864 |
| pgp | binary_logloss | -0.00373 | -0.00873 | -0.00393 | +0.00207 | -0.00587 |
| pgp | deduplicate | +0.00646 | +0.00273 | +0.00000 | +0.01366 | -0.01146 |
| bioavailability | binary_logloss | -0.03891 | -0.02029 | -0.04955 | +0.02461 | -0.02993 |
| bbb | binary_logloss | +0.00590 | -0.00180 | +0.01208 | +0.00039 | +0.00008 |
| bbb | deduplicate | -0.00152 | -0.01114 | +0.02185 | -0.00833 | -0.01016 |
| vdss | log10_safe | +0.29830 | +0.15057 | +0.29328 | +0.25733 | +0.25391 |
| vdss | deduplicate | +0.11678 | -0.16393 | +0.07774 | +0.02727 | -0.02189 |
| cyp2c9_veith | binary_logloss | -0.00058 | -0.00668 | -0.00693 | -0.01760 | +0.00586 |
| cyp2d6_veith | binary_logloss | -0.00542 | -0.01305 | -0.00800 | -0.00890 | -0.00192 |
| cyp3a4_veith | binary_logloss | -0.00832 | -0.00250 | +0.00458 | -0.00125 | +0.00071 |
| cyp2c9_substrate | binary_logloss | +0.04181 | +0.01601 | -0.00253 | +0.01699 | -0.04011 |
| cyp2c9_substrate | deduplicate | -0.01650 | +0.07350 | -0.00372 | +0.04008 | -0.03470 |
| cyp2d6_substrate | binary_logloss | +0.03286 | +0.01499 | -0.02016 | -0.03025 | -0.02294 |
| cyp2d6_substrate | deduplicate | +0.02570 | +0.01269 | -0.01237 | -0.04459 | -0.01685 |
| cyp3a4_substrate | binary_logloss | -0.00158 | +0.01266 | +0.01650 | -0.03311 | -0.00836 |
| cyp3a4_substrate | deduplicate | -0.02306 | +0.01017 | -0.01944 | -0.02068 | -0.02306 |
| half_life | log10_safe | +0.20934 | +0.25190 | +0.22990 | +0.30320 | +0.19220 |
| half_life | deduplicate | -0.06860 | -0.02054 | -0.10041 | +0.07282 | -0.03406 |
| clearance_hepatocyte | log10_safe | +0.07795 | +0.01881 | +0.00807 | +0.01978 | +0.07474 |
| clearance_hepatocyte | deduplicate | -0.03362 | -0.07228 | -0.07514 | -0.02308 | +0.02551 |
| clearance_microsome | log10_safe | +0.10019 | +0.00786 | +0.02104 | +0.00059 | +0.04084 |
| ld50 | deduplicate | +0.00371 | -0.00557 | +0.00527 | -0.00126 | +0.00133 |
| herg | binary_logloss | +0.01237 | -0.00442 | +0.00854 | +0.01944 | +0.00795 |
| herg | deduplicate | +0.02356 | -0.01267 | +0.00766 | -0.02386 | +0.01591 |
| ames | binary_logloss | +0.00100 | +0.00156 | +0.00038 | -0.00550 | +0.00056 |
| ames | deduplicate | -0.00291 | -0.00160 | -0.00047 | +0.00422 | +0.00065 |
| dili | binary_logloss | +0.00304 | +0.00261 | +0.04870 | +0.00130 | +0.06304 |

## Secondary metrics for the transform and stopping experiments

Arithmetic means of the five raw scores. Lower MAE and RMSE are better.
Higher AUROC and AUPRC are better. AUPRC uses average precision.

| Endpoint | Arm | Metric | Reference | Candidate | Difference |
|---|---|---|---|---|---|
| hia | binary_logloss | auprc | 0.99054 | 0.99092 | +0.00039 |
| pgp | binary_logloss | auprc | 0.93141 | 0.92726 | -0.00415 |
| bioavailability | binary_logloss | auprc | 0.90178 | 0.88800 | -0.01378 |
| bbb | binary_logloss | auprc | 0.95843 | 0.95888 | +0.00045 |
| vdss | log10_safe | mae | 3.57988 | 1.85077 | -1.72911 |
| vdss | log10_safe | rmse | 5.87103 | 4.78075 | -1.09028 |
| cyp2c9_veith | binary_logloss | auroc | 0.88197 | 0.88126 | -0.00071 |
| cyp2d6_veith | binary_logloss | auroc | 0.88456 | 0.88345 | -0.00110 |
| cyp3a4_veith | binary_logloss | auroc | 0.89081 | 0.88936 | -0.00146 |
| cyp2c9_substrate | binary_logloss | auroc | 0.62295 | 0.62811 | +0.00515 |
| cyp2d6_substrate | binary_logloss | auroc | 0.77712 | 0.77980 | +0.00268 |
| cyp3a4_substrate | binary_logloss | auprc | 0.67390 | 0.66836 | -0.00554 |
| half_life | log10_safe | mae | 24.37492 | 7.87449 | -16.50043 |
| half_life | log10_safe | rmse | 34.88568 | 19.76943 | -15.11625 |
| clearance_hepatocyte | log10_safe | mae | 36.48731 | 31.19371 | -5.29360 |
| clearance_hepatocyte | log10_safe | rmse | 46.15268 | 48.63557 | +2.48289 |
| clearance_microsome | log10_safe | mae | 27.09691 | 21.56462 | -5.53229 |
| clearance_microsome | log10_safe | rmse | 37.78416 | 38.99546 | +1.21130 |
| herg | binary_logloss | auprc | 0.93347 | 0.94265 | +0.00918 |
| ames | binary_logloss | auprc | 0.89353 | 0.89378 | +0.00025 |
| dili | binary_logloss | auprc | 0.88188 | 0.90900 | +0.02712 |

## Training rows after grouping by canonical SMILES

Merged counts rows absorbed into a retained representative. Conflicts counts all rows
discarded from binary groups with inconsistent labels. Test rows are unchanged.

| Endpoint | Reference | Merged | Conflicts | Retained |
|---|---|---|---|---|
| caco2 | 728 | 3 | 0 | 725 |
| pgp | 973 | 6 | 0 | 967 |
| bbb | 1624 | 35 | 16 | 1573 |
| vdss | 904 | 14 | 0 | 890 |
| cyp2c9_substrate | 534 | 3 | 0 | 531 |
| cyp2d6_substrate | 532 | 2 | 0 | 530 |
| cyp3a4_substrate | 535 | 2 | 0 | 533 |
| half_life | 532 | 1 | 0 | 531 |
| clearance_hepatocyte | 970 | 153 | 0 | 817 |
| ld50 | 5907 | 31 | 0 | 5876 |
| herg | 523 | 3 | 0 | 520 |
| ames | 5821 | 19 | 0 | 5802 |
