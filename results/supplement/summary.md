# Additional analyses

Aggregates only; no patient identifiers. Every number is produced by `supplement.py` from the files in this folder. Intervals are 95% patient-bootstrap intervals.

## 1. Locked-test performance of every model (visit-level, patient-bootstrap CI)

| Model | Features | Test patients scored | Test visits | Balanced accuracy | AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| ppmi | 26 | 88 | 1018 | 0.676 [0.627, 0.726] | 0.749 [0.691, 0.805] | 0.619 [0.549, 0.695] | 0.733 [0.668, 0.790] |
| adni | 20 | 531 | 1685 | 0.930 [0.913, 0.946] | 0.979 [0.970, 0.986] | 0.910 [0.882, 0.937] | 0.949 [0.930, 0.965] |
| adni_no_logmem_delayed | 19 | 531 | 1685 | 0.909 [0.890, 0.926] | 0.972 [0.962, 0.981] | 0.893 [0.863, 0.922] | 0.924 [0.901, 0.944] |
| adni_no_logmem | 18 | 531 | 1685 | 0.884 [0.860, 0.904] | 0.963 [0.949, 0.974] | 0.862 [0.826, 0.897] | 0.905 [0.877, 0.929] |
| adni_full | 23 | 531 | 1685 | 0.980 [0.971, 0.988] | 0.996 [0.992, 0.999] | 0.978 [0.964, 0.991] | 0.983 [0.974, 0.990] |

Positive class: PIGD (PPMI) and dementia (ADNI).

## 2. Is the step-by-step vs direct disagreement explained by missing values?

Disagreement = share of pairs whose top cause differs between step-by-step and direct. Noise = the same share between two retrained models (45 pairs of 10 seeds), on the SAME pairs. Difference = disagreement minus noise (percentage points).

### ppmi

| Scope / subset | Pairs | Disagreement | Retraining noise | Difference |
|---|---|---|---|---|
| first_last / all | 88 | 30.7 [20.5, 40.9] | 20.3 [14.9, 25.9] | 10.4 [-0.0, 20.5] |
| first_last / well_recorded_ends | 59 | 30.5 [16.9, 42.4] | 17.7 [11.7, 23.7] | 12.8 [-0.1, 25.4] |
| first_last / same_recorded_set_ends | 5 | 20.0 [0.0, 60.0] | 8.0 [0.0, 16.0] | 12.0 [-12.0, 48.0] |
| first_last / same_recorded_set_path | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| gap_pairs / all | 9748 | 30.3 [28.0, 32.6] | 25.0 [23.6, 26.5] | 5.3 [2.5, 7.9] |
| gap_pairs / well_recorded_ends | 4341 | 31.1 [28.7, 33.6] | 26.3 [24.7, 28.1] | 4.8 [2.3, 7.4] |
| gap_pairs / same_recorded_set_ends | 3444 | 28.3 [25.3, 31.5] | 23.9 [22.0, 25.8] | 4.4 [1.4, 7.7] |
| gap_pairs / same_recorded_set_path | 545 | 15.0 [10.8, 19.7] | 22.8 [19.1, 26.4] | -7.8 [-12.8, -2.4] |

Share of TRACE credit coming from comparisons where a feature's recorded/missing status differs: **44.5%** (indicative; the two parts are not sign-separated).

| Feature | Share of all credit | Of which from record status |
|---|---|---|
| LEDD_TOTAL_MG | 11.4% | 42.5% |
| YRS_SINCE_DIAGNOSIS | 11.2% | 31.6% |
| NP2RISE | 8.8% | 28.3% |
| YRS_SINCE_SYMPTOM_ONSET | 6.4% | 66.7% |
| MCATOT | 5.9% | 98.3% |
| NP2TURN | 5.4% | 48.7% |
| PDTRTMNT | 4.5% | 6.2% |
| NP1PTOT | 4.3% | 68.9% |

Model that sees only WHICH inputs were recorded (no values): locked-test balanced accuracy 0.538 [0.509, 0.566], AUC 0.537 [0.507, 0.568].

### adni

| Scope / subset | Pairs | Disagreement | Retraining noise | Difference |
|---|---|---|---|---|
| first_last / all | 475 | 21.5 [17.7, 25.3] | 10.4 [8.7, 12.3] | 11.0 [7.4, 14.7] |
| first_last / well_recorded_ends | 176 | 19.3 [13.6, 25.0] | 8.3 [5.9, 11.2] | 11.0 [6.1, 16.5] |
| first_last / same_recorded_set_ends | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| first_last / same_recorded_set_path | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| gap_pairs / all | 20822 | 17.8 [16.2, 19.3] | 9.1 [8.3, 9.9] | 8.7 [7.2, 10.1] |
| gap_pairs / well_recorded_ends | 6126 | 16.9 [15.0, 18.7] | 12.0 [10.9, 13.2] | 4.9 [3.1, 6.6] |
| gap_pairs / same_recorded_set_ends | 3315 | 37.4 [34.2, 40.8] | 7.6 [6.5, 8.8] | 29.8 [26.5, 33.0] |
| gap_pairs / same_recorded_set_path | 379 | 2.6 [0.8, 4.9] | 4.5 [2.3, 7.1] | -1.9 [-4.0, -0.1] |

Share of TRACE credit coming from comparisons where a feature's recorded/missing status differs: **88.4%** (indicative; the two parts are not sign-separated).

| Feature | Share of all credit | Of which from record status |
|---|---|---|
| LOGMEM_DELAYED | 19.8% | 93.5% |
| WEIGHT_KG | 12.1% | 99.4% |
| NPI_TOTAL | 12.0% | 87.0% |
| TRAILS_B_SEC | 11.2% | 89.9% |
| CATEGORY_FLUENCY_ANIMALS | 10.6% | 85.0% |
| GDS_TOTAL | 5.0% | 84.9% |
| LOGMEM_IMMEDIATE | 4.6% | 90.0% |
| ECOG_PARTNER_TOTAL | 4.4% | 92.3% |

Model that sees only WHICH inputs were recorded (no values): locked-test balanced accuracy 0.671 [0.632, 0.705], AUC 0.746 [0.700, 0.783].

### adni_no_logmem_delayed

| Scope / subset | Pairs | Disagreement | Retraining noise | Difference |
|---|---|---|---|---|
| first_last / all | 475 | 18.1 [14.9, 21.5] | 9.1 [7.5, 10.8] | 9.0 [5.7, 12.3] |
| first_last / well_recorded_ends | 174 | 20.1 [13.8, 26.4] | 9.1 [6.7, 11.6] | 11.0 [5.0, 17.1] |
| first_last / same_recorded_set_ends | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| first_last / same_recorded_set_path | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| gap_pairs / all | 20795 | 16.8 [15.3, 18.3] | 8.1 [7.4, 8.8] | 8.7 [7.2, 10.2] |
| gap_pairs / well_recorded_ends | 6090 | 16.3 [14.4, 18.2] | 10.4 [9.5, 11.4] | 5.9 [4.1, 7.9] |
| gap_pairs / same_recorded_set_ends | 3291 | 36.1 [32.6, 39.3] | 6.8 [5.6, 8.0] | 29.3 [25.8, 32.8] |
| gap_pairs / same_recorded_set_path | 350 | 2.1 [0.6, 4.5] | 4.8 [2.3, 7.5] | -2.7 [-5.4, -0.2] |

Share of TRACE credit coming from comparisons where a feature's recorded/missing status differs: **86.8%** (indicative; the two parts are not sign-separated).

| Feature | Share of all credit | Of which from record status |
|---|---|---|
| LOGMEM_IMMEDIATE | 20.7% | 91.2% |
| NPI_TOTAL | 12.9% | 86.2% |
| CATEGORY_FLUENCY_ANIMALS | 12.7% | 85.4% |
| TRAILS_B_SEC | 10.4% | 87.1% |
| WEIGHT_KG | 9.1% | 99.0% |
| ECOG_PARTNER_TOTAL | 5.6% | 92.2% |
| BOSTON_NAMING | 5.4% | 90.2% |
| GDS_TOTAL | 5.3% | 84.9% |

Model that sees only WHICH inputs were recorded (no values): locked-test balanced accuracy 0.676 [0.637, 0.711], AUC 0.739 [0.693, 0.777].

### adni_no_logmem

| Scope / subset | Pairs | Disagreement | Retraining noise | Difference |
|---|---|---|---|---|
| first_last / all | 475 | 14.1 [10.9, 17.3] | 8.8 [7.2, 10.6] | 5.3 [2.5, 8.0] |
| first_last / well_recorded_ends | 174 | 14.4 [9.2, 20.1] | 8.7 [6.2, 11.6] | 5.6 [0.4, 11.3] |
| first_last / same_recorded_set_ends | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| first_last / same_recorded_set_path | 0 | nan [nan, nan] | nan [nan, nan] | nan [nan, nan] |
| gap_pairs / all | 20816 | 15.4 [14.1, 16.7] | 9.2 [8.5, 10.0] | 6.2 [4.9, 7.5] |
| gap_pairs / well_recorded_ends | 6113 | 14.9 [13.1, 16.9] | 11.6 [10.6, 12.8] | 3.3 [1.3, 5.3] |
| gap_pairs / same_recorded_set_ends | 3330 | 30.9 [27.7, 33.9] | 6.5 [5.5, 7.5] | 24.5 [21.0, 27.9] |
| gap_pairs / same_recorded_set_path | 394 | 1.9 [0.3, 3.8] | 4.1 [2.3, 5.9] | -2.2 [-4.4, -0.1] |

Share of TRACE credit coming from comparisons where a feature's recorded/missing status differs: **85.1%** (indicative; the two parts are not sign-separated).

| Feature | Share of all credit | Of which from record status |
|---|---|---|
| CATEGORY_FLUENCY_ANIMALS | 18.3% | 81.7% |
| TRAILS_B_SEC | 15.2% | 86.5% |
| NPI_TOTAL | 14.7% | 84.6% |
| WEIGHT_KG | 11.7% | 99.5% |
| BOSTON_NAMING | 7.9% | 88.9% |
| MOCA_TOTAL | 7.3% | 86.9% |
| ECOG_PARTNER_TOTAL | 7.0% | 92.8% |
| GDS_TOTAL | 5.6% | 82.7% |

Model that sees only WHICH inputs were recorded (no values): locked-test balanced accuracy 0.674 [0.635, 0.709], AUC 0.738 [0.693, 0.776].

## 3. Credit given to inputs that did not change between the two visits

Mean over patients of the share of a pair's total |credit| that sits on inputs with identical values at the two visits. Direct pairwise is exactly 0 by construction. This is a measured property, not a guarantee.

| Cohort | Method | Mean share | Cases above 10% of pair credit |
|---|---|---|---|
| ppmi | trace | 5.2 [4.8, 5.9] | 0.14% |
| ppmi | direct | 0.0 [0.0, 0.0] | 0.00% |
| ppmi | chain | 6.1 [5.6, 6.7] | 0.33% |
| ppmi | fixed_first | 5.2 [4.7, 5.7] | 0.35% |
| ppmi | fixed_last | 6.8 [6.2, 7.4] | 0.35% |
| ppmi | population | 10.5 [9.9, 11.2] | 0.20% |
| ppmi | path_dep | 10.7 [10.0, 11.4] | 0.20% |
| ppmi | ar1 | 16.5 [15.3, 17.6] | 3.86% |
| adni | trace | 5.7 [5.4, 6.0] | 1.05% |
| adni | direct | 0.0 [0.0, 0.0] | 0.00% |
| adni | chain | 9.0 [8.5, 9.6] | 3.55% |
| adni | fixed_first | 7.2 [6.6, 7.9] | 2.51% |
| adni | fixed_last | 3.4 [3.0, 3.8] | 1.33% |
| adni | population | 12.6 [12.1, 13.3] | 1.77% |
| adni | path_dep | 11.3 [10.7, 11.8] | 1.80% |
| adni | ar1 | 3.9 [3.3, 4.5] | 1.02% |

## 4. Run time on this machine

Machine: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, 16 logical cores, Windows-10-10.0.26200-SP0, Python 3.10.11. single process, one patient at a time; model and explainer import excluded.

| Cohort | Patients | Median visits | All pairs + inconsistency score (s, mean / median / p90 / max) | TRACE, one call (s, mean / median / p90 / max) |
|---|---|---|---|---|
| ppmi | 88 | 17 | 2.86 / 2.79 / 4.47 / 7.66 | 0.21 / 0.19 / 0.30 / 0.82 |
| adni | 475 | 8 | 1.21 / 1.00 / 2.34 / 7.53 | 0.14 / 0.12 / 0.22 / 0.94 |

## 5. PPMI questionnaire totals rest on partly answered forms?

| Total | Totals rebuilt that disagree with the stored total | Visits with any item not summed | Blank item | N/A code (9) | Over 20% items blank |
|---|---|---|---|---|---|
| SCOPA_AUT_TOTAL | 0 of 4623 | 100.00% | 78.15% | 40.80% | 0.09% |
| GDS_TOTAL | 0 of 4615 | 0.33% | 0.33% | 0.00% | 0.04% |
| STAI_TOTAL | 0 of 4607 | 0.65% | 0.65% | 0.00% | 0.11% |
| ESS_TOTAL | 0 of 4629 | 0.19% | 0.19% | 0.00% | 0.00% |
| RBDSQ_TOTAL | 0 of 4631 | 0.22% | 0.22% | 0.00% | 0.00% |

## 6. Route contradictions and agreement with the direct comparison

Direct pairwise explanations over every triple s < q < t: share where the top cause of s->t differs from that of s->q plus q->t, and the mean relative L1 gap. TRACE is 0 on both by construction.

| Cohort | Triples | Top cause differs across routes | Relative gap |
|---|---|---|---|
| ppmi | 58770 | 24.5 [22.6, 26.4] | 33.0 [29.9, 38.1] |
| adni | 111427 | 13.4 [12.0, 14.9] | 38.6 [33.3, 45.1] |

Every method, all visit pairs: share whose top cause differs from the direct comparison of the same two visits.

| Cohort | Method | Top cause differs from direct |
|---|---|---|
| ppmi | trace | 16.9 [15.6, 18.0] |
| ppmi | chain | 26.0 [24.1, 27.8] |
| ppmi | fixed_first | 25.4 [23.6, 27.3] |
| ppmi | fixed_last | 28.1 [25.7, 30.3] |
| ppmi | population | 24.8 [22.9, 26.9] |
| ppmi | path_dep | 26.9 [25.0, 28.6] |
| ppmi | ar1 | 65.6 [63.2, 67.8] |
| adni | trace | 6.5 [5.7, 7.3] |
| adni | chain | 13.0 [12.1, 14.0] |
| adni | fixed_first | 15.8 [14.7, 17.0] |
| adni | fixed_last | 7.7 [7.0, 8.5] |
| adni | population | 11.9 [10.9, 13.0] |
| adni | path_dep | 12.3 [11.1, 13.5] |
| adni | ar1 | 57.0 [54.5, 59.5] |
