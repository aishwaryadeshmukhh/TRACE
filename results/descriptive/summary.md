# Descriptive summaries (not causal)

Input groups: `configs/feature_groups.yaml`. TRACE explains what the model reacts to, not disease mechanisms. Medication can look important because sicker patients get more medication.

## ppmi

**Model-predicted flips** (score crosses the decision threshold between consecutive visits): 233 (150 towards the positive class, 83 away). Consecutive pairs with both visits labelled: 799; true-label flips: 99; of these also model flips: 18.

| Group | Mean share of a flip's TRACE credit | Mean signed credit, flips up | flips down |
|---|---|---|---|
| motor_daily_living | 35.9% | +0.66 | -0.58 |
| non_motor_questionnaires | 27.6% | +0.32 | -0.29 |
| medication | 14.3% | +0.30 | -0.12 |
| time | 12.1% | +0.31 | -0.22 |
| cognition | 10.1% | +0.07 | -0.13 |
| demographic_static | 0.0% | +0.00 | +0.00 |

Top features by mean share of flip credit: NP2RISE 10.6%; MCATOT 10.1%; LEDD_TOTAL_MG 9.7%; STAI_TOTAL 5.6%; YRS_SINCE_DIAGNOSIS 5.5%; NP2SPCH 5.4%; SCOPA_AUT_TOTAL 4.6%; ESS_TOTAL 4.5%

**Measurement accounting:** 44.5% of the total absolute TRACE credit comes from comparisons where the feature's recorded/missing status differs (indicative; not sign-separated).

**Within vs between patient** (population SHAP = TRACE within-patient part + between-patient part b). Identity check sum_j b_j(t) = patient mean score - background mean score at every visit: max error 3.6e-08 (tolerance 1e-05): **PASS**. Within-patient share of total credit: 53.9%.

| Group | mean abs(within u) | mean abs(between b) |
|---|---|---|
| demographic_static | 0.000 | 0.428 |
| time | 0.525 | 0.288 |
| medication | 0.506 | 0.386 |
| motor_daily_living | 0.876 | 0.686 |
| non_motor_questionnaires | 0.507 | 0.348 |
| cognition | 0.149 | 0.057 |

| Feature (top 10) | mean abs(within u) | mean abs(between b) | within-patient SD of b |
|---|---|---|---|
| LEDD_TOTAL_MG | 0.290 | 0.194 | 0.059 |
| YRS_SINCE_DIAGNOSIS | 0.281 | 0.117 | 0.034 |
| NP2RISE | 0.223 | 0.160 | 0.029 |
| SEX | 0.000 | 0.350 | 0.052 |
| YRS_SINCE_SYMPTOM_ONSET | 0.170 | 0.097 | 0.038 |
| NP2TURN | 0.141 | 0.086 | 0.023 |
| N_CONMEDS | 0.117 | 0.094 | 0.059 |
| MCATOT | 0.149 | 0.057 | 0.034 |
| NP2SPCH | 0.094 | 0.107 | 0.038 |
| PDTRTMNT | 0.099 | 0.097 | 0.031 |

## adni

**Model-predicted flips** (score crosses the decision threshold between consecutive visits): 1032 (469 towards the positive class, 563 away). Consecutive pairs with both visits labelled: 496; true-label flips: 1; of these also model flips: 0.

| Group | Mean share of a flip's TRACE credit | Mean signed credit, flips up | flips down |
|---|---|---|---|
| cognitive_tests | 60.2% | +3.12 | -3.17 |
| vitals_body | 19.8% | +1.08 | -1.24 |
| mood_behaviour | 16.6% | +0.45 | -0.32 |
| function_daily_living | 2.6% | +0.12 | -0.10 |
| time | 0.7% | +0.01 | +0.01 |
| demographic_static | 0.0% | +0.00 | +0.00 |

Top features by mean share of flip credit: LOGMEM_DELAYED 18.9%; CATEGORY_FLUENCY_ANIMALS 15.9%; WEIGHT_KG 14.1%; NPI_TOTAL 10.7%; TRAILS_B_SEC 7.4%; BOSTON_NAMING 6.4%; LOGMEM_IMMEDIATE 6.1%; GDS_TOTAL 5.9%

**Measurement accounting:** 88.4% of the total absolute TRACE credit comes from comparisons where the feature's recorded/missing status differs (indicative; not sign-separated).
By ADNI study phase: ADNI1 87.5% (1262 visits); ADNI2 91.7% (2067 visits); ADNI3 84.0% (673 visits); ADNI4 81.9% (318 visits); ADNIGO 88.2% (164 visits).

**Within vs between patient** (population SHAP = TRACE within-patient part + between-patient part b). Identity check sum_j b_j(t) = patient mean score - background mean score at every visit: max error 5.9e-08 (tolerance 1e-05): **PASS**. Within-patient share of total credit: 48.5%.

| Group | mean abs(within u) | mean abs(between b) |
|---|---|---|
| demographic_static | 0.000 | 0.325 |
| time | 0.046 | 0.099 |
| vitals_body | 0.677 | 0.539 |
| mood_behaviour | 0.628 | 0.439 |
| cognitive_tests | 2.281 | 2.417 |
| function_daily_living | 0.244 | 0.301 |

| Feature (top 10) | mean abs(within u) | mean abs(between b) | within-patient SD of b |
|---|---|---|---|
| LOGMEM_DELAYED | 0.741 | 0.720 | 0.136 |
| WEIGHT_KG | 0.473 | 0.395 | 0.083 |
| TRAILS_B_SEC | 0.423 | 0.391 | 0.071 |
| CATEGORY_FLUENCY_ANIMALS | 0.428 | 0.379 | 0.099 |
| NPI_TOTAL | 0.438 | 0.318 | 0.112 |
| MOCA_TOTAL | 0.189 | 0.361 | 0.057 |
| ECOG_PARTNER_TOTAL | 0.195 | 0.246 | 0.049 |
| LOGMEM_IMMEDIATE | 0.174 | 0.177 | 0.057 |
| BOSTON_NAMING | 0.152 | 0.160 | 0.047 |
| GDS_TOTAL | 0.190 | 0.120 | 0.051 |
