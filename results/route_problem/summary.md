# How much the explanation depends on the route

Patient-level means with patient-bootstrap 95% CIs (1,000 draws). Definitions are in the module docstring of `src/trace_explain/experiments/route_problem.py`. Aggregates only.

## Step-by-step vs direct, compared with retraining noise

| Run | Patients | First->last: top differs | ... retraining noise | ... difference | Gap pairs: top differs | ... retraining noise | ... difference | First->last total disagreement (median) |
|---|---|---|---|---|---|---|---|---|
| ppmi [all] | 88 | 30.7% [20.5, 40.9] | 20.3% [14.9, 25.9] | 10.4% [-0.0, 20.5] | 30.3% [28.0, 32.6] | 25.0% [23.6, 26.5] | 5.3% [2.5, 7.9] | 51.8% |
| adni [all] | 475 | 21.5% [17.7, 25.3] | 10.4% [8.7, 12.3] | 11.0% [7.4, 14.7] | 17.9% [16.4, 19.4] | 9.0% [8.2, 9.7] | 8.9% [7.5, 10.4] | 39.0% |
| adni_no_logmem_delayed [all] | 475 | 18.1% [14.9, 21.5] | 9.1% [7.5, 10.8] | 9.0% [5.7, 12.3] | 16.8% [15.3, 18.3] | 8.0% [7.2, 8.6] | 8.8% [7.3, 10.3] | 36.9% |
| adni_no_logmem [all] | 475 | 14.1% [10.9, 17.3] | 8.8% [7.2, 10.6] | 5.3% [2.5, 8.0] | 15.4% [14.1, 16.6] | 9.0% [8.3, 9.8] | 6.4% [5.1, 7.6] | 26.2% |
| ppmi [labelled] | 88 | 28.4% [20.5, 38.6] | 23.0% [17.8, 28.5] | 5.5% [-4.0, 15.1] | 23.6% [21.2, 26.1] | 25.8% [23.7, 28.3] | -2.3% [-5.6, 0.9] | 45.4% |
| adni [labelled] | 426 | 17.1% [13.8, 20.7] | 10.8% [8.9, 12.7] | 6.4% [3.1, 9.8] | 13.0% [11.2, 15.1] | 11.0% [9.9, 12.2] | 2.0% [0.4, 3.8] | 32.7% |

## TRACE vs direct, and credit on unchanged inputs

| Run | TRACE vs direct top differs (first->last) | (gap pairs) | (all pairs) | unchanged feature > 10% of pair explanation | > 5% | abs > 0.05 log-odds | 99th pct abs |
|---|---|---|---|---|---|---|---|
| ppmi [all] | 8.0% [3.4, 13.6] | 17.0% [15.6, 18.4] | 16.9% [15.6, 18.0] | 0.14% | 0.66% | 5.72% | 0.100 |
| adni [all] | 6.9% [4.6, 9.3] | 7.0% [6.0, 8.1] | 6.5% [5.7, 7.3] | 1.00% | 2.91% | 8.53% | 0.231 |
| adni_no_logmem_delayed [all] | 4.8% [3.2, 6.7] | 6.0% [5.3, 6.9] | 6.6% [5.9, 7.3] | 1.11% | 3.24% | 7.84% | 0.216 |
| adni_no_logmem [all] | 4.6% [2.9, 6.5] | 5.7% [5.1, 6.3] | 5.8% [5.2, 6.4] | 1.32% | 3.54% | 7.14% | 0.180 |
| ppmi [labelled] | 11.4% [5.7, 18.2] | 12.5% [11.1, 13.8] | 12.4% [11.1, 13.7] | 0.03% | 0.49% | 3.74% | 0.085 |
| adni [labelled] | 7.5% [5.2, 10.1] | 6.6% [5.3, 8.0] | 7.0% [6.1, 8.0] | 0.16% | 1.08% | 7.45% | 0.187 |

## Inconsistency score I

| Run | median [IQR] | 90th pct | by visits T (n: median) | Spearman(I, first->last disagreement) | Spearman(I, gap-pair disagreement) |
|---|---|---|---|---|---|
| ppmi [all] | 0.030 [0.022, 0.035] | 0.042 | 3-4: 1: 0.013; 5-9: 8: 0.018; 10-14: 23: 0.022; 15-99: 56: 0.033 | 0.38 [0.16, 0.57] | 0.39 [0.16, 0.61] |
| adni [all] | 0.015 [0.010, 0.020] | 0.028 | 3-4: 76: 0.010; 5-9: 203: 0.014; 10-14: 116: 0.015; 15-99: 80: 0.019 | 0.49 [0.41, 0.57] | 0.39 [0.30, 0.47] |
| adni_no_logmem_delayed [all] | 0.015 [0.010, 0.021] | 0.027 | 3-4: 76: 0.008; 5-9: 203: 0.014; 10-14: 116: 0.015; 15-99: 80: 0.020 | 0.50 [0.42, 0.57] | 0.41 [0.32, 0.49] |
| adni_no_logmem [all] | 0.010 [0.005, 0.016] | 0.020 | 3-4: 76: 0.003; 5-9: 203: 0.008; 10-14: 116: 0.012; 15-99: 80: 0.017 | 0.55 [0.47, 0.63] | 0.52 [0.44, 0.59] |
| ppmi [labelled] | 0.025 [0.019, 0.032] | 0.040 | 3-4: 6: 0.012; 5-9: 21: 0.018; 10-14: 18: 0.029; 15-99: 43: 0.027 | 0.49 [0.28, 0.64] | 0.74 [0.62, 0.84] |
| adni [labelled] | 0.012 [0.007, 0.017] | 0.022 | 3-4: 180: 0.008; 5-9: 199: 0.013; 10-14: 40: 0.017; 15-99: 7: 0.020 | 0.57 [0.49, 0.63] | 0.60 [0.53, 0.67] |

Largest margin difference between the retrained models (the seed matters): ppmi: 1.06, adni: 1.33, adni_no_logmem_delayed: 1.20, adni_no_logmem: 1.27
