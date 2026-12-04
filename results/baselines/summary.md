# Add-up check for every method

Add-up gap = |sum_j A_j(s->t) - (f(x^t) - f(x^s))|, with f the exact float64 margin, over all pairs s < t of the analysed locked-test patients. Aggregates only.

| Model | Method | Pairs | Max gap | Mean gap (patient means) |
|---|---|---|---|---|
| ppmi | trace | 11049 | 7.88e-08 | 1.20e-08 |
| ppmi | direct | 11049 | 1.22e-07 | 1.26e-08 |
| ppmi | chain | 11049 | 1.03e-07 | 1.38e-08 |
| ppmi | fixed_first | 11049 | 1.07e-07 | 1.72e-08 |
| ppmi | fixed_last | 11049 | 1.07e-07 | 1.57e-08 |
| ppmi | population | 11049 | 6.34e-08 | 1.22e-08 |
| ppmi | path_dep | 11049 | 1.38e-06 | 1.90e-07 |
| ppmi | ar1 | 9755 | 6.54e+00 | 1.45e+00 |
| ppmi | ar1 Monte Carlo noise (same visit, two seeds) | 6864 values | p95 0.013 | mean 0.0032 |
| adni | trace | 25407 | 6.48e-08 | 9.79e-09 |
| adni | direct | 25407 | 1.14e-07 | 1.11e-08 |
| adni | chain | 25407 | 1.07e-07 | 1.31e-08 |
| adni | fixed_first | 25407 | 9.05e-08 | 1.15e-08 |
| adni | fixed_last | 25407 | 8.56e-08 | 1.22e-08 |
| adni | population | 25407 | 7.37e-08 | 9.03e-09 |
| adni | path_dep | 25407 | 3.41e-06 | 4.00e-07 |
| adni | ar1 | 21398 | 1.07e+01 | 1.96e+00 |
| adni | ar1 Monte Carlo noise (same visit, two seeds) | 27780 values | p95 0.041 | mean 0.0072 |
