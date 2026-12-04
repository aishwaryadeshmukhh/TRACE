# Comparison of explanation methods (ADNI / PPMI)

Same held-out patients, same XGBoost model, same metric code for every method (`src/trace_explain/experiments/comparison.py`). Each cell: ADNI primary (`adni`, 475 patients) / PPMI (88 patients). Patient means; 95% patient-bootstrap intervals are in the JSON files. Aggregates only.

## Table A: does the method give one answer that behaves correctly?

| Method | Main cause changes with the route (visit triples) | Free choice that changes the answer | Add-up error (max) | Credit on inputs that never changed | Credit on inputs unchanged between the two visits |
|---|---|---|---|---|---|
| **TRACE** | 0.0% / 0.0% | none | 6.5e-08 / 7.9e-08 | 0.0% / 0.0% | 5.7% / 5.2% |
| Direct pairwise SHAP (contrastive) | 13.4% / 24.5% | route through the visits (see previous column) | 1.1e-07 / 1.2e-07 | 0.0% / 0.0% | 0.0% / 0.0% |
| Step-by-step chaining (DeltaSHAP-style) | 0.0% / 0.0% | route: differs from the direct comparison in 13.0% / 26.0% of pairs | 1.1e-07 / 1.0e-07 | 0.0% / 0.0% | 9.0% / 6.1% |
| Fixed first visit as reference | 0.0% / 0.0% | which visit is the reference: >1 possible main cause in 35.3% / 71.3% of pairs | 9.1e-08 / 1.1e-07 | 0.0% / 0.0% | 7.2% / 5.2% |
| Fixed last visit as reference | 0.0% / 0.0% | same as fixed first (first vs last reference disagree in 19.4% / 40.4%) | 8.6e-08 / 1.1e-07 | 0.0% / 0.0% | 3.4% / 6.8% |
| Standard SHAP per visit (interventional) | 0.0% / 0.0% | background sample of other patients: main cause differs between two random backgrounds in 1.1% / 1.7% of pairs | 7.4e-08 / 6.3e-08 | 3.6% / 2.9% | 12.6% / 10.5% |
| Default TreeSHAP per visit (path-dependent) | 0.0% / 0.0% | none (fixed by the training data) | 3.4e-06 / 1.4e-06 | 3.1% / 2.9% | 11.3% / 10.7% |
| Saabas / TreeInterpreter per visit | 0.0% / 0.0% | none (fixed by the tree paths; not a Shapley value) | 2.2e-06 / 6.7e-07 | 3.9% / 4.5% | 9.7% / 13.0% |
| AR(1)-SHAP (earlier project method) | 0.0% / 0.0% | forecast model (not measured) | 1.1e+01 / 6.5e+00 | 0.0% / 0.5% | 3.9% / 16.5% |

## Table B: how good is the explanation?

| Method | Main cause differs from the direct comparison of the same two visits | Faithfulness k=1 | k=3 | k=5 | Shift when a middle visit is deleted | Agreement after retraining |
|---|---|---|---|---|---|---|
| **TRACE** | 6.5% / 16.9% | 0.705 / 0.503 | 0.893 / 0.765 | 0.961 / 0.892 | 0.043 / 0.012 | 0.846 / 0.845 |
| Direct pairwise SHAP (contrastive) | (reference) | 0.734 / 0.528 | 0.905 / 0.771 | 0.963 / 0.886 | 0* / 0* | 0.897 / 0.834 |
| Step-by-step chaining (DeltaSHAP-style) | 13.0% / 26.0% | 0.647 / 0.464 | 0.856 / 0.734 | 0.928 / 0.857 | 0.160 / 0.050 | 0.859 / 0.804 |
| Fixed first visit as reference | 15.8% / 25.4% | 0.684 / 0.485 | 0.893 / 0.749 | 0.953 / 0.858 | 0* / 0* | 0.839 / 0.819 |
| Fixed last visit as reference | 7.7% / 28.1% | 0.704 / 0.443 | 0.879 / 0.738 | 0.959 / 0.856 | 0* / 0* | 0.882 / 0.815 |
| Standard SHAP per visit (interventional) | 11.9% / 24.8% | 0.711 / 0.492 | 0.860 / 0.788 | 0.955 / 0.893 | 0* / 0* | 0.860 / 0.882 |
| Default TreeSHAP per visit (path-dependent) | 12.3% / 26.9% | 0.724 / 0.497 | 0.868 / 0.788 | 0.944 / 0.902 | 0* / 0* | 0.860 / 0.882 |
| Saabas / TreeInterpreter per visit | 15.3% / 36.9% | 0.668 / 0.453 | 0.816 / 0.763 | 0.933 / 0.874 | 0* / 0* | 0.847 / 0.834 |
| AR(1)-SHAP (earlier project method) | 57.0% / 65.6% | 0.410 / 0.256 | 0.670 / 0.472 | 0.808 / 0.567 | 0.135 / 0.031 | not run / not run |

Notes
- Faithfulness: revert the top-k credited inputs of the later visit to the earlier visit's values; share of the score change recovered (eps 0.05). The direct comparison wins on its own pair by construction.
- Deletion (mean over pairs of the largest per-input change, log-odds). 0* = the method does not use the other visits, so it cannot move when one is deleted; deleting the reference visit itself moves fixed-first / fixed-last a lot (`results/stability/summary.md`).
- LIME and KernelSHAP were not run: they need filled-in values or a background without missing values, and we do not impute; KernelSHAP would approximate the standard-SHAP row.
- The chaining row is chaining of Baseline Shapley steps, not the DeltaSHAP code (which targets LSTMs on ICU data).

Standard SHAP background check: recomputing the stored background reproduces the cached values to 0.0e+00, 0.0e+00.
