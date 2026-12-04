# TRACE

When a model scores a patient at every clinic visit, the obvious question is why the score
changed between two visits. Shapley values can answer that for any pair of visits, but the
answers don't agree with each other: explaining visit 1 → 3 directly gives different credits
than going 1 → 2 → 3, and methods that compare against a fixed visit change their answer
depending on which visit you pick.

TRACE averages the comparisons of each visit against every other visit of the same patient and
explains a change as the difference of two of those averages. The result adds up exactly to the
score change, gives the same answer along every route, and is the closest such explanation
(least squares) to all the direct pairwise comparisons. For tree models it costs one
interventional TreeSHAP call per patient.

We test it on two cohorts, PPMI (tremor-dominant vs PIGD motor subtype) and ADNI (cognitively
normal vs dementia), against direct pairwise SHAP, step-by-step chaining, fixed-reference SHAP,
standard and path-dependent TreeSHAP, Saabas and AR(1)-SHAP.

TRACE explains what the model reacts to. It says nothing about disease mechanisms.

## Main results

Held-out patients: 475 (ADNI) and 88 (PPMI). Full tables with confidence intervals are in
`results/comparison/summary.md`.

| | ADNI | PPMI |
|---|---|---|
| Direct pairwise SHAP names a different main input depending on the route (visit triples) | 13.4% | 24.5% |
| Fixed-reference SHAP: visit pairs with more than one possible main input, depending on the reference visit | 35.3% | 71.3% |
| Step-by-step vs direct disagreement, above retraining noise (first to last visit; 95% CI) | +11.0 points (7.4 to 14.7) | +10.4 points (-0.0 to 20.5) |
| TRACE route disagreements | 0 | 0 |
| TRACE disagrees with the direct comparison on the main input (best among route-consistent methods) | 6.5% | 16.9% |
| Faithfulness, top 3 inputs: TRACE / direct | 0.893 / 0.905 | 0.765 / 0.771 |

Where it doesn't win: TRACE is less stable than several simpler methods when the model is
retrained (`results/stability/summary.md`), and on ADNI most of the credit comes from whether a
test was recorded at a visit rather than its value (`results/supplement/summary.md`).

## Layout

```
src/trace_explain/
    engine.py              TRACE itself: pairwise Baseline Shapley, running totals, inconsistency score
    model.py               the XGBoost setup used for both cohorts
    ar1.py, conditional_shapley.py   AR(1)-SHAP, one of the comparison methods
    data/                  preprocessing for PPMI and ADNI, and the patient-level test split
    experiments/           one module per experiment; each writes to results/<name>/
tests/                     exactness checks and checks on the processed data
docs/proofs.md             statements and proofs of the properties
configs/                   seeds, tolerances, input groups
results/                   aggregate results (no patient-level data)
```

## Running it

```
pip install -r requirements.txt
make data          # needs the raw extracts, see data/README.md
make all           # models, cache, exactness checks, experiments, comparison, reports
make test
```

The per-patient cache (`results/cache/`) takes a few hours to build on a laptop, mostly for ADNI.
XGBoost with row and column subsampling gives slightly different trees for different thread
counts, even with a fixed seed, so run with the default thread count to reproduce our models.

## Data

PPMI and ADNI data cannot be redistributed and are not in this repository. See `data/README.md`.
