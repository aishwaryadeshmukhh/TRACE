# Sanity check: shuffled labels

Retrained on the same development visits with each patient's baseline label permuted across patients (real visits, shuffled labels). TRACE is recomputed for the same locked-test patients.

| Model | Shuffled-label model: locked-test BA | Spearman of per-feature mean abs(u), real vs shuffled | Per-visit Spearman of running totals (mean) | Total mean abs(u): real / shuffled |
|---|---|---|---|---|
| ppmi | 0.526 | 0.30 | -0.02 | 2.58 / 2.01 |
| adni | 0.482 | 0.54 | -0.08 | 4.04 / 0.68 |

At the level of individual visits the explanations fall apart (per-visit agreement about 0). The per-feature importance ranking keeps a weak-to-moderate correlation (0.30 to 0.54), because features that change more often or more strongly can receive credit even from a model with no real signal.
