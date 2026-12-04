"""The prediction model shared by every experiment.

Both cohorts use the same small XGBoost setup. We did not tune it: the paper is about
explaining the model, so we kept one fixed, reasonable configuration rather than chasing
accuracy. Class imbalance is handled with balanced sample weights.
"""
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


def make_classifier(seed=42):
    return XGBClassifier(max_depth=3, n_estimators=300, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=5, random_state=seed, n_jobs=-1,
                         tree_method="hist", objective="binary:logistic", eval_metric="logloss")


def fit_classifier(model, X, y, balanced=True):
    """Fit with balanced sample weights.

    Note: with subsample < 1 the fitted trees depend on the number of threads, even for a
    fixed seed. Run on the default thread count to reproduce our models exactly.
    """
    y = np.asarray(y).astype(int)
    if balanced:
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model
