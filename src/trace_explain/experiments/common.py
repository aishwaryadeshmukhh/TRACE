"""Shared pieces for all experiments: cohorts, models, analysis patients and the per-patient cache.

Models (XGBoost, see trace_explain/model.py), all trained on the development split only:

    ppmi                     TD vs PIGD, 26 routine inputs
    adni                     CN vs dementia, 20 inputs (no MMSE, FAQ or height)   <- main ADNI model
    adni_no_logmem_delayed   same, also without logical memory delayed recall
    adni_no_logmem           same, also without both logical memory scores
    adni_full                all 23 inputs, including MMSE and FAQ (sensitivity only)

Height is left out of the ADNI models because preprocessing carries it forward and backward
between visits, so most height values were not measured at the visit they are attached to.

Analysis patients are the locked-test patients with at least `min_visits` visits, sorted by
visit month. With visits="labelled" only visits that have a label are kept (the minimum is
applied after filtering). Patients are referred to by their position in that sorted list;
real IDs never leave this module.

    python -m trace_explain.experiments.common models              # train/load models, print a summary
    python -m trace_explain.experiments.common cache [model[:labelled] ...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score
from xgboost import Booster

from trace_explain import config
from trace_explain import engine as te
from trace_explain.data.splits import split_dev_test
from trace_explain.model import make_classifier, fit_classifier

CFG = yaml.safe_load(open(config.CONFIGS / "trace.yaml", encoding="utf-8"))
MODEL_DIR = config.MODELS / "trace"
CACHE = config.RESULTS / "cache"

_NOT_INPUTS = ["MMSE_TOTAL", "FAQ_TOTAL", "HEIGHT_CM"]
ADNI_PRIMARY = "adni"
ADNI_VARIANTS = ["adni_no_logmem_delayed", "adni_no_logmem"]
MODELS = {
    "ppmi": dict(cohort="ppmi", drop=[]),
    "adni": dict(cohort="adni", drop=_NOT_INPUTS),
    "adni_no_logmem_delayed": dict(cohort="adni", drop=_NOT_INPUTS + ["LOGMEM_DELAYED"]),
    "adni_no_logmem": dict(cohort="adni", drop=_NOT_INPUTS + ["LOGMEM_DELAYED", "LOGMEM_IMMEDIATE"]),
    "adni_full": dict(cohort="adni", drop=[]),
}
COHORT = {
    "ppmi": dict(id="PATNO", pos="PIGD", neg="TD"),
    "adni": dict(id="RID", pos="Dementia", neg="CN"),
}

_DATA = {}


def load_cohort(cohort):
    """(development rows, locked-test rows, input columns). Cached after the first call."""
    if cohort in _DATA:
        return _DATA[cohort]
    if cohort == "ppmi":
        df = pd.read_csv(config.LONG_TABLE, low_memory=False)
        dd = pd.read_csv(config.DICTIONARY)
    else:
        df = pd.read_csv(config.ADNI_LONG_TABLE, low_memory=False)
        dd = pd.read_csv(config.ADNI_DICTIONARY)
    F = sorted(dd.loc[dd.bucket == "CHEAP_FEATURE", "column"])
    if cohort == "adni":
        # a few ADNI inputs are stored as text codes; turn them into integers, keep missing as NaN
        for c in F:
            if not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = pd.factorize(df[c], sort=True)[0].astype(float)
                df.loc[df[c] < 0, c] = np.nan
    df[F] = df[F].apply(pd.to_numeric, errors="coerce")
    dev, test = split_dev_test(df, cohort)
    _DATA[cohort] = (dev, test, F)
    return _DATA[cohort]


def features(model_name):
    spec = MODELS[model_name]
    _, _, F = load_cohort(spec["cohort"])
    missing = [c for c in spec["drop"] if c not in F]
    assert not missing, f"cannot drop absent features {missing}"
    return [c for c in F if c not in spec["drop"]]


def analysis_patients(cohort, visits="all"):
    """[(anonymous index, that patient's visits)] for locked-test patients with enough visits."""
    assert visits in ("all", "labelled"), visits
    _, test, _ = load_cohort(cohort)
    if visits == "labelled":
        test = test[test.LABEL.notna()]
    idc = COHORT[cohort]["id"]
    out = []
    eligible = (g for _, g in sorted(test.groupby(idc), key=lambda kv: kv[0]) if len(g) >= CFG["min_visits"])
    for i, g in enumerate(eligible):
        out.append((i, g.sort_values("VISIT_MONTH", kind="mergesort").reset_index(drop=True)))
    return out


def get_model(name):
    """Load models/trace/<name>.json, or train it on the development split and save it."""
    path = MODEL_DIR / f"{name}.json"
    if not path.exists():
        spec = MODELS[name]
        dev, _, _ = load_cohort(spec["cohort"])
        c = COHORT[spec["cohort"]]
        s = dev[dev.LABEL.isin([c["neg"], c["pos"]])]
        clf = fit_classifier(make_classifier(), s[features(name)].to_numpy(float), (s.LABEL == c["pos"]).astype(int))
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        clf.get_booster().save_model(path)
    b = Booster()
    b.load_model(path)
    return b


def locked_test_ba(name, b):
    spec = MODELS[name]
    _, test, _ = load_cohort(spec["cohort"])
    c = COHORT[spec["cohort"]]
    tt = test[test.LABEL.isin([c["neg"], c["pos"]])]
    pred = (te.margin(b, tt[features(name)].to_numpy(float)) > 0).astype(int)   # margin 0 = probability 0.5
    return balanced_accuracy_score((tt.LABEL == c["pos"]).astype(int), pred), len(tt)


def summarise_models():
    lines = []
    for name in MODELS:
        b = get_model(name)
        ba, n = locked_test_ba(name, b)
        lines.append(f"{name:<24} inputs {len(features(name)):>2}  trees {b.num_boosted_rounds()}  "
                     f"locked-test BA {ba:.3f} ({n} visits)  output range bound {te.tree_output_range(b):.3f}")
    lines.append("")
    for cohort in COHORT:
        for visits in ("all", "labelled"):
            T = np.array([len(g) for _, g in analysis_patients(cohort, visits)])
            lines.append(f"{cohort} [{visits} visits]: {len(T)} analysis patients; visits median {np.median(T):.0f}, "
                         f"range {T.min()}-{T.max()}, total {T.sum()}")
    print("\n".join(lines))
    return lines


# ----------------------------------------------------------------------- per-patient cache
def cache_dir(name, visits="all"):
    d = CACHE / (name if visits == "all" else f"{name}__{visits}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def compute(name, force=False, visits="all"):
    """For every analysis patient store F (T, T, d), the margins, the one-call TRACE totals
    and the visits themselves in results/cache/ (local only: these are patient-level arrays)."""
    b = get_model(name)
    F_cols = features(name)
    pats = analysis_patients(MODELS[name]["cohort"], visits)
    t0 = time.time()
    for k, (i, g) in enumerate(pats):
        out = cache_dir(name, visits) / f"p{i:04d}.npz"
        if out.exists() and not force:
            continue
        X = g[F_cols].to_numpy(float)
        F, diag_max = te.pairwise_F(b, X)
        tmp = out.with_name(out.stem + ".tmp.npz")      # write then rename, so a killed run leaves no half file
        np.savez(tmp, F=F, diag_max=diag_max, f=te.margin(b, X), u_bg=te.trace_via_background(b, X), X=X)
        os.replace(tmp, out)
        if (k + 1) % 50 == 0:
            print(f"  {name}: {k + 1}/{len(pats)} patients, {time.time() - t0:.0f}s", flush=True)
    print(f"{name} [{visits}]: cache complete ({len(pats)} patients, {time.time() - t0:.0f}s)")


def load_cache(name, visits="all"):
    """One dict per analysis patient, in anonymous-index order."""
    out = []
    for i, _ in analysis_patients(MODELS[name]["cohort"], visits):
        p = cache_dir(name, visits) / f"p{i:04d}.npz"
        if not p.exists():
            compute(name, visits=visits)
        z = np.load(p)
        out.append({k: z[k] for k in z.files} | {"idx": i})
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "models"
    if cmd == "models":
        summarise_models()
    elif cmd == "cache":
        for spec in (sys.argv[2:] or list(MODELS)):
            n, _, v = spec.partition(":")
            compute(n, visits=v or "all")
