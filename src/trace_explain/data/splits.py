"""Patient-level locked test split for both cohorts.

20% of patients are held out once, stratified on each patient's first available label, and
written to data/interim/. Every model is trained on the remaining 80% only. Splitting by
patient (not by visit) matters here: a PPMI patient has about 17 visits, so a visit-level
split would put the same person on both sides.

    python -m trace_explain.data.splits          # creates the two split files if missing
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from trace_explain import config

TEST_FRACTION = 0.20
TEST_SEED = 2026

COHORTS = {
    "ppmi": dict(table=config.LONG_TABLE, id="PATNO", file=config.INTERIM / "locked_test_patients.csv"),
    "adni": dict(table=config.ADNI_LONG_TABLE, id="RID", file=config.INTERIM / "locked_test_patients_adni.csv"),
}


def _patient_strata(df, id_col):
    """The label at each patient's earliest labelled visit (UNLABELLED if there is none)."""
    lab = df[df["LABEL"].notna()].sort_values([id_col, "VISIT_MONTH"])
    first = lab.groupby(id_col)["LABEL"].first()
    all_pats = pd.Index(sorted(df[id_col].unique()), name=id_col)
    return first.reindex(all_pats).fillna("UNLABELLED")


def make_locked_test_split(cohort, force=False):
    c = COHORTS[cohort]
    if c["file"].exists() and not force:
        return load_locked_test_patients(cohort)
    df = pd.read_csv(c["table"], low_memory=False)
    strata = _patient_strata(df, c["id"])
    _, test_pats = train_test_split(strata.index.to_numpy(), test_size=TEST_FRACTION,
                                    random_state=TEST_SEED, stratify=strata.to_numpy())
    test_pats = np.sort(test_pats)
    pd.DataFrame({c["id"]: test_pats, "BASELINE_LABEL": strata.loc[test_pats].to_numpy()}).to_csv(c["file"], index=False)
    return test_pats


def load_locked_test_patients(cohort):
    c = COHORTS[cohort]
    if not c["file"].exists():
        return make_locked_test_split(cohort)
    return np.sort(pd.read_csv(c["file"])[c["id"]].to_numpy())


def split_dev_test(df, cohort):
    """(development, locked test) rows of any frame that has the cohort's patient id."""
    id_col = COHORTS[cohort]["id"]
    test = df[id_col].isin(set(load_locked_test_patients(cohort).tolist()))
    return df.loc[~test].copy(), df.loc[test].copy()


if __name__ == "__main__":
    for cohort, c in COHORTS.items():
        pats = make_locked_test_split(cohort)
        df = pd.read_csv(c["table"], low_memory=False)
        dev, test = split_dev_test(df, cohort)
        print(f"{cohort}: {len(pats)} test patients; development {len(dev)} rows, test {len(test)} rows")
