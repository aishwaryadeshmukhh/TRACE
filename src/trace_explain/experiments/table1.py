"""Table 1: cohort characteristics. Aggregates only.

Groups per cohort: development patients (training), locked test patients, analysis set (test
patients with >= 3 visits; TRACE results). Baseline = each patient's first visit in the file.
Sex codes are reported as stored; the label of each code must be checked against the source
data dictionary (PPMI SEX; ADNI PTDEMOG.PTGENDER) before publication.

    python -m trace_explain.experiments.table1
Output: results/data_description/TABLE1.md and table1.json
"""
import json

import numpy as np

from trace_explain import config
from trace_explain.experiments import common as tr

OUT = config.RESULTS / "data_description"


def _q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(median=float(np.median(v)), q1=float(np.quantile(v, .25)), q3=float(np.quantile(v, .75)), n=int(len(v)))


def _ms(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=int(len(v)))


def describe(df, c):
    idc = tr.COHORT[c]["id"]
    df = df.sort_values([idc, "VISIT_MONTH"])
    base = df.groupby(idc).first()
    per = df.groupby(idc)
    lab = df.LABEL.value_counts(dropna=False)
    out = dict(patients=int(df[idc].nunique()), visits=int(len(df)),
               visits_per_patient=_q(per.size()),
               follow_up_months=_q(per.VISIT_MONTH.max() - per.VISIT_MONTH.min()),
               baseline_age=_ms(base.AGE_AT_VISIT),
               sex_code_counts={str(k): int(v) for k, v in base.SEX.value_counts(dropna=False).items()},
               visit_labels={str(k): int(v) for k, v in lab.items()})
    if "YRS_SINCE_DIAGNOSIS" in df:
        out["baseline_years_since_diagnosis"] = _q(base.YRS_SINCE_DIAGNOSIS)
    if "EDUCATION_YEARS" in df:
        out["education_years"] = _ms(base.EDUCATION_YEARS)
    return out


def main():
    res = {}
    for c in ["ppmi", "adni"]:
        dev, test, _ = tr.load_cohort(c)
        idc = tr.COHORT[c]["id"]
        import pandas as pd
        ana = pd.concat([g for _, g in tr.analysis_patients(c)], ignore_index=True)
        res[c] = dict(development=describe(dev, c), locked_test=describe(test, c), analysis_set=describe(ana, c))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    def qf(d):
        return f"{d['median']:.0f} [{d['q1']:.0f}-{d['q3']:.0f}]"

    L = ["# Table 1: cohort characteristics (aggregates only)", "",
         "Baseline = first visit in the file. Median [IQR] or mean (SD). Sex shown as stored codes: "
         "**check the code labels in the PPMI and ADNI data dictionaries before publication.**", ""]
    for c, name in [("ppmi", "PPMI (TD vs PIGD)"), ("adni", "ADNI (CN vs dementia)")]:
        g = res[c]
        L += [f"## {name}", "", "| | Development (training) | Locked test | Analysis set (test, >= 3 visits) |", "|---|---|---|---|"]
        row = lambda lab, f: L.append(f"| {lab} | " + " | ".join(f(g[k]) for k in ["development", "locked_test", "analysis_set"]) + " |")
        row("Patients", lambda d: f"{d['patients']:,}")
        row("Visits", lambda d: f"{d['visits']:,}")
        row("Visits per patient", lambda d: qf(d["visits_per_patient"]))
        row("Follow-up, months", lambda d: qf(d["follow_up_months"]))
        row("Age at baseline, years", lambda d: f"{d['baseline_age']['mean']:.1f} ({d['baseline_age']['sd']:.1f})")
        row("Sex code counts", lambda d: ", ".join(f"{k}: {v}" for k, v in d["sex_code_counts"].items()))
        if "baseline_years_since_diagnosis" in g["development"]:
            row("Years since diagnosis at baseline", lambda d: f"{d['baseline_years_since_diagnosis']['median']:.1f} "
                f"[{d['baseline_years_since_diagnosis']['q1']:.1f}-{d['baseline_years_since_diagnosis']['q3']:.1f}]")
        if "education_years" in g["development"]:
            row("Education, years", lambda d: f"{d['education_years']['mean']:.1f} ({d['education_years']['sd']:.1f})")
        row("Visit labels", lambda d: ", ".join(f"{k}: {v:,}" for k, v in d["visit_labels"].items()))
        L.append("")
    (OUT / "TABLE1.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote results/data_description/TABLE1.md")


if __name__ == "__main__":
    main()
