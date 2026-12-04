"""Additional analyses: model metrics, missing values, unchanged inputs, run time and more.

All on real data; each part writes aggregates to results/supplement/<part>.json.

    metrics      locked-test balanced accuracy / AUC / sensitivity / specificity with
                 patient-bootstrap intervals
    missing      (a) step-by-step vs direct disagreement minus retraining noise, both on the same
                     subset of visit pairs: all, well-recorded end visits, same recorded inputs at
                     both ends, same recorded inputs along the whole path
                 (b) per input: share of TRACE credit coming from recorded/missing differences
                 (c) how well the recorded/missing pattern alone predicts the label (a model that
                     sees no values; trained on development, scored on the locked test set)
    unchanged    for every method: share of a pair's |credit| on inputs whose value is the same
                 at the two visits being compared
    timing       seconds per patient on this machine (all pairwise comparisons vs one call)
    ppmi_items   how often a PPMI questionnaire total rests on a partly answered form
    routes       how often the direct pairwise explanations disagree across routes s->q->t, and
                 how much a reference-visit method depends on which visit is the reference
    calibration  calibration and performance by sex and age group
    report       collect everything into results/supplement/summary.md

    python -m trace_explain.experiments.supplement <part> [...]
"""
import json
import os
import platform
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score

from trace_explain import config
from trace_explain.experiments import common as tr
from trace_explain.experiments import baselines as tb
from trace_explain.experiments.route_problem import boot, chain_of, seed_models, EPS_TOP
from trace_explain import engine as te
from trace_explain.model import make_classifier, fit_classifier

OUT = config.RESULTS / "supplement"
CURRENT = ["ppmi", tr.ADNI_PRIMARY] + tr.ADNI_VARIANTS
ALL_METRIC_MODELS = CURRENT + ["adni_full"]
PRIMARY = ["ppmi", tr.ADNI_PRIMARY]
WELL = {"ppmi": 0.8, "adni": 0.6}      # "well recorded" = at least this share of inputs recorded


def save(part, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{part}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"saved results/supplement/{part}.json")


# ------------------------------------------------------------------------------ metrics
def _scores(y, m):
    pred = (m > 0).astype(int)
    return dict(ba=balanced_accuracy_score(y, pred), auc=roc_auc_score(y, m),
                sensitivity=recall_score(y, pred), specificity=recall_score(y, pred, pos_label=0))


def _scores_ci(y, m, ids, n_boot):
    point = _scores(y, m)
    uniq = np.unique(ids)
    rows = {p: np.flatnonzero(ids == p) for p in uniq}
    rng = np.random.default_rng(tr.CFG["seeds"]["global"])
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        i = np.concatenate([rows[p] for p in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[i])) < 2:
            continue
        for k, v in _scores(y[i], m[i]).items():
            draws[k].append(v)
    return {k: dict(value=float(v), lo=float(np.percentile(draws[k], 2.5)),
                    hi=float(np.percentile(draws[k], 97.5))) for k, v in point.items()}


def metrics():
    res = {}
    for name in ALL_METRIC_MODELS:
        spec = tr.MODELS[name]
        c = tr.COHORT[spec["cohort"]]
        _, test, _ = tr.load_cohort(spec["cohort"])
        tt = test[test.LABEL.isin([c["neg"], c["pos"]])]
        y = (tt.LABEL == c["pos"]).astype(int).to_numpy()
        m = te.margin(tr.get_model(name), tt[tr.features(name)].to_numpy(float))
        res[name] = dict(n_features=len(tr.features(name)), n_test_patients_in_split=int(test[c["id"]].nunique()),
                         n_patients_scored=int(tt[c["id"]].nunique()), n_visits=int(len(tt)),
                         positive_class=c["pos"], positive_share=float(y.mean()),
                         **_scores_ci(y, m, tt[c["id"]].to_numpy(), tr.CFG["n_bootstrap"]))
    save("metrics", res)


# ------------------------------------------------------------------------------ missing
def _patients_F(name):
    """(F, X) per analysis patient, computed in memory with the fast leaf-path algorithm
    (the exactness checks show it equals the shap values)."""
    b = tr.get_model(name)
    leaves = te._leaf_paths(b)
    cols = tr.features(name)
    out = []
    for _, g in tr.analysis_patients(tr.MODELS[name]["cohort"]):
        X = g[cols].to_numpy(float)
        out.append((te.pairwise_F_fast(b, X, leaves), X))
    return out


def _subsets(name, name_data):
    """Per patient: gap pairs (t >= s+2; T >= 3 so (first, last) is one of them) with flags."""
    cut = WELL[tr.MODELS[name]["cohort"]]
    out = []
    for F, X in name_data:
        T = len(X)
        ch = chain_of(F)
        rec = ~np.isnan(X)
        frac = rec.mean(1)
        pairs = []
        for s in range(T):
            for t in range(s + 2, T):
                d, c = F[s, t], ch[s, t]
                if np.abs(d).max() <= EPS_TOP:
                    continue
                pairs.append(dict(
                    s=s, t=t, differs=float(np.abs(d).argmax() != (np.abs(c).argmax() if np.abs(c).max() > EPS_TOP else -1)),
                    first_last=(s == 0 and t == T - 1),
                    all=True,
                    well_recorded_ends=bool(min(frac[s], frac[t]) >= cut),
                    same_recorded_set_ends=bool((rec[s] == rec[t]).all()),
                    same_recorded_set_path=bool((rec[s:t + 1] == rec[s]).all())))
        out.append(pairs)
    return out


def _noise_per_pair(name, data, pairs):
    """For every pair: share of the 45 retrained-model pairs whose DIRECT top cause differs."""
    Xe = np.array([data[i][1][p["t"]] for i, ps in enumerate(pairs) for p in ps])
    Xr = np.array([data[i][1][p["s"]] for i, ps in enumerate(pairs) for p in ps])
    tops = []
    for b in seed_models(name):
        phi = te.baseline_shapley_batch(b, Xe, Xr)
        tops.append(np.where(np.abs(phi).max(1) > EPS_TOP, np.abs(phi).argmax(1), -1))
    tops = np.array(tops)
    num = np.zeros(len(Xe))
    den = np.zeros(len(Xe))
    for a, b_ in combinations(range(len(tops)), 2):
        ok = (tops[a] >= 0) & (tops[b_] >= 0)
        num += (tops[a] != tops[b_]) & ok
        den += ok
    rate = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    k = 0
    for ps in pairs:
        for p in ps:
            p["noise"] = rate[k]
            k += 1


def _drift_table(pairs):
    res = {}
    for scope in ["first_last", "gap_pairs"]:
        for sub in ["all", "well_recorded_ends", "same_recorded_set_ends", "same_recorded_set_path"]:
            drift, noise, diff, n_pairs = [], [], [], 0
            for ps in pairs:
                sel = [p for p in ps if p[sub] and (scope == "gap_pairs" or p["first_last"]) and np.isfinite(p["noise"])]
                if not sel:
                    continue
                n_pairs += len(sel)
                a = np.mean([p["differs"] for p in sel])
                b = np.mean([p["noise"] for p in sel])
                drift.append(a)
                noise.append(b)
                diff.append(a - b)
            res[f"{scope}__{sub}"] = dict(n_pairs=n_pairs, chain_vs_direct=boot(drift),
                                          retraining_noise=boot(noise), difference=boot(diff))
    return res


def _status_credit(name, data):
    """Per feature: share of sum |u| and the part contributed by comparisons in which that
    feature's recorded/missing status differs (indicative, not sign-separated)."""
    cols = tr.features(name)
    tot = np.zeros(len(cols))
    md = np.zeros(len(cols))
    for F, X in data:
        miss = np.isnan(X)
        differs = miss[:, None, :] != miss[None, :, :]
        tot += np.abs(F.mean(0)).sum(0)
        md += np.abs((F * differs).sum(0) / len(X)).sum(0)
    order = np.argsort(-tot)
    return dict(overall_share_from_status=float(md.sum() / tot.sum()),
                by_feature={cols[j]: dict(share_of_all_credit=float(tot[j] / tot.sum()),
                                          share_of_its_credit_from_status=float(md[j] / tot[j]) if tot[j] > 0 else 0.0)
                            for j in order})


def _pattern_only(name):
    spec = tr.MODELS[name]
    c = tr.COHORT[spec["cohort"]]
    dev, test, _ = tr.load_cohort(spec["cohort"])
    cols = tr.features(name)
    parts = []
    for d in (dev, test):
        s = d[d.LABEL.isin([c["neg"], c["pos"]])]
        parts.append((s[cols].isna().to_numpy(float), (s.LABEL == c["pos"]).astype(int).to_numpy(), s))
    (Xd, yd, sd), (Xt, yt, st) = parts
    clf = fit_classifier(make_classifier(), Xd, yd)
    m = te.margin(clf.get_booster(), Xt)
    gap = {f: dict(neg=float(sd.loc[sd.LABEL == c["neg"], f].isna().mean()),
                   pos=float(sd.loc[sd.LABEL == c["pos"], f].isna().mean())) for f in cols}
    return dict(**_scores_ci(yt, m, st[c["id"]].to_numpy(), tr.CFG["n_bootstrap"]),
                training_missing_share_by_class=gap, neg=c["neg"], pos=c["pos"])


def missing():
    res = {}
    for name in CURRENT:
        data = _patients_F(name)
        pairs = _subsets(name, data)
        _noise_per_pair(name, data, pairs)
        res[name] = dict(drift_by_subset=_drift_table(pairs), status_credit=_status_credit(name, data),
                         pattern_only_model=_pattern_only(name))
        print("done", name, flush=True)
    save("missing", res)


# ---------------------------------------------------------------------------- unchanged
def unchanged():
    res = {}
    for name in PRIMARY:
        pats = tr.load_cache(name)
        V = tb.load_visit(name)
        AR = tb.load_ar1(name)
        per = {m: [] for m in tb.METHODS}
        big = {m: [0, 0] for m in tb.METHODS}
        for p in pats:
            X = p["X"]
            s, t = np.triu_indices(len(X), 1)
            same = te.nan_equal(X[s], X[t])
            E = tb.explanations(p["F"], V[p["idx"]]["pop"], V[p["idx"]]["pd"],
                                AR[p["idx"]]["phi"] if p["idx"] in AR else None)
            for m in tb.METHODS:
                if m not in E:
                    continue
                a = np.abs(E[m][s, t])
                ok = np.isfinite(a).all(1) & (np.nan_to_num(a).sum(1) > 0)
                if not ok.any():
                    continue
                tot = a[ok].sum(1)
                per[m].append(float(((a[ok] * same[ok]).sum(1) / tot).mean()))
                big[m][0] += int(((a[ok] / tot[:, None])[same[ok]] > 0.10).sum())
                big[m][1] += int(same[ok].sum())
        res[name] = {m: dict(mean_share=boot(per[m]),
                             cases_over_10pct=big[m][0] / big[m][1] if big[m][1] else None,
                             n_cases=big[m][1]) for m in tb.METHODS if per[m]}
    save("unchanged", res)


# ------------------------------------------------------------------------------- timing
def timing():
    cpu = platform.processor() or "unknown"
    res = {"machine": dict(cpu=cpu, logical_cores=os.cpu_count(), platform=platform.platform(),
                           python=platform.python_version(),
                           note="single process, one patient at a time; model and explainer import excluded")}
    for name in PRIMARY:
        b = tr.get_model(name)
        cols = tr.features(name)
        pats = tr.analysis_patients(tr.MODELS[name]["cohort"])
        X0 = pats[0][1][cols].to_numpy(float)
        te.pairwise_F(b, X0)                                   # warm-up
        full, one, T = [], [], []
        for _, g in pats:
            X = g[cols].to_numpy(float)
            t0 = time.perf_counter()
            F, _ = te.pairwise_F(b, X)
            te.trace_from_F(F)
            full.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            te.trace_via_background(b, X)
            one.append(time.perf_counter() - t0)
            T.append(len(X))
        summ = lambda v: dict(mean=float(np.mean(v)), median=float(np.median(v)),
                              p90=float(np.quantile(v, .9)), max=float(np.max(v)))
        res[name] = dict(n_patients=len(pats), median_visits=float(np.median(T)),
                         all_pairs_plus_inconsistency_seconds=summ(full),
                         trace_one_call_seconds=summ(one))
        print("done", name, flush=True)
    save("timing", res)


# --------------------------------------------------------------------------- ppmi items
def ppmi_items():
    raw = config.RAW_PPMI
    table = pd.read_csv(config.LONG_TABLE, low_memory=False)
    forms = {
        "SCOPA_AUT_TOTAL": ("SCOPA-AUT_16Aug2026.csv", [f"SCAU{i}" for i in range(1, 26)], True),
        "GDS_TOTAL": ("Geriatric_Depression_Scale__Short_Version__16Aug2026.csv",
                      ["GDSSATIS", "GDSDROPD", "GDSEMPTY", "GDSBORED", "GDSGSPIR", "GDSAFRAD", "GDSHAPPY",
                       "GDSHLPLS", "GDSHOME", "GDSMEMRY", "GDSALIVE", "GDSWRTLS", "GDSENRGY", "GDSHOPLS", "GDSBETER"], False),
        "STAI_TOTAL": ("State-Trait_Anxiety_Inventory_for_Adults_16Aug2026.csv", [f"STAIAD{i}" for i in range(1, 41)], False),
        "ESS_TOTAL": ("Epworth_Sleepiness_Scale_16Aug2026.csv", [f"ESS{i}" for i in range(1, 9)], False),
        "RBDSQ_TOTAL": ("REM_Sleep_Behavior_Disorder_Screening_Questionnaire_16Aug2026.csv",
                        ["DRMVIVID", "DRMAGRAC", "DRMNOCTB", "SLPLMBMV", "SLPINJUR", "DRMVERBL", "DRMFIGHT",
                         "DRMUMV", "DRMOBJFL", "MVAWAKEN", "DRMREMEM", "SLPDSTRB"], False),
    }
    res = {}
    for total, (fname, items, has_na9) in forms.items():
        d = pd.read_csv(raw / fname, low_memory=False)
        cols = [c for c in items if c in d.columns]
        v = d[cols].apply(pd.to_numeric, errors="coerce")
        n9 = (v == 9).sum(axis=1) if has_na9 else pd.Series(0, index=d.index)
        if has_na9:
            v = v.mask(v == 9)
        d = d.assign(_missing=v.isna().sum(axis=1), _n9=n9, _check=v.sum(axis=1, min_count=1))
        d = d.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")
        m = table[["PATNO", "EVENT_ID", total]].merge(d[["PATNO", "EVENT_ID", "_missing", "_n9", "_check"]],
                                                      on=["PATNO", "EVENT_ID"], how="left")
        m = m[m[total].notna()]
        mismatch = int((~np.isclose(m[total], m["_check"])).sum())
        blank = (m["_missing"] - m["_n9"]) > 0
        res[total] = dict(items_in_form=len(cols), items_listed=len(items), visits_with_total=int(len(m)),
                          rebuilt_total_mismatches=mismatch,
                          share_with_any_item_not_summed=float((m["_missing"] > 0).mean()),
                          share_with_a_blank_item=float(blank.mean()),
                          share_with_not_applicable_code=float((m["_n9"] > 0).mean()),
                          share_with_blank_over_20pct_of_items=float(((m["_missing"] - m["_n9"]) > 0.2 * len(cols)).mean()))
    save("ppmi_items", res)


# ------------------------------------------------------------------------------- report
def _ci(d, pct=True):
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return f"{f(d['mean'])} [{f(d['lo'])}, {f(d['hi'])}]" if "mean" in d else f"{f(d['value'])} [{f(d['lo'])}, {f(d['hi'])}]"


def report():
    """Assemble results/supplement/summary.md from whatever part files exist. No new computation."""
    def load(part):
        p = OUT / f"{part}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    L = ["# Additional analyses", "",
         "Aggregates only; no patient identifiers. Every number is produced by `supplement.py` "
         "from the files in this folder. Intervals are 95% patient-bootstrap intervals.", ""]
    m = load("metrics")
    if m:
        L += ["## 1. Locked-test performance of every model (visit-level, patient-bootstrap CI)", "",
              "| Model | Features | Test patients scored | Test visits | Balanced accuracy | AUC | Sensitivity | Specificity |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in m.items():
            L.append(f"| {k} | {v['n_features']} | {v['n_patients_scored']} | {v['n_visits']} | {_ci(v['ba'], False)} | "
                     f"{_ci(v['auc'], False)} | {_ci(v['sensitivity'], False)} | {_ci(v['specificity'], False)} |")
        L += ["", "Positive class: PIGD (PPMI) and dementia (ADNI).", ""]
    mi = load("missing")
    if mi:
        L += ["## 2. Is the step-by-step vs direct disagreement explained by missing values?", "",
              "Disagreement = share of pairs whose top cause differs between step-by-step and direct. Noise = the same "
              "share between two retrained models (45 pairs of 10 seeds), on the SAME pairs. Difference = disagreement "
              "minus noise (percentage points).", ""]
        for name, v in mi.items():
            L += [f"### {name}", "", "| Scope / subset | Pairs | Disagreement | Retraining noise | Difference |", "|---|---|---|---|---|"]
            for k, d in v["drift_by_subset"].items():
                L.append(f"| {k.replace('__', ' / ')} | {d['n_pairs']} | {_ci(d['chain_vs_direct'])} | "
                         f"{_ci(d['retraining_noise'])} | {_ci(d['difference'])} |")
            sc = v["status_credit"]
            L += ["", f"Share of TRACE credit coming from comparisons where a feature's recorded/missing status differs: "
                  f"**{100 * sc['overall_share_from_status']:.1f}%** (indicative; the two parts are not sign-separated).", "",
                  "| Feature | Share of all credit | Of which from record status |", "|---|---|---|"]
            for f, d in list(sc["by_feature"].items())[:8]:
                L.append(f"| {f} | {100 * d['share_of_all_credit']:.1f}% | {100 * d['share_of_its_credit_from_status']:.1f}% |")
            po = v["pattern_only_model"]
            L += ["", f"Model that sees only WHICH inputs were recorded (no values): locked-test balanced accuracy "
                  f"{_ci(po['ba'], False)}, AUC {_ci(po['auc'], False)}.", ""]
    u = load("unchanged")
    if u:
        L += ["## 3. Credit given to inputs that did not change between the two visits", "",
              "Mean over patients of the share of a pair's total |credit| that sits on inputs with identical values at the "
              "two visits. Direct pairwise is exactly 0 by construction. This is a measured property, not a guarantee.", "",
              "| Cohort | Method | Mean share | Cases above 10% of pair credit |", "|---|---|---|---|"]
        for name, v in u.items():
            for meth, d in v.items():
                L.append(f"| {name} | {meth} | {_ci(d['mean_share'])} | {100 * (d['cases_over_10pct'] or 0):.2f}% |")
        L.append("")
    t = load("timing")
    if t:
        L += ["## 4. Run time on this machine", "", f"Machine: {t['machine']['cpu']}, {t['machine']['logical_cores']} logical cores, "
              f"{t['machine']['platform']}, Python {t['machine']['python']}. {t['machine']['note']}.", "",
              "| Cohort | Patients | Median visits | All pairs + inconsistency score (s, mean / median / p90 / max) | TRACE, one call (s, mean / median / p90 / max) |",
              "|---|---|---|---|---|"]
        for name, v in t.items():
            if name == "machine":
                continue
            a, b = v["all_pairs_plus_inconsistency_seconds"], v["trace_one_call_seconds"]
            f = lambda d: " / ".join(f"{d[k]:.2f}" for k in ("mean", "median", "p90", "max"))
            L.append(f"| {name} | {v['n_patients']} | {v['median_visits']:.0f} | {f(a)} | {f(b)} |")
        L.append("")
    pi = load("ppmi_items")
    if pi:
        L += ["## 5. PPMI questionnaire totals rest on partly answered forms?", "",
              "| Total | Totals rebuilt that disagree with the stored total | Visits with any item not summed | Blank item | N/A code (9) | Over 20% items blank |",
              "|---|---|---|---|---|---|"]
        for k, d in pi.items():
            L.append(f"| {k} | {d['rebuilt_total_mismatches']} of {d['visits_with_total']} | "
                     f"{100 * d['share_with_any_item_not_summed']:.2f}% | {100 * d['share_with_a_blank_item']:.2f}% | "
                     f"{100 * d['share_with_not_applicable_code']:.2f}% | {100 * d['share_with_blank_over_20pct_of_items']:.2f}% |")
        L.append("")
    ro = load("routes")
    if ro:
        L += ["## 6. Route contradictions and agreement with the direct comparison", "",
              "Direct pairwise explanations over every triple s < q < t: share where the top cause of s->t differs from "
              "that of s->q plus q->t, and the mean relative L1 gap. TRACE is 0 on both by construction.", "",
              "| Cohort | Triples | Top cause differs across routes | Relative gap |", "|---|---|---|---|"]
        for name, v in ro.items():
            L.append(f"| {name} | {v['n_triples']} | {_ci(v['top_cause_differs'])} | {_ci(v['relative_l1_gap'])} |")
        L += ["", "Every method, all visit pairs: share whose top cause differs from the direct comparison of the same two visits.", "",
              "| Cohort | Method | Top cause differs from direct |", "|---|---|---|"]
        for name, v in ro.items():
            for m, d in v["top_cause_differs_from_direct_all_pairs"].items():
                L.append(f"| {name} | {m} | {_ci(d)} |")
        L.append("")
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote results/supplement/summary.md")


# ------------------------------------------------------------------------------- routes
def routes():
    """Route contradictions of the DIRECT pairwise explanations over every triple s < q < t:
    direct(s->t) versus direct(s->q) + direct(q->t). TRACE is 0 on both measures by Theorem 1."""
    res = {}
    for name in PRIMARY:
        rel, top, n = [], [], 0
        for p in tr.load_cache(name):
            F = p["F"]
            T = F.shape[0]
            if T < 3:
                continue
            s, q, t = np.array([(a, b, c) for a in range(T) for b in range(a + 1, T) for c in range(b + 1, T)]).T
            d, via = F[s, t], F[s, q] + F[q, t]
            ok = (np.abs(d).max(1) > EPS_TOP) & (np.abs(via).max(1) > EPS_TOP)
            if not ok.any():
                continue
            n += int(ok.sum())
            rel.append(float((np.abs(d - via).sum(1)[ok] / np.abs(d).sum(1)[ok]).mean()))
            top.append(float((np.abs(d).argmax(1) != np.abs(via).argmax(1))[ok].mean()))
        # every method: how often its top cause for s->t differs from the direct comparison of s and t
        V, AR = tb.load_visit(name), tb.load_ar1(name)
        agree = {m: [] for m in tb.METHODS}
        for p in tr.load_cache(name):
            F = p["F"]
            E = tb.explanations(F, V[p["idx"]]["pop"], V[p["idx"]]["pd"],
                                AR[p["idx"]]["phi"] if p["idx"] in AR else None)
            a, b = np.triu_indices(F.shape[0], 1)
            d = F[a, b]
            for m in tb.METHODS:
                if m not in E or m == "direct":
                    continue
                e = E[m][a, b]
                ok = np.isfinite(e).all(1) & (np.abs(d).max(1) > EPS_TOP) & (np.abs(np.nan_to_num(e)).max(1) > EPS_TOP)
                if ok.any():
                    agree[m].append(float((np.abs(d).argmax(1) != np.abs(np.nan_to_num(e)).argmax(1))[ok].mean()))
        # how many different answers does a REFERENCE-based method give for the same pair, depending only on
        # which of the patient's visits is chosen as the reference r: A_r(s->t) = phi(r->t) - phi(r->s)
        multi, ndist, ff_fl = [], [], []
        for p in tr.load_cache(name):
            F = p["F"]
            T = F.shape[0]
            a, b = np.triu_indices(T, 1)
            A = F[:, b, :] - F[:, a, :]                       # (reference r, pair, feature)
            ok = (np.abs(A).max(2) > EPS_TOP).all(0)
            if not ok.any():
                continue
            tops = np.abs(A[:, ok]).argmax(2)                 # (r, pair)
            k = np.array([len(np.unique(tops[:, i])) for i in range(tops.shape[1])])
            multi.append(float((k > 1).mean()))
            ndist.append(float(k.mean()))
            ff_fl.append(float((tops[0] != tops[T - 1]).mean()))
        ref = dict(pairs_with_more_than_one_top_cause=boot(multi), mean_number_of_distinct_top_causes=dict(
                       mean=float(np.mean(ndist)), median=float(np.median(ndist))),
                   first_vs_last_reference_top_cause_differs=boot(ff_fl))
        res[name] = dict(n_triples=n, top_cause_differs=boot(top), relative_l1_gap=boot(rel), reference_choice=ref,
                         top_cause_differs_from_direct_all_pairs={m: boot(v) for m, v in agree.items() if v},
                         note="patient means; TRACE is exactly 0 on the route measures by construction")
    save("routes", res)


# --------------------------------------------------------------------------- calibration
def calibration():
    """Locked-test calibration (Brier, calibration intercept and slope, 10-bin table) and
    performance by sex code and age group, main models. Balanced sample weights pull the
    probabilities toward 0.5, so some miscalibration is expected; we report it as is."""
    from sklearn.linear_model import LogisticRegression
    res = {}
    for name in PRIMARY:
        spec = tr.MODELS[name]
        c = tr.COHORT[spec["cohort"]]
        _, test, _ = tr.load_cohort(spec["cohort"])
        tt = test[test.LABEL.isin([c["neg"], c["pos"]])].reset_index(drop=True)
        y = (tt.LABEL == c["pos"]).astype(int).to_numpy()
        m = te.margin(tr.get_model(name), tt[tr.features(name)].to_numpy(float))
        p = 1 / (1 + np.exp(-m))
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(m.reshape(-1, 1), y)
        cil = float(np.log(y.mean() / (1 - y.mean())) - np.log(p.mean() / (1 - p.mean())))
        bins = np.clip((p * 10).astype(int), 0, 9)
        table = [dict(bin=f"{b / 10:.1f}-{(b + 1) / 10:.1f}", n=int((bins == b).sum()),
                      mean_predicted=float(p[bins == b].mean()) if (bins == b).any() else None,
                      observed=float(y[bins == b].mean()) if (bins == b).any() else None) for b in range(10)]
        sub = {}
        age = tt.AGE_AT_VISIT.to_numpy(float)
        groups = {f"sex_code_{int(k)}": tt.SEX.to_numpy() == k for k in sorted(tt.SEX.dropna().unique())}
        groups.update({"age_lt_65": age < 65, "age_65_75": (age >= 65) & (age < 75), "age_ge_75": age >= 75})
        for g, mask in groups.items():
            if mask.sum() > 20 and len(np.unique(y[mask])) == 2:
                sub[g] = dict(n_visits=int(mask.sum()), n_patients=int(tt.loc[mask, c["id"]].nunique()),
                              positive_share=float(y[mask].mean()),
                              **_scores_ci(y[mask], m[mask], tt.loc[mask, c["id"]].to_numpy(), tr.CFG["n_bootstrap"]))
        res[name] = dict(brier=float(np.mean((p - y) ** 2)), calibration_slope=float(lr.coef_[0][0]),
                         calibration_in_the_large_logit=cil, observed_positive_share=float(y.mean()),
                         mean_predicted_probability=float(p.mean()), bins=table, subgroups=sub,
                         note="balanced sample weights in training move probabilities toward 0.5 by design")
    save("calibration", res)


if __name__ == "__main__":
    parts = dict(metrics=metrics, missing=missing, unchanged=unchanged, timing=timing, ppmi_items=ppmi_items, report=report, routes=routes, calibration=calibration)
    for a in sys.argv[1:]:
        parts[a]()
