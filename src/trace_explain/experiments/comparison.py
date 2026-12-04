"""Side-by-side comparison of all explanation methods.

Every method is scored on the same held-out patients, the same model and the same metric code.
Aggregates only.

Methods (explanation A(s->t) of the change between visits s < t of one patient):
    trace        u(t) - u(s), with u the mean over reference visits of Baseline Shapley
    direct       Baseline Shapley phi(s->t) (contrastive / counterfactual-baseline SHAP)
    chain        sum of consecutive steps (DeltaSHAP-style chaining)
    fixed_first  phi(1->t) - phi(1->s); fixed_last the same with the last visit
    population   standard SHAP per visit (interventional, 500 training visits as background), differenced
    path_dep     shap's default TreeSHAP per visit (path-dependent), differenced
    saabas       Saabas / TreeInterpreter attribution per visit (XGBoost approx_contribs), differenced
    ar1          our earlier AR(1)-SHAP, differenced; it needs a previous visit
LIME and KernelSHAP are not included: both need filled-in values or a background without
missing values, and we do not impute. KernelSHAP would only approximate the `population` row.

Parts
    table       per method: route disagreements over every triple s<q<t, add-up error, credit on
                inputs that never change, credit on inputs unchanged between the two visits,
                how often the top input differs from the direct comparison, and faithfulness at
                k = 1/3/5 (eps 0.05). For the methods that other modules also score, the numbers
                are printed next to theirs as a cross-check.
    background  standard SHAP with two more random 500-visit backgrounds: how often the top
                input of a change depends on which background was drawn
    retrain     retraining agreement for saabas, with path_dep recomputed as a check
    report      results/comparison/summary.md

    python -m trace_explain.experiments.comparison <part> [...]
"""
import json
import sys
from itertools import combinations

import numpy as np

from trace_explain import config
from trace_explain.experiments import common as tr
from trace_explain.experiments import baselines as tb
from trace_explain.experiments.route_problem import boot, seed_models, EPS_TOP
from trace_explain.experiments.stability import _row_spearman
from trace_explain import engine as te

OUT = config.RESULTS / "comparison"
PRIMARY = ["ppmi", tr.ADNI_PRIMARY]
METHODS = ["trace", "direct", "chain", "fixed_first", "fixed_last", "population", "path_dep", "saabas", "ar1"]
EPS, KS = 0.05, [1, 3, 5]
EXTRA_BG_SEEDS = [1, 2]


def save(part, name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{part}_{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"saved results/comparison/{part}_{name}.json", flush=True)


def load(part, name):
    p = OUT / f"{part}_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def saabas(booster, X):
    from xgboost import DMatrix

    c = booster.predict(DMatrix(np.asarray(X, float), missing=np.nan), pred_contribs=True, approx_contribs=True)
    return np.asarray(c, float)[:, :-1]


def _top(a):
    return np.where(np.abs(a).max(-1) > EPS_TOP, np.abs(a).argmax(-1), -1)


def _patients(name):
    """[(p, E)] with E = every method's T x T x d explanation array."""
    b = tr.get_model(name)
    pats = tr.load_cache(name)
    V, AR = tb.load_visit(name), tb.load_ar1(name)
    sa = saabas(b, np.vstack([p["X"] for p in pats]))
    out, off = [], 0
    for p in pats:
        T = len(p["X"])
        E = tb.explanations(p["F"], V[p["idx"]]["pop"], V[p["idx"]]["pd"],
                            AR[p["idx"]]["phi"] if p["idx"] in AR else None)
        s = sa[off:off + T]
        off += T
        E["saabas"] = s[None, :, :] - s[:, None, :]
        out.append((p, E))
    return b, out


# ---------------------------------------------------------------------------------- table
def table(name):
    b, data = _patients(name)
    per = {m: {k: [] for k in ["route_top", "route_gap", "addup_mean", "never", "unchanged", "vs_direct",
                               "faith1", "faith3", "faith5"]} for m in METHODS}
    addup_max = {m: 0.0 for m in METHODS}
    fa = {m: dict(pat=[], Xt=[], Xs=[], A=[], df=[], ft=[]) for m in METHODS}
    for pi, (p, E) in enumerate(data):
        X = p["X"]
        T = len(X)
        f = te.exact_margin(b, X)
        s, t = np.triu_indices(T, 1)
        tri = np.array([(a, q, c) for a in range(T) for q in range(a + 1, T) for c in range(q + 1, T)])
        const = np.all(te.nan_equal(X, X[[0]]), axis=0)
        same = te.nan_equal(X[s], X[t])
        d_top = _top(E["direct"][s, t])
        for m in METHODS:
            if m not in E:
                continue
            A = E[m]
            P = A[s, t]
            okp = np.isfinite(P).all(1)
            if not okp.any():
                continue
            # add-up
            e = np.abs(P[okp].sum(1) - (f[t] - f[s])[okp])
            addup_max[m] = max(addup_max[m], float(e.max()))
            per[m]["addup_mean"].append(float(e.mean()))
            # route contradictions over every triple
            if len(tri):
                dd, via = A[tri[:, 0], tri[:, 2]], A[tri[:, 0], tri[:, 1]] + A[tri[:, 1], tri[:, 2]]
                ok = np.isfinite(dd).all(1) & np.isfinite(via).all(1) & (np.abs(dd).max(1) > EPS_TOP) & (np.abs(via).max(1) > EPS_TOP)
                if ok.any():
                    per[m]["route_top"].append(float((_top(dd) != _top(via))[ok].mean()))
                    per[m]["route_gap"].append(float((np.abs(dd - via).sum(1)[ok] / np.abs(dd).sum(1)[ok]).mean()))
            a = np.abs(P[okp])
            tot = a.sum(1)
            if const.any() and a.sum() > 0:
                per[m]["never"].append(float(a[:, const].sum() / a.sum()))
            nz = tot > 0
            if nz.any():
                per[m]["unchanged"].append(float(((a * same[okp]).sum(1)[nz] / tot[nz]).mean()))
            if m != "direct":
                ok = (d_top[okp] >= 0) & (_top(P[okp]) >= 0)
                if ok.any():
                    per[m]["vs_direct"].append(float((d_top[okp] != _top(P[okp]))[ok].mean()))
            fa[m]["pat"].append(np.full(okp.sum(), pi)); fa[m]["Xt"].append(X[t[okp]]); fa[m]["Xs"].append(X[s[okp]])
            fa[m]["A"].append(P[okp]); fa[m]["df"].append((f[t] - f[s])[okp]); fa[m]["ft"].append(f[t][okp])
    # faithfulness, same protocol as analyses.py
    for m in METHODS:
        if not fa[m]["A"]:
            continue
        dct = {k: np.concatenate(v) for k, v in fa[m].items()}
        order = np.argsort(-np.abs(dct["A"]), axis=1, kind="stable")
        keep = np.abs(dct["df"]) >= EPS
        for k in KS:
            mask = np.zeros_like(dct["A"], bool)
            np.put_along_axis(mask, order[:, :k], True, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (dct["ft"] - te.exact_margin(b, np.where(mask, dct["Xs"], dct["Xt"]))) / dct["df"]
            for pi in range(len(data)):
                sel = keep & (dct["pat"] == pi)
                if sel.any():
                    per[m][f"faith{k}"].append(float(r[sel].mean()))
    res = {"model": name, "n_patients": len(data)}
    for m in METHODS:
        res[m] = {k: boot(v) for k, v in per[m].items() if v}
        res[m]["addup_max"] = addup_max[m]
    save("table", name, res)
    _check(name, res)


def _check(name, res):
    """Cross-check: print the difference from the same numbers computed by the other modules."""
    R = config.RESULTS
    msgs = []
    s6 = json.loads((R / "faithfulness" / f"faithfulness_{name}.json").read_text())["eps_0.05"]
    nv = json.loads((R / "stability" / "never_changing_credit.json").read_text())[name]
    un = json.loads((R / "supplement" / "unchanged.json").read_text())[name]
    ro = json.loads((R / "supplement" / "routes.json").read_text())[name]
    for m in METHODS:
        if m in s6 and "faith3" in res[m]:
            msgs.append(f"faith3 {m}: {abs(res[m]['faith3']['mean'] - s6[m]['recovered']['3']['mean']):.2e}")
        if m in nv and "never" in res[m]:
            msgs.append(f"never {m}: {abs(res[m]['never']['mean'] - nv[m]['share']['mean']):.2e}")
        if m in un and "unchanged" in res[m]:
            msgs.append(f"unchanged {m}: {abs(res[m]['unchanged']['mean'] - un[m]['mean_share']['mean']):.2e}")
        if m in ro["top_cause_differs_from_direct_all_pairs"] and "vs_direct" in res[m]:
            msgs.append(f"vs_direct {m}: {abs(res[m]['vs_direct']['mean'] - ro['top_cause_differs_from_direct_all_pairs'][m]['mean']):.2e}")
    msgs.append(f"route direct: {abs(res['direct']['route_top']['mean'] - ro['top_cause_differs']['mean']):.2e}")
    print(f"[{name}] difference from the other modules:", "; ".join(msgs), flush=True)


# ----------------------------------------------------------------------------- background
def background(name):
    b = tr.get_model(name)
    pats = tr.load_cache(name)
    V = tb.load_visit(name)
    X_all = np.vstack([p["X"] for p in pats])
    pops = [np.vstack([V[p["idx"]]["pop"] for p in pats])]
    check = float(np.abs(te.explainer(b, tb.population_background(name)).shap_values(X_all[:200]) - pops[0][:200]).max())
    for sd in EXTRA_BG_SEEDS:
        pops.append(te.explainer(b, tb.population_background(name, seed=sd)).shap_values(X_all))
    any_diff, pair_diff, visit_diff = [], [], []
    off = 0
    for p in pats:
        T = len(p["X"])
        s, t = np.triu_indices(T, 1)
        tops = np.array([_top(P[off:off + T][t] - P[off:off + T][s]) for P in pops])       # (3, pairs)
        vt = np.array([_top(P[off:off + T]) for P in pops])                                 # (3, visits)
        off += T
        ok = (tops >= 0).all(0)
        if ok.any():
            any_diff.append(float((tops[:, ok] != tops[0, ok]).any(0).mean()))
            pair_diff.append(float(np.mean([(tops[a, ok] != tops[c, ok]).mean() for a, c in combinations(range(len(pops)), 2)])))
        visit_diff.append(float((vt != vt[0]).any(0).mean()))
    save("background", name, dict(
        n_backgrounds=len(pops), background_size=int(tr.CFG["n_background_population"]),
        recompute_check_max_abs=check,
        change_top_cause_differs_across_any_background=boot(any_diff),
        change_top_cause_differs_between_two_backgrounds=boot(pair_diff),
        visit_top_cause_differs_across_any_background=boot(visit_diff)))


# -------------------------------------------------------------------------------- retrain
def retrain(name):
    pats = tr.load_cache(name)
    X_all = np.vstack([p["X"] for p in pats])
    A = {"saabas": [], "path_dep": []}
    for b in seed_models(name):
        sa = saabas(b, X_all)
        pdv = te.explainer(b, perturbation="tree_path_dependent").shap_values(X_all)
        per_m = {m: [] for m in A}
        off = 0
        for p in pats:
            T = len(p["X"])
            s, t = np.triu_indices(T, 1)
            for m, V in (("saabas", sa), ("path_dep", pdv)):
                v = V[off:off + T]
                per_m[m].append((v[None, :, :] - v[:, None, :])[s, t])
            off += T
        for m in A:
            A[m].append(per_m[m])
    res = {"model": name, "n_models": len(A["saabas"])}
    for m in A:
        vals = []
        for pi in range(len(pats)):
            v = np.array([_row_spearman(A[m][a][pi], A[m][c][pi]) for a, c in combinations(range(len(A[m])), 2)])
            v = np.nanmean(v, axis=0) if np.isfinite(v).any() else np.array([np.nan])
            v = v[np.isfinite(v)]
            vals.append(float(v.mean()) if len(v) else None)
        res[m] = boot(vals)
    old = json.loads((config.RESULTS / "stability" / f"retrain_{name}.json").read_text())["path_dep"]["mean"]
    print(f"[{name}] retrain check path_dep: {abs(res['path_dep']['mean'] - old):.2e}", flush=True)
    save("retrain", name, res)


# --------------------------------------------------------------------------------- report
LABEL = {"trace": "**TRACE**", "direct": "Direct pairwise SHAP (contrastive)", "chain": "Step-by-step chaining (DeltaSHAP-style)",
         "fixed_first": "Fixed first visit as reference", "fixed_last": "Fixed last visit as reference",
         "population": "Standard SHAP per visit (interventional)", "path_dep": "Default TreeSHAP per visit (path-dependent)",
         "saabas": "Saabas / TreeInterpreter per visit", "ar1": "AR(1)-SHAP (earlier project method)"}


def report():
    R = config.RESULTS
    T = {n: load("table", n) for n in PRIMARY}
    B = {n: load("background", n) for n in PRIMARY}
    RT = {n: load("retrain", n) for n in PRIMARY}
    s7r = {n: json.loads((R / "stability" / f"retrain_{n}.json").read_text()) for n in PRIMARY}
    s7d = {n: json.loads((R / "stability" / f"deletion_{n}.json").read_text()) for n in PRIMARY}
    ro = json.loads((R / "supplement" / "routes.json").read_text())

    def pc(n, m, k):
        v = T[n][m].get(k)
        return "n/a" if v is None else f"{100 * v['mean']:.1f}%"

    def f3(n, m, k):
        v = T[n][m].get(k)
        return "n/a" if v is None else f"{v['mean']:.3f}"

    def both(fn, m, k):
        return f"{fn(PRIMARY[1], m, k)} / {fn(PRIMARY[0], m, k)}"

    L = ["# Comparison of explanation methods (ADNI / PPMI)", "",
         "Same held-out patients, same XGBoost model, same metric code for every method "
         "(`src/trace_explain/experiments/comparison.py`). Each cell: ADNI primary (`" + PRIMARY[1] + "`, 475 patients) / "
         "PPMI (88 patients). Patient means; 95% patient-bootstrap intervals are in the JSON files. Aggregates only.", "",
         "## Table A: does the method give one answer that behaves correctly?", "",
         "| Method | Main cause changes with the route (visit triples) | Free choice that changes the answer | Add-up error (max) | Credit on inputs that never changed | Credit on inputs unchanged between the two visits |",
         "|---|---|---|---|---|---|"]
    ref = {n: ro[n]["reference_choice"] for n in PRIMARY}
    bg = {n: B[n]["change_top_cause_differs_between_two_backgrounds"]["mean"] if B[n] else None for n in PRIMARY}
    choice = {
        "trace": "none",
        "direct": "route through the visits (see previous column)",
        "chain": f"route: differs from the direct comparison in {both(pc, 'chain', 'vs_direct')} of pairs",
        "fixed_first": f"which visit is the reference: >1 possible main cause in {100 * ref[PRIMARY[1]]['pairs_with_more_than_one_top_cause']['mean']:.1f}% / {100 * ref[PRIMARY[0]]['pairs_with_more_than_one_top_cause']['mean']:.1f}% of pairs",
        "fixed_last": "same as fixed first (first vs last reference disagree in "
                      f"{100 * ref[PRIMARY[1]]['first_vs_last_reference_top_cause_differs']['mean']:.1f}% / {100 * ref[PRIMARY[0]]['first_vs_last_reference_top_cause_differs']['mean']:.1f}%)",
        "population": "background sample of other patients" + (f": main cause differs between two random backgrounds in {100 * bg[PRIMARY[1]]:.1f}% / {100 * bg[PRIMARY[0]]:.1f}% of pairs" if all(bg.values()) else ""),
        "path_dep": "none (fixed by the training data)",
        "saabas": "none (fixed by the tree paths; not a Shapley value)",
        "ar1": "forecast model (not measured)"}
    for m in METHODS:
        L.append(f"| {LABEL[m]} | {both(pc, m, 'route_top')} | {choice[m]} | "
                 f"{T[PRIMARY[1]][m]['addup_max']:.1e} / {T[PRIMARY[0]][m]['addup_max']:.1e} | {both(pc, m, 'never')} | {both(pc, m, 'unchanged')} |")
    L += ["", "## Table B: how good is the explanation?", "",
          "| Method | Main cause differs from the direct comparison of the same two visits | Faithfulness k=1 | k=3 | k=5 | Shift when a middle visit is deleted | Agreement after retraining |",
          "|---|---|---|---|---|---|---|"]

    def dele(n, m):
        if m in ("direct", "fixed_first", "fixed_last", "population", "path_dep", "saabas"):
            return "0*"
        try:
            return f"{s7d[n]['intermediate'][m]['max']['mean']:.3f}"
        except (KeyError, TypeError):
            return "n/a"

    def retr(n, m):
        if m in s7r[n] and isinstance(s7r[n][m], dict) and "mean" in s7r[n][m]:
            return f"{s7r[n][m]['mean']:.3f}"
        if RT[n] and m in RT[n]:
            return f"{RT[n][m]['mean']:.3f}"
        return "not run"

    for m in METHODS:
        vd = "(reference)" if m == "direct" else both(pc, m, "vs_direct")
        L.append(f"| {LABEL[m]} | {vd} | {both(f3, m, 'faith1')} | {both(f3, m, 'faith3')} | {both(f3, m, 'faith5')} | "
                 f"{dele(PRIMARY[1], m)} / {dele(PRIMARY[0], m)} | {retr(PRIMARY[1], m)} / {retr(PRIMARY[0], m)} |")
    L += ["", "Notes",
          "- Faithfulness: revert the top-k credited inputs of the later visit to the earlier visit's values; share of the "
          "score change recovered (eps 0.05). The direct comparison wins on its own pair by construction.",
          "- Deletion (mean over pairs of the largest per-input change, log-odds). 0* = the method does not use the other "
          "visits, so it cannot move when one is deleted; deleting the "
          "reference visit itself moves fixed-first / fixed-last a lot (`results/stability/summary.md`).",
          "- LIME and KernelSHAP were not run: they need filled-in values or a background without missing values, and "
          "we do not impute; KernelSHAP would approximate the standard-SHAP row.",
          "- The chaining row is chaining of Baseline Shapley steps, not the DeltaSHAP code (which targets LSTMs on ICU data)."]
    if all(B.values()):
        L += ["", "Standard SHAP background check: recomputing the stored background reproduces the cached values to "
              + ", ".join(f"{B[n]['recompute_check_max_abs']:.1e}" for n in PRIMARY) + "."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote results/comparison/summary.md")


if __name__ == "__main__":
    parts = dict(table=table, background=background, retrain=retrain)
    for a in sys.argv[1:]:
        if a == "report":
            report()
        else:
            for n in PRIMARY:
                parts[a](n)
