"""Collect all results into results/REPORT.md (aggregates only).

Also writes the summary.md files for faithfulness, the sanity check and the descriptive
summaries, and adds the never-changing-input table to the stability section.

    python -m trace_explain.experiments.report
"""
import json

from trace_explain import config

from trace_explain.experiments.common import ADNI_PRIMARY as ADNI

R = config.RESULTS
KS = ["1", "2", "3", "4", "5"]
METHODS = ["trace", "direct", "chain", "fixed_first", "fixed_last", "population", "path_dep", "ar1"]


def f3(b):
    return f"{b['mean']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"


def faithfulness_md():
    L = ["# Faithfulness", "",
         "Set the top-k inputs (by |credit|) of the later visit back to the earlier visit's real values and measure "
         "the share of the score change recovered. Patient means, 95% patient-bootstrap CI. Pairs whose score changes "
         "by less than eps = 0.05 are skipped (0.01 / 0.1 / 0.25 as sensitivity). The direct comparison wins on its own "
         "pair by construction; what TRACE adds is consistency across all pairs.", "",
         "Figure: `results/figures/fig_faithfulness.png`.", ""]
    for n in ["ppmi", ADNI]:
        r = json.loads((R / "faithfulness" / f"faithfulness_{n}.json").read_text())
        e = r["eps_0.05"]
        L += [f"## {n} ({r['n_patients']} patients; eps 0.05: {e['trace']['n_pairs']} pairs kept, "
              f"{e['trace']['n_excluded']} excluded; AR(1): {e['ar1']['n_pairs']} pairs, s >= 1 only)", "",
              "| Method | k=1 | k=2 | k=3 | k=4 | k=5 |", "|---|---|---|---|---|---|"]
        for m in METHODS:
            L.append(f"| {m} | " + " | ".join(f3(e[m]["recovered"][k]) for k in KS) + " |")
        L += ["", "Paired TRACE minus method (> 0 = TRACE recovers more):", "",
              "| Method | k=1 | k=3 | k=5 |", "|---|---|---|---|"]
        for m, d in e["trace_minus_method"].items():
            L.append(f"| {m} | {f3(d['1'])} | {f3(d['3'])} | {f3(d['5'])} |")
        L += ["", "eps sensitivity (TRACE recovered at k = 1 / 3 / 5; best other method at k = 3):", ""]
        for eps in ["eps_0.01", "eps_0.05", "eps_0.1", "eps_0.25"]:
            x = r[eps]
            best = max(((m, x[m]["recovered"]["3"]["mean"]) for m in METHODS if m != "trace"), key=lambda t: t[1])
            L.append(f"- {eps}: TRACE {x['trace']['recovered']['1']['mean']:.3f} / {x['trace']['recovered']['3']['mean']:.3f} / "
                     f"{x['trace']['recovered']['5']['mean']:.3f} ({x['trace']['n_pairs']} pairs); best other at k=3: "
                     f"{best[0]} {best[1]:.3f}")
        L.append("")
    (R / "faithfulness" / "summary.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def sanity_md():
    L = ["# Sanity check: shuffled labels", "",
         "Retrained on the same development visits with each patient's baseline label permuted across patients "
         "(real visits, shuffled labels). TRACE is recomputed for the same locked-test patients.", "",
         "| Model | Shuffled-label model: locked-test BA | Spearman of per-feature mean abs(u), real vs shuffled | "
         "Per-visit Spearman of running totals (mean) | Total mean abs(u): real / shuffled |", "|---|---|---|---|---|"]
    sp = []
    for n in ["ppmi", ADNI]:
        r = json.loads((R / "sanity_check" / f"sanity_{n}.json").read_text())
        sp.append(r["spearman_mean_abs_u"])
        L.append(f"| {n} | {r['shuffled_test_ba']:.3f} | {r['spearman_mean_abs_u']:.2f} | {r['per_visit_spearman_mean']:.2f} | "
                 f"{r['mean_abs_u_total_real']:.2f} / {r['mean_abs_u_total_shuffled']:.2f} |")
    L += ["", "At the level of individual visits the explanations fall apart (per-visit agreement about 0). "
          f"The per-feature importance ranking keeps a weak-to-moderate correlation ({min(sp):.2f} to {max(sp):.2f}), because features that change more "
          "often or more strongly can receive credit even from a model with no real signal.", ""]
    (R / "sanity_check" / "summary.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def descriptive_md():
    L = ["# Descriptive summaries (not causal)", "",
         "Input groups: `configs/feature_groups.yaml`. TRACE explains what the "
         "model reacts to, not disease mechanisms. Medication can look important because sicker patients get more "
         "medication.", ""]
    for n in ["ppmi", ADNI]:
        r = json.loads((R / "descriptive" / f"descriptive_{n}.json").read_text())
        fl, m, w = r["flips"], r["measurement"], r["within_between"]
        L += [f"## {n}", "",
              f"**Model-predicted flips** (score crosses the decision threshold between consecutive visits): "
              f"{fl['n_model_flips']} ({fl['n_up']} towards the positive class, {fl['n_down']} away). "
              f"Consecutive pairs with both visits labelled: {fl['label_pairs_both_labelled']}; true-label flips: "
              f"{fl['label_flips']}; of these also model flips: {fl['label_flips_also_model_flips']}.", "",
              "| Group | Mean share of a flip's TRACE credit | Mean signed credit, flips up | flips down |", "|---|---|---|---|"]
        for g, v in sorted(fl["mean_share_by_group"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {g} | {100 * v:.1f}% | {fl['mean_signed_credit_up_by_group'].get(g, float('nan')):+.2f} | "
                     f"{fl['mean_signed_credit_down_by_group'].get(g, float('nan')):+.2f} |")
        L += ["", "Top features by mean share of flip credit: " + "; ".join(
            f"{k} {100 * v:.1f}%" for k, v in list(fl["mean_share_by_feature"].items())[:8]), "",
              f"**Measurement accounting:** {100 * m['share_abs_u_from_missingness_differences']:.1f}% of the total "
              f"absolute TRACE credit comes from comparisons where the feature's recorded/missing status differs (indicative; "
              f"not sign-separated)."]
        if m["by_phase"]:
            L.append("By ADNI study phase: " + "; ".join(f"{k} {100 * v['share']:.1f}% ({v['visits']} visits)"
                                                         for k, v in m["by_phase"].items()) + ".")
        L += ["", f"**Within vs between patient** (population SHAP = TRACE within-patient part + between-patient part b). "
              f"Identity check sum_j b_j(t) = patient mean score - background mean score at every visit: max error "
              f"{w['identity_max_error']:.1e} (tolerance {w['identity_tolerance']:.0e}): "
              f"**{'PASS' if w['identity_pass'] else 'FAIL'}**. Within-patient share of total credit: "
              f"{100 * w['share_within']:.1f}%.", "",
              "| Group | mean abs(within u) | mean abs(between b) |", "|---|---|---|"]
        for g, v in w["by_group"].items():
            L.append(f"| {g} | {v['mean_abs_within_u']:.3f} | {v['mean_abs_between_b']:.3f} |")
        L += ["", "| Feature (top 10) | mean abs(within u) | mean abs(between b) | within-patient SD of b |", "|---|---|---|---|"]
        for k, v in list(w["by_feature"].items())[:10]:
            L.append(f"| {k} | {v['mean_abs_within_u']:.3f} | {v['mean_abs_between_b']:.3f} | {v['within_patient_sd_of_b']:.3f} |")
        L.append("")
    (R / "descriptive" / "summary.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def never_md():
    d = json.loads((R / "stability" / "never_changing_credit.json").read_text())
    L = ["## Credit given to features that never change for the patient", "",
         "| Model | " + " | ".join(["trace", "chain", "direct", "fixed_first", "fixed_last", "population", "path_dep"]) + " |",
         "|---|---|---|---|---|---|---|---|"]
    for n, r in d.items():
        L.append(f"| {n} | " + " | ".join(
            f"{100 * r[m]['share']['mean']:.2f}% (max {r[m]['max_abs']:.2f})" for m in
            ["trace", "chain", "direct", "fixed_first", "fixed_last", "population", "path_dep"]) + " |")
    return "\n".join(L) + "\n"


def main():
    parts = ["# TRACE: full results", "", "Aggregates only; no patient identifiers.", ""]
    for p in [R / "exactness" / "summary.md", R / "route_problem" / "summary.md", R / "baselines" / "summary.md"]:
        parts.append(p.read_text(encoding="utf-8"))
    parts.append(faithfulness_md())
    parts.append((R / "stability" / "summary.md").read_text(encoding="utf-8"))
    parts.append(never_md())
    parts.append(sanity_md())
    parts.append(descriptive_md())
    (R / "REPORT.md").write_text("\n\n".join(parts), encoding="utf-8")
    print("results/REPORT.md written")


if __name__ == "__main__":
    main()
