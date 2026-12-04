"""Exactness checks on real held-out patients (trace_explain/experiments/exactness.py).

The first run fills results/cache/, which takes a while for the ADNI models; later runs
reuse it. Skipped when the processed cohorts are not present.

    python -m pytest tests/test_exactness.py -v
"""
import pytest

from trace_explain import config

pytestmark = pytest.mark.skipif(
    not (config.LONG_TABLE.exists() and config.ADNI_LONG_TABLE.exists()),
    reason="processed PPMI/ADNI cohorts not present",
)

GATE_MODELS = ["ppmi", "adni", "adni_no_logmem_delayed", "adni_no_logmem", "adni_full"]
_RESULTS = {}


def _gate(model):
    from trace_explain.experiments import exactness
    if model not in _RESULTS:
        _RESULTS[model] = exactness.run_gate(model)
    return _RESULTS[model], exactness.TOL


@pytest.mark.parametrize("model", GATE_MODELS)
def test_gate_G1_add_up(model):
    r, tol = _gate(model)
    assert r["G1_pair_max"] <= tol["add_up"], r["G1_pair_max"]
    assert r["G1_trajectory_max"] <= tol["add_up"], r["G1_trajectory_max"]


@pytest.mark.parametrize("model", GATE_MODELS)
def test_gate_G2_consistency(model):
    r, tol = _gate(model)
    assert r["G2_triple_max"] <= tol["consistency"], r["G2_triple_max"]
    assert r["G2_closed_vs_lstsq_max"] <= tol["consistency"], r["G2_closed_vs_lstsq_max"]
    assert r["G2_closed_vs_background_max"] <= tol["consistency"], r["G2_closed_vs_background_max"]


@pytest.mark.parametrize("model", GATE_MODELS)
def test_gate_G3_zero(model):
    r, tol = _gate(model)
    assert r["G3_constant_feature_cases"] > 0, "no never-changing feature found: G3a would be vacuous"
    assert r["G3_constant_feature_max"] <= tol["zero"], r["G3_constant_feature_max"]
    assert r["G3_unused_feature_max"] <= tol["zero"], r["G3_unused_feature_max"]


@pytest.mark.parametrize("model", GATE_MODELS)
def test_gate_G4_brute_force(model):
    r, tol = _gate(model)
    assert r["G4_pairs"] >= 2000, r["G4_pairs"]
    for cat in ["nan_ref", "nan_expl", "nan_both"]:
        if r["G4_available_by_nan_category"][cat] > 0:
            assert r["G4_pairs_by_nan_category"][cat] > 0, f"sample has no {cat} pair"
    assert r["G4_max"] <= tol["brute_force"], r["G4_max_by_nan_category"]
    assert r["G4_antisymmetry_max"] <= tol["brute_force"], r["G4_antisymmetry_max"]


@pytest.mark.parametrize("model", GATE_MODELS)
def test_fast_algorithm_matches_shap(model):
    r, tol = _gate(model)
    assert r["fast_pairs"] >= 2000, r["fast_pairs"]
    assert r["fast_max"] <= tol["brute_force"], r["fast_max"]
