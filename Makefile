# Full pipeline, in order. Needs the PPMI and ADNI extracts in data/raw/ (see data/README.md).
# Run everything with the default number of threads: the XGBoost models depend on it.

PY := PYTHONPATH=src python
EXP := trace_explain.experiments
MODELS := ppmi adni adni_no_logmem_delayed adni_no_logmem adni_full

.PHONY: data models cache exactness experiments comparison report test all

data:
	$(PY) -m trace_explain.data.preprocess_ppmi
	$(PY) -m trace_explain.data.preprocess_adni
	$(PY) -m trace_explain.data.splits

models:
	$(PY) -m $(EXP).common models

cache:
	$(PY) -m $(EXP).common cache $(MODELS) ppmi:labelled adni:labelled
	$(PY) -m $(EXP).baselines visit ppmi adni adni_no_logmem_delayed adni_no_logmem
	$(PY) -m $(EXP).baselines ar1 ppmi 0 1
	$(PY) -m $(EXP).baselines ar1 adni 0 1

exactness:
	$(PY) -m $(EXP).exactness

experiments:
	$(PY) -m $(EXP).route_problem
	$(PY) -m $(EXP).baselines additivity
	$(PY) -m $(EXP).analyses faithfulness
	$(PY) -m $(EXP).stability deletion
	$(PY) -m $(EXP).stability retrain
	$(PY) -m $(EXP).stability never
	$(PY) -m $(EXP).analyses sanity
	$(PY) -m $(EXP).analyses descriptive
	$(PY) -m $(EXP).supplement metrics missing unchanged routes calibration timing ppmi_items report

comparison:
	$(PY) -m $(EXP).comparison table background retrain report

report:
	$(PY) -m $(EXP).data_description
	$(PY) -m $(EXP).table1
	$(PY) -m $(EXP).figures
	$(PY) -m $(EXP).report

test:
	$(PY) -m pytest -q

all: data models cache exactness experiments comparison report
