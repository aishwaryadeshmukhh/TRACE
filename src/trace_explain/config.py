"""Paths used across the project. Everything is resolved from the repository root, so the
scripts work no matter which directory they are started from."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_PPMI = RAW / "ppmi_csv"
RAW_ADNI = RAW / "adni_csv"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

LONG_TABLE = PROCESSED / "ppmi_tdpigd_long.csv"
DICTIONARY = PROCESSED / "ppmi_tdpigd_dictionary.csv"
ADNI_LONG_TABLE = PROCESSED / "adni_dx_long.csv"
ADNI_DICTIONARY = PROCESSED / "adni_dx_dictionary.csv"

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"

for _p in (INTERIM, PROCESSED, MODELS):
    _p.mkdir(parents=True, exist_ok=True)
