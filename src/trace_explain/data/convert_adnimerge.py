"""Convert the tables we need from the ADNIMERGE2 R package into plain CSVs.

ADNI's current download is not one merged table but an R package with roughly 235 raw
tables, one .rda file each, under <package>/data/. We convert the 15 tables listed below
with pyreadr (no R installation needed) into data/raw/adni_csv/, and preprocess_adni.py
builds the analysis table from them.

ADSL fails to load with pyreadr (newer R storage format). We do not need it: PTDEMOG,
DXSUM and REGISTRY cover the same information.

    pip install pyreadr
    python -m trace_explain.data.convert_adnimerge /path/to/extracted/ADNIMERGE2
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "data" / "raw" / "adni_csv"

# visit registry, label source, demographics, and the routine clinical instruments
TABLES = [
    "REGISTRY", "VISITS", "PTDEMOG", "DXSUM",
    "MMSE", "MOCA", "CDR", "GDSCALE", "FAQ",
    "NEUROBAT", "ECOGPT", "ECOGSP", "NPIQ", "VITALS", "APOERES",
]


def find_package_root(search_root):
    """The first folder under search_root that has a data/ subfolder with several .rda files."""
    for data_dir in Path(search_root).rglob("data"):
        if data_dir.is_dir() and len(list(data_dir.glob("*.rda"))) > 5:
            return data_dir.parent
    return None


def main():
    try:
        import pyreadr
    except ImportError:
        sys.exit("pyreadr is needed: pip install pyreadr")

    search = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent
    pkg_root = find_package_root(search)
    if pkg_root is None:
        sys.exit(f"No extracted ADNIMERGE2 package (a folder with data/*.rda) found under {search}")
    data_dir = pkg_root / "data"
    print(f"Package: {pkg_root} ({len(list(data_dir.glob('*.rda')))} tables)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        src = data_dir / f"{name}.rda"
        if not src.exists():
            print(f"  {name:<10} not found in the package")
            continue
        try:
            df = next(iter(pyreadr.read_r(str(src)).values()))
        except Exception as e:  # pyreadr raises several different error types
            print(f"  {name:<10} could not be read: {str(e)[:80]}")
            continue
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"  {name:<10} {df.shape[0]:>7,} rows x {df.shape[1]:>3} columns")
    print(f"CSVs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
