"""
clean_data.py
=============
Load and clean the named MLNN diabetes workbook (a deliberately "dirtied"
Pima dataset) into a numeric feature matrix, and provide the group-aware,
leakage-safe building blocks used by run_experiment.py.

Project layout (the workbook lives in the ``data`` folder that sits NEXT TO
the script folder, not inside it)::

    <project>/
        scripts/   clean_data.py, run_experiment.py, README.md, requirements.txt,
                   visuals/, results_summary.json
        data/      MLNN_assignment_data_2026A.xlsx

All paths printed by these scripts are RELATIVE to <project> (the parent of
the script folder).

What the cleaning handles (confirmed by inspecting the raw cells):
  * Sheet row 1 is blank and the header is on sheet row 2  -> pandas header=1,
    so sheet row 3 is the first data record (df row 0).
  * There are NO blank cells; every missing value is a written token:
    '?', 'N/A'/'n/a', 'null', 'None', 'missing', 'zero', and the numeric
    sentinel '-999'. Tokens may carry stray spaces ('? ', ' missing ').
  * Numbers hide behind odd formatting: unit suffixes ('115 mg/dL',
    '74 mmHg', '34.2 kg/m2'), European decimal commas ('24,2' -> 24.2),
    and literal quote characters ('"0.627"', '"2"').
  * The target uses ten spellings plus integers (Positive/Pos/Yes/1/true
    vs Negative/Neg/No/0/false), collapsed to {1, 0}.

Biological zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI == 0)
and out-of-range Age (>100 or <18) are NOT masked here. They are masked
INSIDE each fold by BioAgeMask so that medians and scaling are fit on the
training portion only (see run_experiment.py).
"""
from __future__ import annotations
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# The script folder, and the project root one level above it.
SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
DATA_DIR = PROJECT / "data"           # sits NEXT TO the script folder (unchanged)
VISUALS_DIR = SCRIPTS / "visuals"     # beside the scripts
WORKBOOK_NAME = "MLNN_assignment_data_2026A.xlsx"

SEED = 733
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
BIO_ZERO = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
AGE_MIN, AGE_MAX = 18, 100
# Sheet row 1 is blank, sheet row 2 is the header, so df row 0 == sheet row 3.
SHEET_FIRST_DATA_ROW = 3


def rel(path) -> str:
    """Path relative to the project root, for tidy logging."""
    try:
        return os.path.relpath(Path(path).resolve(), PROJECT)
    except ValueError:
        return str(path)


def excel_row_to_pos(excel_row: int) -> int:
    """1-based Excel sheet row (counting the blank row and header) -> df row."""
    return int(excel_row) - SHEET_FIRST_DATA_ROW


def find_workbook() -> Path:
    """Return the named workbook in data/, else the first *.xlsx there."""
    named = DATA_DIR / WORKBOOK_NAME
    if named.exists():
        return named
    books = sorted(DATA_DIR.glob("*.xlsx"))
    if not books:
        raise FileNotFoundError(
            f"{rel(named)} not found and no other .xlsx in {rel(DATA_DIR)}/")
    return books[0]


# --------------------------------------------------------------------------
# cell-level parsing
# --------------------------------------------------------------------------
NA_TOKENS = {"?", "n/a", "na", "null", "none", "missing", "nan", "-999", "zero", ""}
_UNIT_RX = re.compile(r"\s*(mg/dl|mmhg|kg/m2|mu\s*u/ml)\s*$", re.I)
_EURO_RX = re.compile(r"^-?\d+,\d+$")        # decimal comma e.g. 24,2 / 0,351


def parse_number(v):
    """Coerce one raw cell (int/float/str) to float, or np.nan if missing."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v).strip().strip('"').strip()        # strip wrapping quotes
    if s.lower() in NA_TOKENS:                    # written missing token
        return np.nan
    s = _UNIT_RX.sub("", s).strip()               # strip unit suffix
    if _EURO_RX.match(s):                         # decimal comma -> dot
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


_POS = {"1", "yes", "pos", "positive", "true"}
_NEG = {"0", "no", "neg", "negative", "false"}


def parse_outcome(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    s = str(v).strip().strip('"').strip().lower()
    if s in _POS:
        return 1
    if s in _NEG:
        return 0
    return np.nan


def load_clean(path: Path | None = None):
    """Return (df, raw_sig).

    df       : DataFrame with the 8 numeric FEATURES + integer Outcome,
               NaN wherever a value was a written-missing token.
    raw_sig  : per-row signature of the RAW cells, so that exact-duplicate
               records receive the same group id (see make_groups).
    """
    path = Path(path) if path is not None else find_workbook()
    raw = pd.read_excel(path, header=1, dtype=object)     # header on sheet row 2
    raw = raw.iloc[:, :9]
    raw.columns = FEATURES + ["Outcome"]

    df = pd.DataFrame(index=raw.index)
    for c in FEATURES:
        df[c] = raw[c].map(parse_number)
    df["Outcome"] = raw["Outcome"].map(parse_outcome).astype("Int64")

    raw_sig = raw.map(str).agg("|".join, axis=1)          # raw-row fingerprint
    return df, raw_sig


def make_groups(raw_sig: pd.Series) -> np.ndarray:
    """Map identical raw rows to the same integer group id."""
    codes, _ = pd.factorize(raw_sig)
    return codes


# --------------------------------------------------------------------------
# per-fold preprocessing (fit on the training portion of each fold only)
# --------------------------------------------------------------------------
class BioAgeMask(BaseEstimator, TransformerMixin):
    """Mask biological zeros and out-of-range Age to NaN. Deterministic."""

    def __init__(self, columns=tuple(FEATURES)):
        self.columns = columns                 # stored verbatim (clone-safe)

    def fit(self, X, y=None):
        cols = list(self.columns)
        self.bio_idx_ = [cols.index(c) for c in BIO_ZERO]
        self.age_idx_ = cols.index("Age")
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        for j in self.bio_idx_:
            X[X[:, j] == 0, j] = np.nan
        age = X[:, self.age_idx_]
        age[(age > AGE_MAX) | (age < AGE_MIN)] = np.nan
        X[:, self.age_idx_] = age
        return X


def build_preprocessor():
    """Mask -> median-impute (+ missingness indicators) -> standardise."""
    return Pipeline([
        ("mask", BioAgeMask(tuple(FEATURES))),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])


def feature_names_after(fitted_preprocessor) -> list[str]:
    """Names coming out of the preprocessor: base features + '<feat>_missing'."""
    imp = fitted_preprocessor.named_steps["impute"]
    ind_cols = [f"{FEATURES[i]}_missing" for i in imp.indicator_.features_]
    return list(FEATURES) + ind_cols


if __name__ == "__main__":
    book = find_workbook()
    print(f"Reading {rel(book)}")
    df, raw_sig = load_clean(book)
    groups = make_groups(raw_sig)
    n_dup = int(np.sum(np.bincount(groups) > 1))
    print(f"records={len(df)}  features={len(FEATURES)}  duplicate_groups={n_dup}")
    print("class balance:",
          df["Outcome"].value_counts(normalize=True).round(3).to_dict())
    print("missing per feature after parsing:")
    print(df[FEATURES].isna().sum().to_string())
    for r in (15, 91):
        pos = excel_row_to_pos(r)
        print(f"excel row {r} (df row {pos}): Age={df['Age'].iloc[pos]}")
