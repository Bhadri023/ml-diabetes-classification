"""Read and normalize the assignment workbook without learning fit statistics."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURES = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
]
TARGET = "Outcome / Target"
MISSING_TOKENS = {"", "?", "n/a", "na", "n.a.", "none", "null", "missing", "nan"}
UNIT_SUFFIX = re.compile(r"\s*(mg/dl|mmhg|kg/m2)\s*$", flags=re.IGNORECASE)
ZERO_IS_MISSING = [
    "BMI",
    "Insulin (mu U/ml)",
    "SKIN_THICKNESS",
    "Blood Pressure",
    "glucose_level (mg/dL)",
]
WORKBOOK_NAME = "MLNN_assignment_data_2026A.xlsx"


def script_directory() -> Path:
    return Path(__file__).resolve().parent


def default_workbook_path() -> Path:
    """Look one directory above the scripts, then inside data/."""
    return script_directory().parent / "data" / WORKBOOK_NAME


def parse_numeric_cell(value: Any) -> float:
    """Parse numeric spellings, comma decimals, known units, and missing markers."""
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().strip('"').strip()
    if text.casefold() in MISSING_TOKENS:
        return np.nan
    text = UNIT_SUFFIX.sub("", text).strip().replace(",", ".")
    if text.casefold() == "zero":
        text = "0"
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def normalize_target(value: Any) -> int:
    text = str(value).strip().strip('"').strip().casefold()
    if text in {"1", "true", "yes", "pos", "positive"}:
        return 1
    if text in {"0", "false", "no", "neg", "negative"}:
        return 0
    raise ValueError(f"Unrecognized target value: {value!r}")


def apply_domain_masks(numeric: pd.DataFrame) -> pd.DataFrame:
    """Apply the requested domain masks to a copy; no learned values are used."""
    result = numeric.copy()
    result.loc[(result["Age"] < 18) | (result["Age"] > 100), "Age"] = np.nan
    for column in ZERO_IS_MISSING:
        result.loc[result[column] == 0, column] = np.nan
    return result


def _group_key(row: pd.Series, target: int) -> tuple[Any, ...]:
    """Build a group key from tidied source values before domain masking."""
    values = [None if pd.isna(value) else round(float(value), 12) for value in row]
    values.append(int(target))
    return tuple(values)


def load_clean_data(workbook_path: str | Path | None = None) -> dict[str, Any]:
    """Read every record; assign original matching groups before domain masks.

    Cell spellings are normalized first. Group IDs are then assigned from these
    tidied, unmasked source values so masking cannot merge distinct source
    groups. Fold pipelines apply domain masks, create missing flags, fit median
    imputers, and fit scalers independently.
    """
    path = Path(workbook_path) if workbook_path is not None else default_workbook_path()
    if not path.is_file():
        raise FileNotFoundError(f"Workbook not found: {path}")
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError("Install openpyxl to read the source workbook.") from exc

    worksheet = load_workbook(path, data_only=True, read_only=True).active
    headers = [str(worksheet.cell(2, col).value).strip() for col in range(1, 10)]
    required = FEATURES + [TARGET]
    if headers != required:
        raise ValueError(f"Unexpected workbook headers: {headers!r}")

    rows: list[list[Any]] = []
    excel_rows: list[int] = []
    for excel_row in range(3, worksheet.max_row + 1):
        values = [worksheet.cell(excel_row, col).value for col in range(1, 10)]
        if all(value is None for value in values):
            continue
        rows.append(values)
        excel_rows.append(excel_row)

    raw = pd.DataFrame(rows, columns=required, index=excel_rows)
    raw.index.name = "spreadsheet_row"
    numeric_raw = pd.DataFrame(index=raw.index)
    for column in FEATURES:
        numeric_raw[column] = raw[column].map(parse_numeric_cell).astype(float)
    target = raw[TARGET].map(normalize_target).astype(int).rename(TARGET)

    # Assign groups before the age/zero masks are applied.
    keys = [_group_key(numeric_raw.loc[row_id], int(target.loc[row_id])) for row_id in raw.index]
    codes, _ = pd.factorize(pd.Series(keys, index=raw.index), sort=False)
    groups = pd.Series(codes, index=raw.index, name="group_id")
    numeric_masked = apply_domain_masks(numeric_raw)

    return {
        "workbook_path": path,
        "raw": raw,
        "numeric_raw": numeric_raw,
        "numeric": numeric_masked,
        "target": target,
        "groups": groups,
        "row_ids": pd.Series(raw.index, index=raw.index, name="spreadsheet_row"),
    }


if __name__ == "__main__":
    data = load_clean_data()
    counts = data["groups"].value_counts()
    matched = counts[counts > 1]
    print(f"Input: {data['workbook_path'].relative_to(script_directory().parent).as_posix()}")
    print(f"Rows: {len(data['target'])}")
    print(f"Original matching groups: {len(matched)}; rows in those groups: {int(matched.sum())}")
