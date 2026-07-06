"""Data loading helpers for retraining from raw files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase snake-like labels."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(" ", "_", regex=False)
    return df


def load_excel_data(path: str | Path) -> pd.DataFrame:
    """Load an Excel file and standardize column names."""
    return standardize_columns(pd.read_excel(path))


def first_existing_column(df: pd.DataFrame, candidates, required=True, df_name="dataframe"):
    """Return the first existing column from a list of candidate names."""
    normalized_candidates = []
    for column in candidates:
        normalized_candidates.append(str(column))
        normalized_candidates.append(str(column).strip().lower().replace(" ", "_"))
    for column in normalized_candidates:
        if column in df.columns:
            return column
    if required:
        raise ValueError(f"Could not find any of these columns in {df_name}: {candidates}")
    return None
