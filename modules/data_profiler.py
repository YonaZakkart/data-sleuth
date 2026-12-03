"""Dataset profiling and quality metrics."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from modules import config


@dataclass(frozen=True)
class ColumnProfile:
    """Structural and quality facts for a single column."""

    name: str
    dtype: str
    non_null: int
    null_count: int
    null_pct: float
    unique_count: int
    is_constant: bool
    stats: dict[str, float]


@dataclass(frozen=True)
class ProfileReport:
    """Dataset-level profile and per-column facts."""

    rows: int
    columns: int
    memory_bytes: int
    duplicate_rows: int
    column_profiles: list[ColumnProfile]
    numeric_columns: list[str]
    categorical_columns: list[str]
    constant_columns: list[str]
    warnings: list[str]


def profile(dataframe: pd.DataFrame) -> ProfileReport:
    """Build a profile without mutating the input dataset."""
    rows, columns = dataframe.shape
    memory_bytes = int(dataframe.memory_usage(deep=True).sum())
    duplicate_rows = int(dataframe.duplicated().sum())

    column_profiles: list[ColumnProfile] = []
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    constant_columns: list[str] = []
    warnings: list[str] = []

    for name in dataframe.columns:
        series = dataframe[name]
        column = _profile_column(str(name), series, rows)
        column_profiles.append(column)

        if column.is_constant:
            constant_columns.append(column.name)
            warnings.append(f"Column '{column.name}' has a single value.")
        elif column.non_null == 0:
            warnings.append(f"Column '{column.name}' has no values.")
        elif _is_numeric(series):
            numeric_columns.append(column.name)
        elif _is_categorical(series):
            categorical_columns.append(column.name)

        if column.non_null > 0 and column.null_pct >= config.HIGH_MISSING_PCT:
            warnings.append(f"Column '{column.name}' has {column.null_pct}% missing values.")
        if _has_mixed_types(series):
            warnings.append(f"Column '{column.name}' contains mixed value types.")

    if duplicate_rows == 1:
        warnings.append("The dataset contains 1 duplicate row.")
    elif duplicate_rows > 1:
        warnings.append(f"The dataset contains {duplicate_rows} duplicate rows.")

    if rows == 0:
        warnings.append("The dataset has no rows.")
    if columns == 0:
        warnings.append("The dataset has no columns.")

    return ProfileReport(
        rows=rows,
        columns=columns,
        memory_bytes=memory_bytes,
        duplicate_rows=duplicate_rows,
        column_profiles=column_profiles,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        constant_columns=constant_columns,
        warnings=warnings,
    )


def is_identifier_column(column_profile: ColumnProfile | None, rows: int) -> bool:
    """Return True when an integer column looks like an identifier."""
    if column_profile is None or rows <= 1:
        return False
    if not column_profile.dtype.startswith(("int", "uint", "Int", "UInt")):
        return False
    return column_profile.unique_count / rows >= config.IDENTIFIER_UNIQUE_RATIO


def _profile_column(name: str, series: pd.Series, rows: int) -> ColumnProfile:
    non_null = int(series.notna().sum())
    null_count = int(series.isna().sum())
    null_pct = round(null_count / rows * 100, 2) if rows else 0.0
    unique_count = int(series.nunique(dropna=True))

    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        non_null=non_null,
        null_count=null_count,
        null_pct=null_pct,
        unique_count=unique_count,
        is_constant=rows > 1 and non_null > 0 and unique_count == 1,
        stats=_numeric_stats(series) if _is_numeric(series) else {},
    )


def _is_numeric(series: pd.Series) -> bool:
    return not pd.api.types.is_bool_dtype(series) and pd.api.types.is_numeric_dtype(series)


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _has_mixed_types(series: pd.Series) -> bool:
    if not pd.api.types.is_object_dtype(series):
        return False
    values = series.dropna()
    return not values.empty and values.map(type).nunique() > 1


def _numeric_stats(series: pd.Series) -> dict[str, float]:
    values = series.dropna()
    if values.empty:
        return {}

    stats = {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(values.median()),
    }
    if len(values) > 1:
        stats["std"] = float(values.std())
    return stats
