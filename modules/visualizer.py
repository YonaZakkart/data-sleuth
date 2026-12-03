"""Automatic chart selection and construction."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure

from modules import config
from modules.data_profiler import ColumnProfile, ProfileReport

ChartKind = Literal["histogram", "bar", "scatter"]


@dataclass(frozen=True)
class ChartSpec:
    """A chart to build, or a column that was intentionally skipped."""

    kind: ChartKind
    x: str
    y: str | None
    title: str
    skipped_reason: str | None = None


def select_charts(dataframe: pd.DataFrame, profile_report: ProfileReport) -> list[ChartSpec]:
    """Choose charts from the dataset profile without mutating the input."""
    specs: list[ChartSpec] = []
    numeric = [
        column
        for column in profile_report.numeric_columns
        if not _is_identifier(_column_profile(profile_report, column), profile_report.rows)
    ]
    categorical = profile_report.categorical_columns

    for index, column in enumerate(numeric):
        reason = None if index < config.MAX_HISTOGRAMS else "Chart limit reached."
        specs.append(ChartSpec("histogram", column, None, f"Distribution of {column}", reason))

    for index, column in enumerate(categorical):
        column_profile = _column_profile(profile_report, column)
        if column_profile and column_profile.unique_count > config.MAX_CATEGORICAL_UNIQUE:
            reason = f"More than {config.MAX_CATEGORICAL_UNIQUE} unique values."
        elif index >= config.MAX_BAR_CHARTS:
            reason = "Chart limit reached."
        else:
            reason = None
        specs.append(ChartSpec("bar", column, None, f"Counts by {column}", reason))

    for index, (x, y) in enumerate(combinations(numeric, 2)):
        reason = None if index < config.MAX_SCATTER_PLOTS else "Chart limit reached."
        specs.append(ChartSpec("scatter", x, y, f"{y} vs {x}", reason))

    for column_profile in profile_report.column_profiles:
        if column_profile.name in profile_report.constant_columns:
            specs.append(_skipped_spec(column_profile, "Constant column."))
        elif column_profile.non_null == 0:
            specs.append(_skipped_spec(column_profile, "No values."))
        elif _is_identifier(column_profile, profile_report.rows):
            specs.append(_skipped_spec(column_profile, "Looks like an identifier."))

    return specs


def build_figure(dataframe: pd.DataFrame, spec: ChartSpec) -> Figure:
    """Build a Plotly figure for a chartable spec."""
    if spec.skipped_reason:
        raise ValueError(f"Cannot build a skipped chart: {spec.skipped_reason}")

    if spec.kind == "histogram":
        figure = px.histogram(dataframe, x=spec.x, nbins=30, title=spec.title)
    elif spec.kind == "bar":
        counts = dataframe[spec.x].value_counts(dropna=True).reset_index()
        counts.columns = [spec.x, "count"]
        figure = px.bar(counts, x=spec.x, y="count", title=spec.title)
        figure.update_xaxes(categoryorder="total descending")
    else:
        figure = _scatter_figure(dataframe, spec)

    figure.update_layout(
        height=360,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        showlegend=False,
    )
    return figure


def _scatter_figure(dataframe: pd.DataFrame, spec: ChartSpec) -> Figure:
    data = dataframe
    title = spec.title
    if len(data) > config.MAX_SCATTER_POINTS:
        data = data.sample(
            config.MAX_SCATTER_POINTS,
            random_state=config.ANOMALY_RANDOM_STATE,
        )
        title = f"{title} (sample of {config.MAX_SCATTER_POINTS:,} rows)"
    return px.scatter(data, x=spec.x, y=spec.y, title=title)


def _column_profile(profile_report: ProfileReport, name: str) -> ColumnProfile | None:
    return next((item for item in profile_report.column_profiles if item.name == name), None)


def _skipped_spec(column_profile: ColumnProfile, reason: str) -> ChartSpec:
    kind: ChartKind = "histogram" if _is_numeric_dtype(column_profile.dtype) else "bar"
    if kind == "histogram":
        title = f"Distribution of {column_profile.name}"
    else:
        title = f"Counts by {column_profile.name}"
    return ChartSpec(kind, column_profile.name, None, title, reason)


def _is_identifier(column_profile: ColumnProfile | None, rows: int) -> bool:
    if column_profile is None or rows <= 1:
        return False
    unique_ratio = column_profile.unique_count / rows
    return unique_ratio >= config.IDENTIFIER_UNIQUE_RATIO and _is_integer_dtype(
        column_profile.dtype
    )


def _is_numeric_dtype(dtype: str) -> bool:
    return dtype.startswith(("int", "uint", "float", "Int", "UInt", "Float"))


def _is_integer_dtype(dtype: str) -> bool:
    return dtype.startswith(("int", "uint", "Int", "UInt"))
