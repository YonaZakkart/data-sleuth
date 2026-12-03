"""Deterministic, evidence-based insights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from modules import config
from modules.anomaly_detector import AnomalyReport
from modules.data_profiler import ProfileReport, is_identifier_column

Severity = Literal["info", "warning", "critical"]

SEVERITY_ORDER: dict[Severity, int] = {"critical": 0, "warning": 1, "info": 2}


@dataclass(frozen=True)
class Insight:
    """A finding with the evidence that supports it."""

    code: str
    severity: Severity
    title: str
    description: str
    evidence: str
    column: str | None = None


def generate(
    dataframe: pd.DataFrame,
    profile_report: ProfileReport,
    anomaly_report: AnomalyReport,
) -> list[Insight]:
    """Build up to ten insights, ordered by severity."""
    insights: list[Insight] = []
    insights.extend(_missing_values(profile_report))
    insights.extend(_duplicate_rows(profile_report))
    insights.extend(_constant_columns(profile_report))
    insights.extend(_high_dispersion(profile_report))
    insights.extend(_extreme_values(dataframe, profile_report))
    insights.extend(_dominant_categories(dataframe, profile_report))
    insights.extend(_anomalies(anomaly_report))

    insights.sort(key=lambda item: SEVERITY_ORDER[item.severity])
    return insights[: config.MAX_INSIGHTS]


def _missing_values(profile_report: ProfileReport) -> list[Insight]:
    insights: list[Insight] = []
    for column in profile_report.column_profiles:
        if column.null_pct < config.HIGH_MISSING_PCT:
            continue
        severity: Severity = "critical" if column.null_pct >= 80 else "warning"
        label = "value" if column.null_count == 1 else "values"
        insights.append(
            Insight(
                code="high_missing_values",
                severity=severity,
                title=f"High missing values in {column.name}",
                description=(
                    f"Column '{column.name}' is missing {column.null_pct}% of its values, "
                    "which may limit the analysis."
                ),
                evidence=(
                    f"{column.null_count} of {profile_report.rows} {label} are missing "
                    f"({column.null_pct}%)."
                ),
                column=column.name,
            )
        )
    return insights


def _duplicate_rows(profile_report: ProfileReport) -> list[Insight]:
    count = profile_report.duplicate_rows
    if count == 0:
        return []
    label = "row" if count == 1 else "rows"
    if count == 1:
        evidence = f"1 of {profile_report.rows} rows is an exact duplicate."
    else:
        evidence = f"{count} of {profile_report.rows} rows are exact duplicates."
    return [
        Insight(
            code="duplicate_rows",
            severity="warning",
            title="Duplicate rows detected",
            description=(
                f"The dataset contains {count} duplicate {label}. "
                "Review them before drawing conclusions."
            ),
            evidence=evidence,
        )
    ]


def _constant_columns(profile_report: ProfileReport) -> list[Insight]:
    if not profile_report.constant_columns:
        return []
    names = ", ".join(f"'{name}'" for name in profile_report.constant_columns)
    return [
        Insight(
            code="constant_columns",
            severity="info",
            title="Constant columns detected",
            description=("Columns with a single value do not add information to the analysis."),
            evidence=f"Constant columns: {names}.",
        )
    ]


def _high_dispersion(profile_report: ProfileReport) -> list[Insight]:
    insights: list[Insight] = []
    for column in profile_report.column_profiles:
        if column.name not in profile_report.numeric_columns:
            continue
        if is_identifier_column(column, profile_report.rows):
            continue
        mean = column.stats.get("mean")
        std = column.stats.get("std")
        if mean is None or std is None or abs(mean) == 0:
            continue
        coefficient = std / abs(mean)
        if coefficient < 1:
            continue
        insights.append(
            Insight(
                code="high_dispersion",
                severity="info",
                title=f"{column.name} varies widely",
                description=(
                    f"The values of '{column.name}' are spread far from the average, "
                    "so the average alone may be misleading."
                ),
                evidence=(
                    f"Mean {mean:.2f}, standard deviation {std:.2f} "
                    f"(variation coefficient {coefficient:.2f})."
                ),
                column=column.name,
            )
        )
    return insights


def _extreme_values(dataframe: pd.DataFrame, profile_report: ProfileReport) -> list[Insight]:
    insights: list[Insight] = []
    for column in profile_report.column_profiles:
        if column.name not in profile_report.numeric_columns:
            continue
        if is_identifier_column(column, profile_report.rows):
            continue
        values = pd.to_numeric(dataframe[column.name], errors="coerce").dropna()
        if len(values) < 10:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        if count == 0:
            continue
        insights.append(
            Insight(
                code="extreme_values",
                severity="warning",
                title=f"Extreme values in {column.name}",
                description=(
                    f"'{column.name}' has {count} values outside the expected range. "
                    "Check whether they are valid."
                ),
                evidence=(
                    f"{count} of {len(values)} values fall outside [{lower:.2f}, {upper:.2f}]."
                ),
                column=column.name,
            )
        )
    return insights


def _dominant_categories(dataframe: pd.DataFrame, profile_report: ProfileReport) -> list[Insight]:
    if profile_report.rows < 2:
        return []
    insights: list[Insight] = []
    for column in profile_report.column_profiles:
        if column.name not in profile_report.categorical_columns:
            continue
        if column.unique_count > config.MAX_CATEGORICAL_UNIQUE or column.non_null == 0:
            continue
        counts = dataframe[column.name].value_counts(dropna=True)
        if counts.empty:
            continue
        top_value = counts.index[0]
        top_count = int(counts.iloc[0])
        share = top_count / column.non_null
        if share <= 0.5:
            continue
        insights.append(
            Insight(
                code="dominant_category",
                severity="info",
                title=f"{top_value} dominates {column.name}",
                description=(
                    f"Most rows in '{column.name}' share the same value, "
                    "which may hide differences between groups."
                ),
                evidence=(
                    f"'{top_value}' represents {top_count} of {column.non_null} rows ({share:.2%})."
                ),
                column=column.name,
            )
        )
    return insights


def _anomalies(anomaly_report: AnomalyReport) -> list[Insight]:
    if not anomaly_report.available:
        return []
    count = len(anomaly_report.anomaly_indices)
    if count:
        return [
            Insight(
                code="anomalies_detected",
                severity="warning",
                title="Potentially unusual rows detected",
                description=(
                    f"Isolation Forest flagged {count} rows as statistically unusual. "
                    "Review them with context; they are not necessarily errors."
                ),
                evidence=(f"{count} of {anomaly_report.rows_used} analyzed rows were flagged."),
            )
        ]
    return [
        Insight(
            code="no_anomalies",
            severity="info",
            title="No unusual rows detected",
            description="The anomaly model did not flag any rows as unusual.",
            evidence=(
                f"{anomaly_report.rows_used} rows analyzed with "
                f"{len(anomaly_report.columns_used)} numeric columns."
            ),
        )
    ]
