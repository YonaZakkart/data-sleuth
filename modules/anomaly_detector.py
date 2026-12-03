"""Anomaly detection with Isolation Forest."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from modules import config
from modules.data_profiler import ProfileReport, is_identifier_column, profile


@dataclass(frozen=True)
class AnomalyReport:
    """Potentially unusual rows and the context needed to explain them."""

    available: bool
    reason: str | None
    rows_used: int
    columns_used: list[str]
    anomaly_indices: list[int]
    scores: list[float]
    warnings: list[str]


def detect(dataframe: pd.DataFrame) -> AnomalyReport:
    """Detect potentially unusual rows without claiming causes."""
    if len(dataframe) < config.MIN_ANOMALY_ROWS:
        return _unavailable("Not enough rows to detect anomalies.", [])

    profile_report = profile(dataframe)
    warnings: list[str] = []
    candidates = _select_columns(profile_report, warnings)
    if not candidates:
        return _unavailable("No numeric columns available.", warnings)

    usable = dataframe[candidates].apply(pd.to_numeric, errors="coerce")
    usable = usable.dropna(axis=1, how="all")
    if usable.empty or usable.shape[1] == 0:
        return _unavailable("No numeric columns available.", warnings)

    usable = usable.fillna(usable.median(numeric_only=True))
    usable = usable.dropna(axis=0, how="any")
    if len(usable) < config.MIN_ANOMALY_ROWS:
        return _unavailable("Not enough rows to detect anomalies.", warnings)

    scaled = StandardScaler().fit_transform(usable)
    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=config.ANOMALY_RANDOM_STATE,
        n_jobs=-1,
    )
    labels = model.fit_predict(scaled)
    scores = model.decision_function(scaled)

    positions = [position for position, label in enumerate(labels) if label == -1]
    anomaly_indices = [int(usable.index[position]) for position in positions]
    anomaly_scores = [float(scores[position]) for position in positions]

    order = sorted(range(len(anomaly_indices)), key=lambda index: anomaly_scores[index])
    anomaly_indices = [anomaly_indices[index] for index in order]
    anomaly_scores = [anomaly_scores[index] for index in order]

    if len(anomaly_indices) == 0:
        warnings.append("No rows were flagged as unusual.")
    elif len(anomaly_indices) > len(dataframe) // 2:
        warnings.append("More than half of the rows were flagged; review the threshold.")

    return AnomalyReport(
        available=True,
        reason=None,
        rows_used=len(usable),
        columns_used=list(usable.columns),
        anomaly_indices=anomaly_indices,
        scores=anomaly_scores,
        warnings=warnings,
    )


def _select_columns(profile_report: ProfileReport, warnings: list[str]) -> list[str]:
    eligible: list[str] = []
    for column_profile in profile_report.column_profiles:
        if column_profile.name not in profile_report.numeric_columns:
            continue
        if column_profile.non_null / profile_report.rows < config.MIN_NON_NULL_RATIO:
            warnings.append(
                f"Column '{column_profile.name}' was excluded for too many missing values."
            )
            continue
        if is_identifier_column(column_profile, profile_report.rows):
            warnings.append(
                f"Column '{column_profile.name}' was excluded because it looks like an identifier."
            )
            continue
        eligible.append(column_profile.name)

    if len(eligible) > config.MAX_ANOMALY_COLUMNS:
        warnings.append(f"Only the first {config.MAX_ANOMALY_COLUMNS} numeric columns were used.")
    return eligible[: config.MAX_ANOMALY_COLUMNS]


def _unavailable(reason: str, warnings: list[str]) -> AnomalyReport:
    return AnomalyReport(
        available=False,
        reason=reason,
        rows_used=0,
        columns_used=[],
        anomaly_indices=[],
        scores=[],
        warnings=warnings,
    )
