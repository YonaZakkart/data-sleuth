"""Tests for deterministic insights."""

from pathlib import Path

import pandas as pd

from modules import config
from modules.anomaly_detector import AnomalyReport, detect
from modules.data_profiler import profile
from modules.insights_generator import SEVERITY_ORDER, Insight, generate

SAMPLE_PATH = Path(__file__).parents[1] / "sample_data" / "transactions.csv"


def _generate(
    dataframe: pd.DataFrame, anomaly_report: AnomalyReport | None = None
) -> list[Insight]:
    report = profile(dataframe)
    anomaly = anomaly_report or AnomalyReport(True, None, len(dataframe), [], [], [], [])
    return generate(dataframe, report, anomaly)


def test_high_missing_values_warning() -> None:
    dataframe = pd.DataFrame({"a": [1, 2, None, None]})

    insights = _generate(dataframe)

    assert any(
        item.code == "high_missing_values" and item.severity == "warning" for item in insights
    )


def test_high_missing_values_critical() -> None:
    dataframe = pd.DataFrame({"a": [1, None, None, None, None]})

    insights = _generate(dataframe)

    assert any(
        item.code == "high_missing_values" and item.severity == "critical" for item in insights
    )


def test_duplicate_rows() -> None:
    dataframe = pd.DataFrame({"a": [1, 1], "b": ["x", "x"]})

    insights = _generate(dataframe)
    duplicate = next(item for item in insights if item.code == "duplicate_rows")

    assert duplicate.severity == "warning"
    assert "1 of 2" in duplicate.evidence


def test_constant_columns() -> None:
    dataframe = pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3]})

    insights = _generate(dataframe)

    assert any(item.code == "constant_columns" and "'a'" in item.evidence for item in insights)


def test_high_dispersion() -> None:
    dataframe = pd.DataFrame({"value": [1] * 10 + [1000]})

    insights = _generate(dataframe)

    assert any(item.code == "high_dispersion" and item.column == "value" for item in insights)


def test_extreme_values() -> None:
    dataframe = pd.DataFrame({"value": [1, 2, 3, 4, 5] * 4 + [1000]})

    insights = _generate(dataframe)

    assert any(item.code == "extreme_values" and item.column == "value" for item in insights)


def test_dominant_category() -> None:
    dataframe = pd.DataFrame({"category": ["A"] * 7 + ["B"] * 3})

    insights = _generate(dataframe)

    assert any(item.code == "dominant_category" and item.column == "category" for item in insights)


def test_anomalies_detected() -> None:
    dataframe = pd.DataFrame({"value": [1, 2, 3, 4, 5]})
    anomaly = AnomalyReport(True, None, 5, ["value"], [1, 3], [-0.2, -0.1], [])

    insights = _generate(dataframe, anomaly)

    assert any(item.code == "anomalies_detected" and "2 of 5" in item.evidence for item in insights)


def test_no_anomalies() -> None:
    dataframe = pd.DataFrame({"value": [1, 2, 3, 4, 5]})
    anomaly = AnomalyReport(True, None, 5, ["value"], [], [], [])

    insights = _generate(dataframe, anomaly)

    assert any(item.code == "no_anomalies" and item.severity == "info" for item in insights)


def test_identifiers_are_skipped_for_dispersion_and_extremes() -> None:
    dataframe = pd.DataFrame({"id": list(range(30)), "value": [1] * 29 + [1000]})

    insights = _generate(dataframe)

    assert not any(item.column == "id" for item in insights)


def test_limits_to_ten_and_sorts_by_severity() -> None:
    dataframe = pd.DataFrame(
        {f"c{index}": [1, 2, 3, 4, None, None, None, None, None, None] for index in range(12)}
    )

    insights = _generate(dataframe)

    assert len(insights) == config.MAX_INSIGHTS
    ranks = [SEVERITY_ORDER[item.severity] for item in insights]
    assert ranks == sorted(ranks)


def test_is_deterministic() -> None:
    dataframe = pd.read_csv(SAMPLE_PATH)
    report = profile(dataframe)
    anomaly = detect(dataframe)

    first = generate(dataframe, report, anomaly)
    second = generate(dataframe, report, anomaly)

    assert first == second


def test_sample_dataset_insights() -> None:
    dataframe = pd.read_csv(SAMPLE_PATH)

    insights = generate(dataframe, profile(dataframe), detect(dataframe))
    codes = {item.code for item in insights}

    assert {"duplicate_rows", "high_dispersion", "extreme_values", "anomalies_detected"} <= codes
    assert len(insights) >= 4
    assert all(item.evidence for item in insights)
    assert all(item.title and item.description for item in insights)


def test_dominant_category_requires_strict_majority() -> None:
    dataframe = pd.DataFrame({"category": ["A"] * 5 + ["B"] * 5})

    insights = _generate(dataframe)

    assert not any(item.code == "dominant_category" for item in insights)


def test_dominant_category_not_for_single_row() -> None:
    dataframe = pd.DataFrame({"category": ["A"]})

    insights = _generate(dataframe)

    assert not any(item.code == "dominant_category" for item in insights)


def test_empty_dataframe_has_no_insights() -> None:
    empty = pd.DataFrame()
    anomaly = AnomalyReport(False, "Not enough rows", 0, [], [], [], [])

    assert generate(empty, profile(empty), anomaly) == []
