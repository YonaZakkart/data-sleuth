"""Tests for anomaly detection."""

from pathlib import Path

import pandas as pd

from modules import config
from modules.anomaly_detector import detect

SAMPLE_PATH = Path(__file__).parents[1] / "sample_data" / "transactions.csv"


def test_detects_outliers_in_sample_dataset() -> None:
    dataframe = pd.read_csv(SAMPLE_PATH)

    report = detect(dataframe)

    assert report.available is True
    assert report.rows_used == 61
    assert report.columns_used == ["amount", "age"]
    assert 3 in report.anomaly_indices
    assert 29 in report.anomaly_indices
    assert report.scores == sorted(report.scores)
    assert any("identifier" in warning for warning in report.warnings)


def test_returns_unavailable_without_numeric_columns() -> None:
    dataframe = pd.DataFrame({"a": ["x"] * 30, "b": ["y"] * 30})

    report = detect(dataframe)

    assert report.available is False
    assert report.reason == "No numeric columns available."


def test_returns_unavailable_with_too_few_rows() -> None:
    dataframe = pd.DataFrame({"value": [index % 5 for index in range(10)]})

    report = detect(dataframe)

    assert report.available is False
    assert report.reason == "Not enough rows to detect anomalies."


def test_excludes_constant_columns() -> None:
    dataframe = pd.DataFrame(
        {
            "constant": [1] * 30,
            "variable": [index % 5 for index in range(30)],
        }
    )

    report = detect(dataframe)

    assert report.columns_used == ["variable"]


def test_excludes_columns_with_too_many_missing_values() -> None:
    dataframe = pd.DataFrame(
        {
            "sparse": [None if index % 3 == 0 else index for index in range(30)],
            "dense": [None if index == 0 else index % 5 for index in range(30)],
        }
    )

    report = detect(dataframe)

    assert report.columns_used == ["dense"]
    assert any("too many missing" in warning for warning in report.warnings)


def test_excludes_identifier_columns() -> None:
    dataframe = pd.DataFrame(
        {
            "id": list(range(30)),
            "value": [index % 5 for index in range(30)],
        }
    )

    report = detect(dataframe)

    assert report.columns_used == ["value"]
    assert any("identifier" in warning for warning in report.warnings)


def test_limits_the_number_of_columns() -> None:
    dataframe = pd.DataFrame({f"n{index}": [row % 5 for row in range(30)] for index in range(12)})

    report = detect(dataframe)

    assert len(report.columns_used) == config.MAX_ANOMALY_COLUMNS
    assert any("first 10" in warning for warning in report.warnings)


def test_is_reproducible() -> None:
    dataframe = pd.DataFrame(
        {
            "a": [index % 5 for index in range(30)],
            "b": [index % 7 for index in range(30)],
        }
    )

    first = detect(dataframe)
    second = detect(dataframe)

    assert first.anomaly_indices == second.anomaly_indices
    assert first.scores == second.scores


def test_imputes_missing_values() -> None:
    dataframe = pd.DataFrame(
        {"value": [None if index % 10 == 0 else index % 7 for index in range(30)]}
    )

    report = detect(dataframe)

    assert report.available is True
    assert report.rows_used == 30


def test_scores_match_indices() -> None:
    dataframe = pd.read_csv(SAMPLE_PATH)

    report = detect(dataframe)

    assert len(report.scores) == len(report.anomaly_indices)


def test_empty_dataframe_is_unavailable() -> None:
    report = detect(pd.DataFrame())

    assert report.available is False
    assert report.reason == "Not enough rows to detect anomalies."


def test_ignores_all_null_numeric_column() -> None:
    dataframe = pd.DataFrame({"empty": [None] * 30, "value": [index % 5 for index in range(30)]})

    report = detect(dataframe)

    assert report.available is True
    assert report.columns_used == ["value"]
