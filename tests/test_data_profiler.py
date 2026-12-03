"""Tests for dataset profiling."""

from pathlib import Path

import pandas as pd
import pytest

from modules.data_profiler import is_identifier_column, profile

SAMPLE_PATH = Path(__file__).parents[1] / "sample_data" / "transactions.csv"


def test_profile_dimensions_and_duplicates() -> None:
    dataframe = pd.DataFrame({"a": [1, 1], "b": ["x", "x"]})

    report = profile(dataframe)

    assert report.rows == 2
    assert report.columns == 2
    assert report.duplicate_rows == 1
    assert "The dataset contains 1 duplicate row." in report.warnings


def test_profile_counts_nulls_and_percentage() -> None:
    dataframe = pd.DataFrame({"a": [1.0, None, 3.0, 4.0]})

    column = profile(dataframe).column_profiles[0]

    assert column.non_null == 3
    assert column.null_count == 1
    assert column.null_pct == 25.0


def test_profile_rounds_null_percentage_to_two_decimals() -> None:
    dataframe = pd.DataFrame({"a": [1.0, 2.0, None]})

    column = profile(dataframe).column_profiles[0]

    assert column.null_pct == 33.33


def test_profile_detects_constant_columns() -> None:
    dataframe = pd.DataFrame({"constant": [1, 1, 1], "changing": [1, 2, 3]})

    report = profile(dataframe)

    assert report.constant_columns == ["constant"]
    assert report.numeric_columns == ["changing"]
    assert any("single value" in warning for warning in report.warnings)


def test_profile_handles_all_null_column() -> None:
    dataframe = pd.DataFrame({"empty": [None, None], "value": [1, 2]})

    report = profile(dataframe)
    column = report.column_profiles[0]

    assert column.non_null == 0
    assert column.null_pct == 100.0
    assert column.is_constant is False
    assert "empty" not in report.numeric_columns
    assert any("no values" in warning for warning in report.warnings)


def test_profile_detects_mixed_types() -> None:
    dataframe = pd.DataFrame({"mixed": ["a", 1, "b"]})

    report = profile(dataframe)

    assert any("mixed value types" in warning for warning in report.warnings)


def test_profile_computes_numeric_stats() -> None:
    dataframe = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})

    stats = profile(dataframe).column_profiles[0].stats

    assert stats["min"] == 1.0
    assert stats["max"] == 4.0
    assert stats["mean"] == 2.5
    assert stats["median"] == 2.5
    assert stats["std"] == pytest.approx(1.2909944487358056)


def test_profile_omits_std_for_single_value() -> None:
    dataframe = pd.DataFrame({"a": [5.0]})

    stats = profile(dataframe).column_profiles[0].stats

    assert stats["min"] == 5.0
    assert "std" not in stats


def test_profile_does_not_flag_single_row_as_constant() -> None:
    dataframe = pd.DataFrame({"a": [1], "b": ["x"]})

    report = profile(dataframe)

    assert report.constant_columns == []


def test_profile_treats_booleans_as_categorical() -> None:
    dataframe = pd.DataFrame({"flag": [True, False, True]})

    report = profile(dataframe)

    assert report.categorical_columns == ["flag"]
    assert report.numeric_columns == []


def test_profile_does_not_mutate_input() -> None:
    dataframe = pd.DataFrame({"a": [1.0, None, 3.0], "b": ["x", "y", "z"]})
    original = dataframe.copy(deep=True)

    profile(dataframe)

    pd.testing.assert_frame_equal(dataframe, original)


def test_profile_empty_dataframe() -> None:
    report = profile(pd.DataFrame())

    assert report.rows == 0
    assert report.columns == 0
    assert "The dataset has no rows." in report.warnings
    assert "The dataset has no columns." in report.warnings


def test_profile_dataset_with_columns_but_no_rows() -> None:
    dataframe = pd.DataFrame({"a": pd.Series(dtype="float64")})

    report = profile(dataframe)

    assert report.rows == 0
    assert report.columns == 1
    assert report.column_profiles[0].null_pct == 0.0
    assert "The dataset has no rows." in report.warnings


def test_profile_sample_dataset() -> None:
    dataframe = pd.read_csv(SAMPLE_PATH)

    report = profile(dataframe)

    assert report.rows == 61
    assert report.columns == 4
    assert report.duplicate_rows == 1
    assert report.constant_columns == []
    assert report.numeric_columns == ["transaction_id", "amount", "age"]
    assert report.categorical_columns == ["category"]
    assert report.memory_bytes > 0
    assert report.warnings == ["The dataset contains 1 duplicate row."]

    amount = next(item for item in report.column_profiles if item.name == "amount")
    age = next(item for item in report.column_profiles if item.name == "age")

    assert amount.null_count == 1
    assert amount.null_pct == 1.64
    assert amount.stats["max"] == 9500.0
    assert age.null_count == 2
    assert age.null_pct == 3.28


def test_identifier_helper() -> None:
    dataframe = pd.DataFrame({"id": [1, 2, 3], "value": [1, 1, 2]})
    report = profile(dataframe)
    by_name = {item.name: item for item in report.column_profiles}

    assert is_identifier_column(by_name["id"], 3) is True
    assert is_identifier_column(by_name["value"], 3) is False
