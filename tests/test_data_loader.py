"""Tests for CSV loading, validation and preview."""

from pathlib import Path

import pandas as pd
import pytest

from modules import config
from modules.data_loader import LoadError, load_csv, preview

VALID_CSV = b"amount,age,category\n25.5,22,Food\n42.0,31,Transport\n"
SAMPLE_PATH = Path(__file__).parents[1] / "sample_data" / "transactions.csv"


def test_loads_valid_csv() -> None:
    result = load_csv(VALID_CSV, "transactions.csv")

    assert result.metadata.file_name == "transactions.csv"
    assert result.metadata.size_bytes == len(VALID_CSV)
    assert result.metadata.encoding == "utf-8"
    assert result.metadata.delimiter == ","
    assert result.metadata.rows == 2
    assert result.metadata.columns == 3
    assert list(result.dataframe.columns) == ["amount", "age", "category"]
    assert result.warnings == ()


def test_rejects_non_csv_extension() -> None:
    with pytest.raises(LoadError, match="Only CSV files"):
        load_csv(VALID_CSV, "transactions.txt")


def test_rejects_empty_file() -> None:
    with pytest.raises(LoadError, match="empty"):
        load_csv(b"", "transactions.csv")


def test_rejects_binary_file() -> None:
    with pytest.raises(LoadError, match="text CSV"):
        load_csv(b"amount,age\n1,2\n\x00", "transactions.csv")


def test_rejects_header_only_file() -> None:
    with pytest.raises(LoadError, match="header and at least one data row"):
        load_csv(b"amount,age\n", "transactions.csv")


def test_rejects_file_over_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MAX_FILE_SIZE_MB", 0)
    monkeypatch.setattr(config, "MAX_FILE_SIZE_BYTES", 0)

    with pytest.raises(LoadError, match="MB limit"):
        load_csv(VALID_CSV, "transactions.csv")


def test_rejects_too_many_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MAX_ROWS", 2)

    with pytest.raises(LoadError, match="row limit"):
        load_csv(b"amount\n1\n2\n3\n", "transactions.csv")


def test_rejects_too_many_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MAX_COLUMNS", 2)

    with pytest.raises(LoadError, match="column limit"):
        load_csv(b"a,b,c\n1,2,3\n", "transactions.csv")


def test_rejects_malformed_rows() -> None:
    with pytest.raises(LoadError, match="different number of fields"):
        load_csv(b"a,b\n1,2,3\n", "transactions.csv")


def test_detects_semicolon_delimiter() -> None:
    result = load_csv(b"amount;age\n25.5;22\n", "transactions.csv")

    assert result.metadata.delimiter == ";"
    assert result.metadata.rows == 1
    assert list(result.dataframe.columns) == ["amount", "age"]


def test_decodes_latin1_and_warns() -> None:
    payload = "nombre;ciudad\nJosé;Córdoba\n".encode("latin-1")

    result = load_csv(payload, "transactions.csv")

    assert result.metadata.encoding == "latin-1"
    assert result.metadata.delimiter == ";"
    assert result.dataframe.loc[0, "nombre"] == "José"
    assert any("latin-1" in warning for warning in result.warnings)


def test_strips_utf8_bom() -> None:
    payload = b"\xef\xbb\xbfamount,age\n1,2\n"

    result = load_csv(payload, "transactions.csv")

    assert result.metadata.encoding == "utf-8-sig"
    assert list(result.dataframe.columns) == ["amount", "age"]


def test_warns_on_duplicate_headers() -> None:
    result = load_csv(b"a,a,b\n1,2,3\n", "transactions.csv")

    assert list(result.dataframe.columns) == ["a", "a.1", "b"]
    assert any("Duplicate column names" in warning for warning in result.warnings)


def test_single_column_file_falls_back_to_comma() -> None:
    result = load_csv(b"name\nAna\nLuis\n", "transactions.csv")

    assert result.metadata.delimiter == ","
    assert list(result.dataframe.columns) == ["name"]
    assert any("could not be detected" in warning for warning in result.warnings)


def test_preview_returns_a_copy() -> None:
    dataframe = pd.DataFrame({"value": [1, 2, 3, 4, 5]})

    result = preview(dataframe, rows=2)

    assert len(result) == 2
    assert len(dataframe) == 5
    assert result is not dataframe


def test_preview_with_zero_rows_is_empty() -> None:
    dataframe = pd.DataFrame({"value": [1, 2, 3]})

    assert preview(dataframe, rows=0).empty


def test_loads_sample_dataset() -> None:
    result = load_csv(SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name)

    assert result.metadata.rows == 61
    assert result.metadata.columns == 4
    assert result.metadata.encoding == "utf-8"
    assert result.metadata.delimiter == ","
    assert result.warnings == ()
    assert "amount" in result.dataframe.columns
    assert pd.api.types.is_numeric_dtype(result.dataframe["amount"])
