"""CSV loading, validation and preview."""

from __future__ import annotations

import codecs
import csv
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from modules import config


class LoadError(ValueError):
    """Raised when an uploaded file cannot be loaded as a CSV dataset."""


@dataclass(frozen=True)
class LoadMetadata:
    """Facts about the uploaded file and the parsed dataset."""

    file_name: str
    size_bytes: int
    encoding: str
    delimiter: str
    rows: int
    columns: int


@dataclass(frozen=True)
class LoadResult:
    """Parsed dataset plus metadata and non-blocking warnings."""

    dataframe: pd.DataFrame
    metadata: LoadMetadata
    warnings: tuple[str, ...] = ()


def load_csv(file_bytes: bytes, file_name: str) -> LoadResult:
    """Load a CSV file from memory, validating it against the configured limits."""
    _validate_file(file_bytes, file_name)

    text, encoding = _decode(file_bytes)
    delimiter, detected = _detect_delimiter(text)
    warnings = _build_warnings(text, delimiter, encoding, detected)
    dataframe = _read_dataframe(text, delimiter)

    _validate_dataframe(dataframe)

    metadata = LoadMetadata(
        file_name=Path(file_name).name,
        size_bytes=len(file_bytes),
        encoding=encoding,
        delimiter=delimiter,
        rows=len(dataframe),
        columns=len(dataframe.columns),
    )
    return LoadResult(dataframe=dataframe, metadata=metadata, warnings=tuple(warnings))


def preview(dataframe: pd.DataFrame, rows: int = config.PREVIEW_ROWS) -> pd.DataFrame:
    """Return the first rows of the dataset without exposing the original object."""
    return dataframe.head(max(rows, 0)).copy()


def _validate_file(file_bytes: bytes, file_name: str) -> None:
    if Path(file_name).suffix.lower() != ".csv":
        raise LoadError("Only CSV files are supported in this version.")
    if not file_bytes:
        raise LoadError("The file is empty.")
    if b"\x00" in file_bytes:
        raise LoadError("The file does not look like a text CSV.")
    if len(file_bytes) > config.MAX_FILE_SIZE_BYTES:
        raise LoadError(f"The file exceeds the {config.MAX_FILE_SIZE_MB} MB limit.")


def _decode(file_bytes: bytes) -> tuple[str, str]:
    encodings = config.SUPPORTED_ENCODINGS
    if file_bytes.startswith(codecs.BOM_UTF8):
        encodings = ("utf-8-sig", *(item for item in encodings if item != "utf-8-sig"))

    for encoding in encodings:
        try:
            return file_bytes.decode(encoding), encoding
        except UnicodeDecodeError:
            continue

    raise LoadError("The file encoding is not supported. Use UTF-8 or Latin-1.")


def _detect_delimiter(text: str) -> tuple[str, bool]:
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        return config.DEFAULT_DELIMITER, False
    return dialect.delimiter, True


def _build_warnings(text: str, delimiter: str, encoding: str, detected: bool) -> list[str]:
    messages: list[str] = []
    if not detected:
        messages.append(f"Delimiter could not be detected; using '{delimiter}'.")
    if encoding == "latin-1":
        messages.append("Decoded using latin-1; accented characters may be incorrect.")

    headers = _header_names(text, delimiter)
    if len(headers) != len(set(headers)):
        messages.append("Duplicate column names were renamed with a numeric suffix.")
    if any(not header.strip() for header in headers):
        messages.append("Some columns have no header and were named 'Unnamed: N'.")

    return messages


def _header_names(text: str, delimiter: str) -> list[str]:
    lines = text.splitlines()
    if not lines:
        return []
    return next(csv.reader([lines[0]], delimiter=delimiter), [])


def _read_dataframe(text: str, delimiter: str) -> pd.DataFrame:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dataframe = pd.read_csv(
                io.StringIO(text),
                sep=delimiter,
                nrows=config.MAX_ROWS + 1,
                index_col=False,
            )
    except pd.errors.EmptyDataError as exc:
        raise LoadError("The file must contain a header and at least one data row.") from exc
    except pd.errors.ParserError as exc:
        raise LoadError(
            "The file could not be parsed as CSV. Check the delimiter and quoting."
        ) from exc

    has_shifted_fields = any(
        issubclass(item.category, pd.errors.ParserWarning)
        and "Length of header" in str(item.message)
        for item in caught
    )
    if has_shifted_fields:
        raise LoadError("The file has rows with a different number of fields than the header.")

    return dataframe


def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    if len(dataframe.columns) == 0 or len(dataframe) == 0:
        raise LoadError("The file must contain a header and at least one data row.")
    if len(dataframe) > config.MAX_ROWS:
        raise LoadError(f"The file exceeds the {config.MAX_ROWS:,} row limit.")
    if len(dataframe.columns) > config.MAX_COLUMNS:
        raise LoadError(f"The file exceeds the {config.MAX_COLUMNS} column limit.")
