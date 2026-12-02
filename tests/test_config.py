"""Tests for shared configuration values."""

from modules import config


def test_limits_are_positive() -> None:
    assert config.MAX_FILE_SIZE_MB > 0
    assert config.MAX_ROWS > 0
    assert config.MAX_COLUMNS > 0


def test_preview_fits_within_limits() -> None:
    assert 0 < config.PREVIEW_ROWS <= config.MAX_ROWS


def test_supported_encodings_include_utf8() -> None:
    assert "utf-8" in config.SUPPORTED_ENCODINGS


def test_chart_limits_are_positive() -> None:
    assert config.MAX_HISTOGRAMS > 0
    assert config.MAX_BAR_CHARTS > 0
    assert config.MAX_SCATTER_PLOTS > 0
