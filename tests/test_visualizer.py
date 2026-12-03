"""Tests for automatic chart selection and construction."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from modules import config
from modules.data_profiler import profile
from modules.visualizer import ChartSpec, build_figure, select_charts

SAMPLE_PATH = Path(__file__).parents[1] / "sample_data" / "transactions.csv"


def _specs(dataframe: pd.DataFrame) -> list[ChartSpec]:
    return select_charts(dataframe, profile(dataframe))


def _chartable(specs: list[ChartSpec], kind: str) -> list[ChartSpec]:
    return [spec for spec in specs if spec.kind == kind and spec.skipped_reason is None]


def _skipped(specs: list[ChartSpec]) -> list[ChartSpec]:
    return [spec for spec in specs if spec.skipped_reason is not None]


def test_selects_histogram_and_bar() -> None:
    dataframe = pd.DataFrame({"amount": [1, 1, 2], "category": ["a", "b", "a"]})

    specs = _specs(dataframe)

    assert [spec.x for spec in _chartable(specs, "histogram")] == ["amount"]
    assert [spec.x for spec in _chartable(specs, "bar")] == ["category"]
    assert _chartable(specs, "scatter") == []


def test_limits_histograms() -> None:
    dataframe = pd.DataFrame({f"n{index}": [1, 1, 2] for index in range(10)})

    specs = _specs(dataframe)

    assert len(_chartable(specs, "histogram")) == config.MAX_HISTOGRAMS
    limited = [
        spec
        for spec in specs
        if spec.kind == "histogram" and spec.skipped_reason == "Chart limit reached."
    ]
    assert len(limited) == 2


def test_skips_high_cardinality_categorical() -> None:
    dataframe = pd.DataFrame({"category": [f"c{index}" for index in range(25)], "value": [1] * 25})

    specs = _specs(dataframe)
    bars = [spec for spec in specs if spec.kind == "bar"]

    assert len(bars) == 1
    assert bars[0].skipped_reason == "More than 20 unique values."
    assert _chartable(specs, "bar") == []


def test_skips_identifier_columns() -> None:
    dataframe = pd.DataFrame({"id": [1, 2, 3], "value": [1, 1, 2]})

    specs = _specs(dataframe)
    skipped = {(spec.x, spec.skipped_reason) for spec in _skipped(specs)}

    assert ("id", "Looks like an identifier.") in skipped
    assert [spec.x for spec in _chartable(specs, "histogram")] == ["value"]


def test_skips_constant_and_empty_columns() -> None:
    dataframe = pd.DataFrame(
        {"constant": [1, 1, 1], "empty": [None, None, None], "value": [1, 1, 2]}
    )

    specs = _specs(dataframe)
    skipped = {(spec.x, spec.skipped_reason) for spec in _skipped(specs)}

    assert ("constant", "Constant column.") in skipped
    assert ("empty", "No values.") in skipped
    assert [spec.x for spec in _chartable(specs, "histogram")] == ["value"]


def test_selects_scatter_pairs() -> None:
    dataframe = pd.DataFrame({"a": [1, 2, 1, 2, 3], "b": [2, 3, 2, 3, 4], "c": [3, 4, 3, 4, 5]})

    specs = _specs(dataframe)
    scatter = _chartable(specs, "scatter")

    assert [(spec.x, spec.y) for spec in scatter] == [("a", "b"), ("a", "c"), ("b", "c")]


def test_limits_scatter_pairs() -> None:
    dataframe = pd.DataFrame({f"n{index}": [1, 1, 2] for index in range(5)})

    specs = _specs(dataframe)

    assert len(_chartable(specs, "scatter")) == config.MAX_SCATTER_PLOTS
    limited = [
        spec
        for spec in specs
        if spec.kind == "scatter" and spec.skipped_reason == "Chart limit reached."
    ]
    assert len(limited) == 7


def test_build_histogram_figure() -> None:
    dataframe = pd.DataFrame({"amount": [1.0, 2.0, 3.0]})
    spec = _chartable(_specs(dataframe), "histogram")[0]

    figure = build_figure(dataframe, spec)

    assert isinstance(figure, go.Figure)
    assert figure.data[0].type == "histogram"
    assert "Distribution of amount" in figure.layout.title.text


def test_build_bar_figure() -> None:
    dataframe = pd.DataFrame({"category": ["a", "b", "a"]})
    spec = _chartable(_specs(dataframe), "bar")[0]

    figure = build_figure(dataframe, spec)

    assert figure.data[0].type == "bar"
    assert list(figure.data[0].x) == ["a", "b"]
    assert list(figure.data[0].y) == [2, 1]


def test_build_scatter_figure() -> None:
    dataframe = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 3.0, 4.0]})
    spec = _chartable(_specs(dataframe), "scatter")[0]

    figure = build_figure(dataframe, spec)

    assert figure.data[0].type == "scatter"


def test_scatter_sampling() -> None:
    dataframe = pd.DataFrame(
        {"a": [index % 100 for index in range(6000)], "b": [index % 50 for index in range(6000)]}
    )
    spec = _chartable(_specs(dataframe), "scatter")[0]

    figure = build_figure(dataframe, spec)

    assert f"sample of {config.MAX_SCATTER_POINTS:,} rows" in figure.layout.title.text


def test_build_skipped_chart_raises() -> None:
    spec = ChartSpec("histogram", "x", None, "Distribution of x", "Constant column.")

    with pytest.raises(ValueError, match="skipped"):
        build_figure(pd.DataFrame({"x": [1]}), spec)


def test_sample_dataset_specs() -> None:
    dataframe = pd.read_csv(SAMPLE_PATH)

    specs = _specs(dataframe)

    assert len(_chartable(specs, "histogram")) == 2
    assert len(_chartable(specs, "bar")) == 1
    assert len(_chartable(specs, "scatter")) == 1
    assert [(spec.x, spec.skipped_reason) for spec in _skipped(specs)] == [
        ("transaction_id", "Looks like an identifier.")
    ]


def test_empty_dataframe_has_no_charts() -> None:
    empty = pd.DataFrame()

    assert select_charts(empty, profile(empty)) == []
