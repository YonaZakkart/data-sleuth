"""End-to-end pipeline test."""

from modules.anomaly_detector import detect
from modules.data_loader import load_csv
from modules.data_profiler import profile
from modules.insights_generator import generate
from modules.visualizer import select_charts


def _csv_bytes(rows: int) -> bytes:
    lines = ["amount,age,category"]
    for index in range(rows):
        amount = 1000 if index == 7 else 10 + (index % 50)
        lines.append(f"{amount},{20 + (index % 40)},c{index % 4}")
    return ("\n".join(lines) + "\n").encode()


def test_pipeline_runs_end_to_end() -> None:
    result = load_csv(_csv_bytes(500), "generated.csv")
    report = profile(result.dataframe)
    anomaly = detect(result.dataframe)
    charts = select_charts(result.dataframe, report)
    insights = generate(result.dataframe, report, anomaly)

    assert result.metadata.rows == 500
    assert report.rows == 500
    assert anomaly.available is True
    assert anomaly.columns_used == ["amount", "age"]
    assert len([chart for chart in charts if chart.skipped_reason is None]) == 4
    assert insights
    assert all(item.evidence for item in insights)
