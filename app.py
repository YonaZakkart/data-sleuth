"""DataSleuth Streamlit entry point."""

import hashlib
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from modules import config
from modules.anomaly_detector import AnomalyReport, detect
from modules.data_loader import LoadError, LoadResult, load_csv, preview
from modules.data_profiler import ProfileReport, profile
from modules.insights_generator import Insight, generate
from modules.visualizer import build_figure, select_charts

LOGGER = logging.getLogger(__name__)

SAMPLE_PATH = Path(__file__).parent / "sample_data" / "transactions.csv"

RESULT_KEY = "load_result"
PROFILE_KEY = "profile_report"
ANOMALY_KEY = "anomaly_report"
INSIGHTS_KEY = "insights"
UPLOADER_VERSION_KEY = "uploader_version"
FINGERPRINT_KEY = "load_fingerprint"
ERROR_KEY = "load_error"

GENERIC_LOAD_ERROR = "The file could not be loaded. Please check the CSV and try again."


def main() -> None:
    st.set_page_config(page_title=config.APP_TITLE, layout="wide")
    st.title(config.APP_TITLE)
    st.caption(config.APP_TAGLINE)

    uploader_version = st.session_state.get(UPLOADER_VERSION_KEY, 0)
    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help=(
            f"Up to {config.MAX_FILE_SIZE_MB} MB, "
            f"{config.MAX_ROWS:,} rows and {config.MAX_COLUMNS} columns."
        ),
        max_upload_size=config.MAX_FILE_SIZE_MB,
        key=f"csv-upload-{uploader_version}",
    )

    if uploaded is not None:
        _load_uploaded(uploaded)
    else:
        if st.session_state.get(FINGERPRINT_KEY) is not None:
            _reset_upload_state()
        if st.button("Load sample dataset", key="load-sample"):
            _load_sample()

    error = st.session_state.get(ERROR_KEY)
    result = st.session_state.get(RESULT_KEY)

    if error:
        st.error(error)
        st.caption("Only CSV files up to 50 MB, 200,000 rows and 200 columns are supported.")
        if st.button("Clear and start over", key="clear-error"):
            _clear_dataset()
            st.rerun()
    elif result is None:
        st.info("Upload a CSV file or load the sample dataset to get started.")
        st.markdown(
            "**How it works**\n\n"
            "1. **Upload** a CSV file up to 50 MB.\n"
            "2. **Review** the profile, charts and anomalies.\n"
            "3. **Read** the insights and decide what to check next."
        )
    else:
        profile_report = st.session_state.get(PROFILE_KEY)
        if profile_report is None:
            profile_report = profile(result.dataframe)
            st.session_state[PROFILE_KEY] = profile_report

        anomaly_report = st.session_state.get(ANOMALY_KEY)
        if anomaly_report is None:
            anomaly_report = detect(result.dataframe)
            st.session_state[ANOMALY_KEY] = anomaly_report

        insights = st.session_state.get(INSIGHTS_KEY)
        if insights is None:
            insights = generate(result.dataframe, profile_report, anomaly_report)
            st.session_state[INSIGHTS_KEY] = insights

        _render_result(result, profile_report, anomaly_report, insights)

    _render_footer()


def _load_uploaded(uploaded: UploadedFile) -> None:
    content = uploaded.getvalue()
    fingerprint = (uploaded.name, len(content), hashlib.sha256(content).hexdigest())
    if st.session_state.get(FINGERPRINT_KEY) == fingerprint:
        return

    try:
        result = load_csv(content, uploaded.name)
    except LoadError as exc:
        _store_error(str(exc), fingerprint)
        return
    except Exception:
        LOGGER.exception("Unexpected error while loading %s", uploaded.name)
        _store_error(GENERIC_LOAD_ERROR, fingerprint)
        return

    st.session_state[RESULT_KEY] = result
    st.session_state[FINGERPRINT_KEY] = fingerprint
    st.session_state.pop(PROFILE_KEY, None)
    st.session_state.pop(ANOMALY_KEY, None)
    st.session_state.pop(INSIGHTS_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _load_sample() -> None:
    try:
        content = SAMPLE_PATH.read_bytes()
    except OSError:
        LOGGER.exception("Sample dataset could not be read")
        st.session_state.pop(RESULT_KEY, None)
        st.session_state[ERROR_KEY] = "The sample dataset is not available."
        return

    try:
        result = load_csv(content, SAMPLE_PATH.name)
    except LoadError as exc:
        st.session_state.pop(RESULT_KEY, None)
        st.session_state[ERROR_KEY] = str(exc)
        return

    st.session_state[RESULT_KEY] = result
    st.session_state.pop(PROFILE_KEY, None)
    st.session_state.pop(ANOMALY_KEY, None)
    st.session_state.pop(INSIGHTS_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _store_error(message: str, fingerprint: tuple[str, int, str]) -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(PROFILE_KEY, None)
    st.session_state.pop(ANOMALY_KEY, None)
    st.session_state.pop(INSIGHTS_KEY, None)
    st.session_state[ERROR_KEY] = message
    st.session_state[FINGERPRINT_KEY] = fingerprint


def _reset_upload_state() -> None:
    st.session_state.pop(FINGERPRINT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _render_result(
    result: LoadResult,
    profile_report: ProfileReport,
    anomaly_report: AnomalyReport,
    insights: list[Insight],
) -> None:
    metadata = result.metadata

    _render_summary(result, anomaly_report, insights)

    st.subheader("Dataset overview")
    st.caption(f"{metadata.file_name} | {metadata.size_bytes / 1024:.1f} KB")

    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{metadata.rows:,}")
    metrics[1].metric("Columns", metadata.columns)
    metrics[2].metric("Encoding", metadata.encoding)
    metrics[3].metric("Delimiter", _delimiter_label(metadata.delimiter))

    for warning in result.warnings:
        st.warning(warning)

    st.subheader("Preview")
    shown = min(config.PREVIEW_ROWS, metadata.rows)
    st.caption(f"Showing the first {shown:,} of {metadata.rows:,} rows.")
    st.dataframe(preview(result.dataframe), hide_index=True)

    _render_profiling(profile_report)
    _render_visualizations(result.dataframe, profile_report)
    _render_anomalies(result.dataframe, anomaly_report)
    _render_insights(insights)


def _render_summary(
    result: LoadResult,
    anomaly_report: AnomalyReport,
    insights: list[Insight],
) -> None:
    st.subheader("Report summary")

    anomaly_count = (
        f"{len(anomaly_report.anomaly_indices):,}" if anomaly_report.available else "n/a"
    )
    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{result.metadata.rows:,}")
    metrics[1].metric("Columns", result.metadata.columns)
    metrics[2].metric("Potentially unusual rows", anomaly_count)
    metrics[3].metric("Insights", len(insights))

    if insights:
        top = next(
            (item for item in insights if item.severity in ("critical", "warning")),
            insights[0],
        )
        st.caption(f"Top finding: **{top.title}** - {top.evidence}")

    if st.button("Clear dataset", key="clear-dataset"):
        _clear_dataset()
        st.rerun()


def _clear_dataset() -> None:
    st.session_state[UPLOADER_VERSION_KEY] = st.session_state.get(UPLOADER_VERSION_KEY, 0) + 1
    for key in (
        RESULT_KEY,
        PROFILE_KEY,
        ANOMALY_KEY,
        INSIGHTS_KEY,
        FINGERPRINT_KEY,
        ERROR_KEY,
    ):
        st.session_state.pop(key, None)


def _render_insights(insights: list[Insight]) -> None:
    st.subheader("Insights")

    if not insights:
        st.info("No notable findings were detected.")
        return

    st.caption("Findings are derived from the computed metrics; review them with context.")
    for insight in insights:
        message = (
            f"**{insight.title}** ({insight.severity})\n\n"
            f"{insight.description}\n\n"
            f"*{insight.evidence}*"
        )
        if insight.severity == "critical":
            st.error(message)
        elif insight.severity == "warning":
            st.warning(message)
        else:
            st.info(message)


def _render_anomalies(dataframe: pd.DataFrame, anomaly_report: AnomalyReport) -> None:
    st.subheader("Anomaly detection")

    if not anomaly_report.available:
        st.info(anomaly_report.reason or "Anomaly detection is not available.")
        for warning in anomaly_report.warnings:
            st.warning(warning)
        return

    metrics = st.columns(3)
    metrics[0].metric("Rows analyzed", f"{anomaly_report.rows_used:,}")
    metrics[1].metric("Columns used", len(anomaly_report.columns_used))
    metrics[2].metric(
        "Potentially unusual rows",
        f"{len(anomaly_report.anomaly_indices):,}",
    )
    st.caption(
        "Rows are flagged as statistically unusual, not as errors or fraud. "
        "Review them with context."
    )

    for warning in anomaly_report.warnings:
        st.warning(warning)

    if not anomaly_report.anomaly_indices:
        st.info("No potentially unusual rows were found.")
        return

    shown_indices = anomaly_report.anomaly_indices[: config.MAX_ANOMALY_ROWS_SHOWN]
    shown_scores = anomaly_report.scores[: config.MAX_ANOMALY_ROWS_SHOWN]
    table = dataframe.loc[shown_indices, anomaly_report.columns_used].copy()
    table.insert(0, "Row", [index + 1 for index in shown_indices])
    table["Score"] = [round(score, 4) for score in shown_scores]

    st.caption("Row numbers are 1-based data rows. Lower scores are more unusual.")
    st.dataframe(
        table,
        hide_index=True,
        height=_table_height(len(table)),
    )

    if len(anomaly_report.anomaly_indices) > len(shown_indices):
        st.caption(
            f"Showing the {len(shown_indices)} most unusual of "
            f"{len(anomaly_report.anomaly_indices)} flagged rows."
        )


def _render_visualizations(dataframe: pd.DataFrame, profile_report: ProfileReport) -> None:
    st.subheader("Visualizations")

    specs = select_charts(dataframe, profile_report)
    chartable = [spec for spec in specs if spec.skipped_reason is None]
    skipped = [spec for spec in specs if spec.skipped_reason is not None]

    if not chartable:
        st.info("No charts are available for this dataset.")
    else:
        groups = {
            "Distributions": [spec for spec in chartable if spec.kind == "histogram"],
            "Categories": [spec for spec in chartable if spec.kind == "bar"],
            "Relationships": [spec for spec in chartable if spec.kind == "scatter"],
        }
        labels = [label for label, items in groups.items() if items]
        tabs = st.tabs(labels)
        for tab, label in zip(tabs, labels, strict=True):
            with tab:
                for spec in groups[label]:
                    key = f"chart-{spec.kind}-{spec.x}-{spec.y or 'none'}"
                    st.plotly_chart(build_figure(dataframe, spec), key=key, alt=spec.title)

    if skipped:
        with st.expander(f"Skipped charts ({len(skipped)})"):
            rows = [
                {"Column": spec.x, "Chart": spec.kind, "Reason": spec.skipped_reason}
                for spec in skipped
            ]
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                height=_table_height(len(rows)),
            )


def _render_profiling(profile_report: ProfileReport) -> None:
    st.subheader("Data profiling")

    total_missing = sum(item.null_count for item in profile_report.column_profiles)
    metrics = st.columns(3)
    metrics[0].metric("Duplicate rows", f"{profile_report.duplicate_rows:,}")
    metrics[1].metric("Missing cells", f"{total_missing:,}")
    metrics[2].metric("Constant columns", len(profile_report.constant_columns))

    for warning in profile_report.warnings:
        st.warning(warning)

    column_rows = [
        {
            "Column": item.name,
            "Type": item.dtype,
            "Non-null": item.non_null,
            "Missing %": item.null_pct,
            "Unique": item.unique_count,
            "Constant": "Yes" if item.is_constant else "No",
        }
        for item in profile_report.column_profiles
    ]
    st.dataframe(
        pd.DataFrame(column_rows),
        hide_index=True,
        height=_table_height(len(column_rows)),
    )

    numeric_rows = [
        {
            "Column": item.name,
            "Min": _rounded(item.stats.get("min")),
            "Max": _rounded(item.stats.get("max")),
            "Mean": _rounded(item.stats.get("mean")),
            "Median": _rounded(item.stats.get("median")),
            "Std": _rounded(item.stats.get("std")),
        }
        for item in profile_report.column_profiles
        if item.stats
    ]
    if numeric_rows:
        st.markdown("**Numeric statistics**")
        st.dataframe(
            pd.DataFrame(numeric_rows),
            hide_index=True,
            height=_table_height(len(numeric_rows)),
        )


def _table_height(row_count: int) -> int:
    return min(35 * (row_count + 1), 320)


def _rounded(value: float | None) -> float | None:
    return round(value, 2) if value is not None else None


def _render_footer() -> None:
    st.divider()
    st.caption("DataSleuth processes files in memory and never stores or sends your data.")


def _delimiter_label(delimiter: str) -> str:
    return "Tab" if delimiter == "\t" else delimiter


if __name__ == "__main__":
    main()
