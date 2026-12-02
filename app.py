"""DataSleuth Streamlit entry point."""

import hashlib
import logging
from pathlib import Path

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from modules import config
from modules.data_loader import LoadError, LoadResult, load_csv, preview

LOGGER = logging.getLogger(__name__)

SAMPLE_PATH = Path(__file__).parent / "sample_data" / "transactions.csv"

RESULT_KEY = "load_result"
FINGERPRINT_KEY = "load_fingerprint"
ERROR_KEY = "load_error"

GENERIC_LOAD_ERROR = "The file could not be loaded. Please check the CSV and try again."


def main() -> None:
    st.set_page_config(page_title=config.APP_TITLE, layout="wide")
    st.title(config.APP_TITLE)
    st.caption(config.APP_TAGLINE)

    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help=(
            f"Up to {config.MAX_FILE_SIZE_MB} MB, "
            f"{config.MAX_ROWS:,} rows and {config.MAX_COLUMNS} columns."
        ),
        max_upload_size=config.MAX_FILE_SIZE_BYTES,
        key="csv-upload",
    )

    if uploaded is not None:
        _load_uploaded(uploaded)
    else:
        if st.session_state.get(FINGERPRINT_KEY) is not None:
            _reset_upload_state()
        if st.button("Load sample dataset", key="load-sample"):
            _load_sample()

    error = st.session_state.get(ERROR_KEY)
    if error:
        st.error(error)
        return

    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.info("Upload a CSV file or load the sample dataset to get started.")
        return

    _render_result(result)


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
    st.session_state.pop(ERROR_KEY, None)


def _store_error(message: str, fingerprint: tuple[str, int, str]) -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state[ERROR_KEY] = message
    st.session_state[FINGERPRINT_KEY] = fingerprint


def _reset_upload_state() -> None:
    st.session_state.pop(FINGERPRINT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _render_result(result: LoadResult) -> None:
    metadata = result.metadata

    st.subheader("Dataset overview")
    st.caption(f"{metadata.file_name} | {metadata.size_bytes / 1024:.1f} KB")

    top = st.columns(2)
    top[0].metric("Rows", f"{metadata.rows:,}")
    top[1].metric("Columns", metadata.columns)

    bottom = st.columns(2)
    bottom[0].metric("Encoding", metadata.encoding)
    bottom[1].metric("Delimiter", _delimiter_label(metadata.delimiter))

    for warning in result.warnings:
        st.warning(warning)

    st.subheader("Preview")
    shown = min(config.PREVIEW_ROWS, metadata.rows)
    st.caption(f"Showing the first {shown:,} of {metadata.rows:,} rows.")
    st.dataframe(preview(result.dataframe), hide_index=True)


def _delimiter_label(delimiter: str) -> str:
    return "Tab" if delimiter == "\t" else delimiter


if __name__ == "__main__":
    main()
