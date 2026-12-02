"""DataSleuth Streamlit entry point."""

import streamlit as st

from modules import config


def main() -> None:
    st.set_page_config(page_title=config.APP_TITLE, layout="wide")
    st.title(config.APP_TITLE)
    st.caption(config.APP_TAGLINE)
    st.info(
        "Upload a CSV file to get data profiling, charts, anomaly detection "
        "and plain-language insights. CSV upload arrives in the next step."
    )


if __name__ == "__main__":
    main()
