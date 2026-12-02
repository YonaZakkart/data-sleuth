"""Smoke test for the Streamlit entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).parents[1] / "app.py"


def test_app_renders_header() -> None:
    app = AppTest.from_file(str(APP_PATH)).run()

    assert len(app.exception) == 0
    assert app.title[0].value == "DataSleuth"
    assert "meaningful insights" in app.caption[0].value
