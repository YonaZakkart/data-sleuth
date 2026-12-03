"""Tests for the Streamlit entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from modules import config

APP_PATH = Path(__file__).parents[1] / "app.py"
UPLOADER_KEY = "csv-upload-0"


def _run_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH)).run()


def test_app_renders_header() -> None:
    app = _run_app()

    assert len(app.exception) == 0
    assert app.title[0].value == "DataSleuth"
    assert "meaningful insights" in app.caption[0].value


def test_app_prompts_for_file() -> None:
    app = _run_app()

    assert len(app.file_uploader) == 1
    assert any("get started" in item.value for item in app.info)


def test_uploader_enforces_size_limit() -> None:
    app = _run_app()

    assert app.file_uploader[0].proto.max_upload_size_mb == config.MAX_FILE_SIZE_MB


def test_app_loads_sample_dataset() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()

    assert len(app.exception) == 0
    assert len(app.error) == 0
    assert len(app.dataframe) == 5
    assert app.metric[0].value == "61"
    assert app.metric[1].value == "4"
    assert app.metric[2].value == "21"
    assert app.metric[3].value == "4"
    assert app.metric[6].value == "utf-8"
    assert app.metric[7].value == ","


def test_app_loads_uploaded_csv() -> None:
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("data.csv", b"a,b\n1,2\n").run()

    assert len(app.exception) == 0
    assert len(app.error) == 0
    assert len(app.dataframe) == 3
    assert app.metric[0].value == "1"
    assert app.metric[1].value == "2"
    assert app.metric[2].value == "n/a"
    assert app.metric[3].value == "0"


def test_app_reports_load_error() -> None:
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("empty.csv", b"").run()

    assert len(app.exception) == 0
    assert len(app.error) == 1
    assert "empty" in app.error[0].value
    assert any("Only CSV files" in item.value for item in app.caption)
    assert len(app.dataframe) == 0


def test_app_shows_encoding_warning() -> None:
    app = _run_app()
    payload = "nombre;ciudad\nJosé;Córdoba\n".encode("latin-1")
    app.get_by_key(UPLOADER_KEY).upload("latin1.csv", payload).run()

    assert len(app.warning) == 1
    assert "latin-1" in app.warning[0].value


def test_app_shows_profiling_panel() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()

    assert any(item.value == "Data profiling" for item in app.subheader)
    assert app.metric[8].value == "1"
    assert app.metric[9].value == "3"
    assert app.metric[10].value == "0"
    assert any("Numeric statistics" in item.value for item in app.markdown)


def test_app_profiles_constant_column() -> None:
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("constant.csv", b"a,b\n1,x\n1,y\n").run()

    assert app.metric[10].value == "1"
    assert any("single value" in item.value for item in app.warning)


def test_app_shows_visualizations() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()

    assert any(item.value == "Visualizations" for item in app.subheader)
    assert [tab.label for tab in app.tabs] == [
        "Distributions",
        "Categories",
        "Relationships",
    ]


def test_app_shows_skipped_charts() -> None:
    rows = ["category,value"] + [f"c{index},{index % 5}" for index in range(25)]
    payload = ("\n".join(rows) + "\n").encode()
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("many.csv", payload).run()

    assert [tab.label for tab in app.tabs] == ["Distributions"]
    assert any("Skipped charts" in item.label for item in app.expander)


def test_app_shows_anomaly_section() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()

    assert any(item.value == "Anomaly detection" for item in app.subheader)
    assert app.metric[11].value == "61"
    assert app.metric[12].value == "2"
    assert int(app.metric[13].value) > 0

    table = app.dataframe[4].value
    assert 9500.0 in table["amount"].tolist()


def test_app_anomaly_unavailable_without_numeric_columns() -> None:
    rows = ["category,label"] + [f"c{index % 3},l{index % 2}" for index in range(30)]
    payload = ("\n".join(rows) + "\n").encode()
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("categorical.csv", payload).run()

    assert any("No numeric columns available" in item.value for item in app.info)
    assert len(app.dataframe) == 2


def test_app_shows_insights() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()

    assert any(item.value == "Insights" for item in app.subheader)
    assert any("Duplicate rows detected" in item.value for item in app.warning)
    assert any("Extreme values in amount" in item.value for item in app.warning)
    assert any("Potentially unusual rows detected" in item.value for item in app.warning)
    assert any("amount varies widely" in item.value for item in app.info)


def test_app_shows_summary() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()

    assert any(item.value == "Report summary" for item in app.subheader)
    assert app.metric[0].value == "61"
    assert app.metric[1].value == "4"
    assert app.metric[2].value == "21"
    assert app.metric[3].value == "4"
    assert any("Top finding" in item.value for item in app.caption)


def test_app_clear_dataset() -> None:
    app = _run_app()
    app.get_by_key("load-sample").click().run()
    app.get_by_key("clear-dataset").click().run()

    assert any("get started" in item.value for item in app.info)
    assert not any(item.value == "Report summary" for item in app.subheader)


def test_app_shows_getting_started() -> None:
    app = _run_app()

    assert any("How it works" in item.value for item in app.markdown)
    assert any("Upload" in item.value for item in app.markdown)


def test_app_clear_error() -> None:
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("empty.csv", b"").run()
    app.get_by_key("clear-error").click().run()

    assert len(app.error) == 0
    assert any("get started" in item.value for item in app.info)


def test_app_handles_all_null_column() -> None:
    rows = ["value,empty"] + [f"{index}," for index in range(30)]
    payload = ("\n".join(rows) + "\n").encode()
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("nulls.csv", payload).run()

    assert any("no values" in item.value for item in app.warning)
    assert any("High missing values in empty" in item.value for item in app.error)
    assert any("Skipped charts" in item.label for item in app.expander)


def test_app_warns_on_duplicate_headers() -> None:
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("dupes.csv", b"a,a,b\n1,2,3\n").run()

    assert any("Duplicate column names" in item.value for item in app.warning)


def test_app_handles_single_column() -> None:
    app = _run_app()
    app.get_by_key(UPLOADER_KEY).upload("single.csv", b"name\nAna\nLuis\n").run()

    assert len(app.exception) == 0
    assert any(item.value == "Visualizations" for item in app.subheader)


def test_app_shows_privacy_note() -> None:
    app = _run_app()

    assert any("never stores" in item.value for item in app.caption)
