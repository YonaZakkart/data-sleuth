# DataSleuth

> Turn raw data into meaningful insights.

DataSleuth is a web application for exploratory data analysis. Upload a CSV file and get a structured report: data profiling, automatic charts, anomaly detection and plain-language insights, without writing code.

## Status

`v1.0.0` — MVP complete. DataSleuth covers CSV upload, validation, preview, data profiling, automatic charts, anomaly detection, evidence-based insights and a report summary. It is hardened with edge-case tests, handles 100,000-row files in about 1.5 seconds locally, includes a privacy note, runs CI and has pinned dependencies. The public demo will be available once the repository is made public and connected to Streamlit Community Cloud.

## Current features

- CSV upload with size, row and column limits.
- Encoding and delimiter detection, including BOM and Latin-1.
- Dataset metadata and a 10-row preview.
- Data profiling: dimensions, types, missing values, duplicates, constant columns and numeric statistics.
- Automatic visualization: histograms, bar charts and scatter plots selected from the data types.
- Anomaly detection: Isolation Forest over suitable numeric columns, with contextual row review.
- Intelligent insights: deterministic findings with severity and evidence.
- Report summary: key metrics, top finding and a reset action.
- Robustness: validated with 101 tests and a 100,000-row pipeline under 2 seconds locally.
- Privacy: files are processed in memory and never stored or sent externally.
- Deployment-ready: GitHub Actions, pinned dependencies and Streamlit Community Cloud instructions.
- Non-blocking quality warnings.
- A bundled sample dataset.

## MVP features

- **CSV upload**: validation, size limits and preview.
- **Data profiling**: rows, columns, data types, descriptive statistics, missing values, duplicates and constant columns.
- **Automatic visualization**: histograms, bar charts and scatter plots chosen from the data types.
- **Anomaly detection**: Isolation Forest over suitable numeric columns.
- **Intelligent insights**: deterministic, evidence-based findings in plain English.
- **Dashboard**: an integrated, readable report.

## Stack

| Layer | Technology |
|-------|------------|
| Interface | Streamlit |
| Processing | pandas + NumPy |
| Machine learning | scikit-learn |
| Visualization | Plotly |
| Testing | pytest |
| Tooling | Ruff, pip and `requirements.txt` |
| Deployment | Streamlit Community Cloud |

## Privacy

Uploaded files are processed in memory for the duration of the session. DataSleuth does not persist files, does not send data to external services and does not require an account in `v1.0.0`.

## Local development

Requires Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py
```

Quality checks:

```bash
ruff check .
ruff format --check .
pytest
```

## Deployment

DataSleuth is prepared for Streamlit Community Cloud:

1. Push the repository to GitHub.
2. Create a new app pointing to `app.py`.
3. Keep `requirements.txt` at the repository root.
4. Make the repository public before deploying (required for Streamlit Community Cloud).

The app needs no secrets or environment variables. Files are processed in memory and never stored.

## Continuous integration

GitHub Actions runs Ruff and the test suite on every pull request and on pushes to `main` and `dev`.

## Project structure

```text
data-sleuth/
├── app.py
├── modules/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_profiler.py
│   ├── visualizer.py
│   ├── anomaly_detector.py
│   └── insights_generator.py
├── assets/
├── sample_data/
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

## Roadmap

| Version | Focus |
|---------|-------|
| `0.1.0` | CSV upload and preview |
| `0.2.0` | Data profiling |
| `0.3.0` | Automatic visualization |
| `0.4.0` | Anomaly detection |
| `0.5.0` | Intelligent insights |
| `0.6.0` | Integrated dashboard |
| `0.7.0` | Robustness and tests |
| `0.8.0` | Product polish |
| `0.9.0` | Deployment preparation |
| `1.0.0` | MVP release |

## License

TBD.
