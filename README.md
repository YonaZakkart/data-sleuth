![DataSleuth dashboard](assets/dashboard-banner.png)

# DataSleuth

**Turn raw data into meaningful insights.**

A hackathon project built in December 2026.

DataSleuth is a web app for exploratory data analysis. Upload a CSV file and get a structured report with data profiling, automatic charts, anomaly detection and plain-language insights — without writing code.

[![CI](https://github.com/YonaZakkart/data-sleuth/actions/workflows/ci.yml/badge.svg)](https://github.com/YonaZakkart/data-sleuth/actions/workflows/ci.yml)

## Why DataSleuth

Most people have data but not the time or statistical background to inspect every column. DataSleuth automates the first pass: it shows what the dataset contains, what looks unusual and what deserves a closer look.

## What it does

1. **Upload** a CSV file (up to 50 MB, 200,000 rows and 200 columns).
2. **Review** the profile: types, missing values, duplicates, constant columns and numeric statistics.
3. **Explore** automatic charts: distributions, category counts and relationships.
4. **Check** potentially unusual rows found with Isolation Forest.
5. **Read** evidence-based insights and a report summary.

## Features

- **CSV upload**: validation, encoding and delimiter detection, metadata and preview.
- **Data profiling**: row and column counts, types, missing values, duplicates, constant columns and numeric statistics.
- **Automatic visualization**: histograms, bar charts and scatter plots selected from the data types.
- **Anomaly detection**: Isolation Forest over suitable numeric columns, with a contextual review table.
- **Intelligent insights**: deterministic findings with severity and evidence.
- **Report summary**: key metrics, top finding and a reset action.
- **Privacy**: files are processed in memory and never stored or sent to external services.

## Stack

| Layer | Technology |
|-------|------------|
| Interface | Streamlit |
| Processing | pandas + NumPy |
| Machine learning | scikit-learn |
| Visualization | Plotly |
| Testing | pytest |
| Tooling | Ruff, pip and `requirements.txt` |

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

## How it works

```mermaid
flowchart LR
    A[CSV upload] --> B[data_loader]
    B --> C[data_profiler]
    C --> D[visualizer]
    C --> E[anomaly_detector]
    C --> F[insights_generator]
    E --> F
    D --> G[Dashboard]
    F --> G
```

## Notes

DataSleuth is a hackathon MVP. It does not persist uploaded files, does not require an account and does not send data to external services.
