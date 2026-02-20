# Trader Performance vs Market Sentiment

This repository contains a compact data analysis and modeling pipeline that explores trader performance versus market sentiment (Fear/Greed index). It includes a Streamlit dashboard, helper modules, a reproducible notebook, and a simple predictive model & clustering pipeline.

## Contents

- `analysis.py` — data loading, timestamp parsing, and aggregation helpers.
- `model.py` — modeling utilities: prepare ML data, train a RandomForest classifier to predict next-day profitability, cluster accounts.
- `insights.py` — generate short textual insights from data/model outputs.
- `streamlit_app.py` — interactive dashboard (Streamlit) showing the pipeline step-by-step and the modeling outputs.
- `trader_sentiment_modeling.ipynb` — notebook that runs the same pipeline for review and reproducibility.
- `fear_greed_index.csv`, `historical_data.csv` — input datasets (expected in the repository root).
- `requirements.txt` — Python package requirements.

## Quick start (recommended)

1. Create and activate a virtual environment (Windows PowerShell example):

```powershell
python -m venv .venv
& .venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the Streamlit dashboard:

```powershell
streamlit run .\streamlit_app.py
```

The app will show a sidebar with CSV path inputs and date filters. Click "Load & Process" to run the entire pipeline; clustering and model training run automatically and results are displayed step-by-step.

## Notebook usage

Open and run `trader_sentiment_modeling.ipynb` in Jupyter or VS Code. It demonstrates the same steps programmatically:

- load data via `analysis.load_data()`
- parse & merge via `analysis.parse_and_merge()`
- aggregate via `analysis.aggregate_daily()`
- run clustering (`model.cluster_accounts`) and model training (`model.train_predictive_model`)

## Modeling details

- Target: binary label whether the next-day PnL for an account-day is > 0.
- Features: `pnl`, `trades_count`, `win_rate`, `value` (sentiment numeric), `avg_leverage`, `avg_size` (missing optional features are filled with zeros).
- Model: RandomForestClassifier (default settings in `model.py`). Feature importances and a classification report are returned.
