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

### Methodology

- Data loading and cleaning: trade and sentiment CSVs are canonicalized and timestamps parsed robustly (supports epoch ms/s and textual dates). Trades are normalized to daily (`day`) and merged with the Fear/Greed sentiment daily index.\
- Aggregation: per-account-per-day summaries are computed (daily PnL, trade counts, win rate, avg size/leverage when available).\
- Clustering: accounts are profiled by behavioral features (mean PnL, mean leverage, win rate, total trades) and clustered using KMeans to reveal archetypes.\
- Predictive model: a RandomForest classifier predicts whether the *next day* will be profitable for a given account-day using features (current day pnl, trades_count, win_rate, sentiment value, avg_leverage, avg_size). Model outputs include accuracy, feature importances, and per-sample probabilities.

## Modeling details

- Target: binary label whether the next-day PnL for an account-day is > 0.
- Features: `pnl`, `trades_count`, `win_rate`, `value` (sentiment numeric), `avg_leverage`, `avg_size` (missing optional features are filled with zeros).
- Model: RandomForestClassifier (default settings in `model.py`). Feature importances and a classification report are returned.

### Key Insights (automated)

- Sentiment regimes (Fear vs Greed) often show different PnL distributions: low medians and higher variance on Fear days imply adverse conditions for traders.\
- Behavioral segmentation isolates high-risk groups (e.g., high-leverage low-win traders) that account for disproportionate drawdowns.\
- Predictive signal: feature importances identify which features (e.g., current PnL, sentiment `value`, win_rate) most influence next-day profitability. If sentiment ranks highly, market sentiment has a short-term predictive role.

### Strategy Recommendations (rules of thumb)

1. Reduce leverage for accounts in clusters characterized by high mean leverage but low win rates, especially on Fear days.\
2. For frequent low-leverage traders with higher win rates during Greed regimes, consider increasing exposure via position sizing policies (not leverage) to capture positive edges.\
3. Use model probabilities (not just hard labels) to gate discretionary interventions: e.g., flag account-days with low predicted profit probability for closer monitoring or graduated margin checks.\

### Outputs included

- Interactive Streamlit dashboard with: time-series PnL, PnL by sentiment, trades per day, top-account treemap, clustering visualizations, feature importances, ROC curve, and automated insights.\
- Downloadable CSVs: daily summary, account clusters, and model test set with probabilities.
