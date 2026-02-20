## Trader Performance vs Market Sentiment — Short Write-up

### Methodology

- Data loading and cleaning: trade and sentiment CSVs are canonicalized and timestamps parsed robustly (supports epoch ms/s and textual dates). Trades are normalized to daily (`day`) and merged with the Fear/Greed sentiment daily index.\
- Aggregation: per-account-per-day summaries are computed (daily PnL, trade counts, win rate, avg size/leverage when available).\
- Clustering: accounts are profiled by behavioral features (mean PnL, mean leverage, win rate, total trades) and clustered using KMeans to reveal archetypes.\
- Predictive model: a RandomForest classifier predicts whether the *next day* will be profitable for a given account-day using features (current day pnl, trades_count, win_rate, sentiment value, avg_leverage, avg_size). Model outputs include accuracy, feature importances, and per-sample probabilities.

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
