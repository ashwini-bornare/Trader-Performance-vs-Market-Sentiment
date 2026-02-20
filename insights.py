"""Generate simple textual insights from daily summaries, clustering, and model results."""
from typing import Dict, Any, List
import pandas as pd


def generate_insights(daily: pd.DataFrame, acct_clusters: pd.DataFrame = None, model_results: Dict[str, Any] = None) -> List[str]:
    insights = []
    if daily.empty:
        return ['No data available to generate insights.']

    # sentiment-level performance
    if 'classification' in daily.columns:
        grp = daily.groupby('classification').agg(mean_pnl=('pnl', 'mean'), mean_win_rate=('win_rate', 'mean'))
        best_sent = grp['mean_pnl'].idxmax()
        worst_sent = grp['mean_pnl'].idxmin()
        insights.append(f"Sentiment with highest average daily PnL: {best_sent}.")
        insights.append(f"Sentiment with lowest average daily PnL: {worst_sent}.")

    # model-derived insights
    if model_results is not None:
        acc = model_results.get('accuracy')
        if acc is not None:
            insights.append(f"Predictive model accuracy on test set: {acc:.2f}.")
        imps = model_results.get('importances')
        if imps is not None:
            top_feat = imps.index[0]
            insights.append(f"Top predictive feature: {top_feat}.")

        # behavior by sentiment vs predicted probability
        try:
            X_test = model_results.get('X_test')
            y_prob = model_results.get('y_prob')
            if X_test is not None and y_prob is not None and 'value' in X_test.columns:
                avg_val_highprob = X_test.loc[y_prob > 0.6, 'value'].mean()
                avg_val_lowprob = X_test.loc[y_prob < 0.4, 'value'].mean()
                insights.append(f"Average sentiment 'value' for high-prob profitable rows: {avg_val_highprob:.2f}; for low-prob: {avg_val_lowprob:.2f}.")
        except Exception:
            pass

    # clustering insights
    if acct_clusters is not None and 'cluster' in acct_clusters.columns:
        counts = acct_clusters['cluster'].value_counts().to_dict()
        insights.append(f"Trader clusters (counts): {counts}.")
        # find cluster with highest mean_pnl
        best_cluster = acct_clusters.groupby('cluster')['mean_pnl'].mean().idxmax()
        insights.append(f"Cluster {best_cluster} shows highest mean PnL on average.")

    # actionable rule-of-thumb examples
    insights.append('Rule of thumb: consider reducing leverage in clusters with low win_rate and high avg leverage.')

    return insights
