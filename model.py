"""Modeling utilities: predictive model for next-day profitability and clustering.

Contains:
- prepare_ml_data(daily)
- train_predictive_model(daily)
- cluster_accounts(daily)
"""
from typing import Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.cluster import KMeans


def prepare_ml_data(daily: pd.DataFrame) -> pd.DataFrame:
    """Create features and next-day target from `daily` (account, day) DataFrame.

    Returns DataFrame ready for ML with columns: features..., target_profitable
    """
    df = daily.copy()
    df = df.sort_values(['account', 'day'])
    # create next-day pnl per account
    df['next_pnl'] = df.groupby('account')['pnl'].shift(-1)
    # drop rows without next-day pnl
    df = df.dropna(subset=['next_pnl']).copy()
    df['target_profitable'] = (df['next_pnl'] > 0).astype(int)

    # features to use (fill NaNs with 0)
    features = ['pnl', 'trades_count', 'win_rate', 'value', 'avg_leverage', 'avg_size']
    for f in features:
        if f not in df.columns:
            df[f] = 0
    df[features] = df[features].fillna(0)

    return df


def train_predictive_model(daily: pd.DataFrame, test_size: float = 0.25, random_state: int = 1) -> Dict[str, Any]:
    """Train a RandomForest to predict next-day profitability.

    Returns dict with model, X_test, y_test, y_pred, metrics, feature_importances.
    """
    df = prepare_ml_data(daily)
    features = ['pnl', 'trades_count', 'win_rate', 'value', 'avg_leverage', 'avg_size']
    X = df[features]
    y = df['target_profitable']

    if len(y.unique()) < 2:
        raise ValueError('Not enough label variety to train classifier')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)

    return {
        'model': clf,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'accuracy': acc,
        'report': report,
        'importances': importances,
        'features': features
    }


def cluster_accounts(daily: pd.DataFrame, n_clusters: int = 3, random_state: int = 0) -> pd.DataFrame:
    """Cluster account-level behavioral features into `n_clusters`.

    Returns account-level DataFrame with a `cluster` column.
    """
    # build aggregation dynamically to avoid KeyError when optional columns are missing
    agg_kwargs = {
        'mean_pnl': ('pnl', 'mean'),
        'win_rate': ('win_rate', 'mean'),
        'total_trades': ('trades_count', 'sum')
    }
    if 'avg_leverage' in daily.columns:
        agg_kwargs['mean_leverage'] = ('avg_leverage', 'mean')

    acct = daily.groupby('account').agg(**agg_kwargs).reset_index()
    acct = acct.fillna(0)

    # ensure mean_leverage column exists for downstream code
    if 'mean_leverage' not in acct.columns:
        acct['mean_leverage'] = 0.0

    X = acct[['mean_pnl', 'mean_leverage', 'win_rate', 'total_trades']]
    # simple scaling (not using sklearn scaler to keep dependencies minimal)
    X_scaled = (X - X.mean()) / (X.std().replace(0, 1))

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    acct['cluster'] = kmeans.fit_predict(X_scaled)

    return acct
