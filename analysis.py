"""Simple, readable data loading and processing helpers for the assignment.

Functions:
- load_data: read CSVs and canonicalize columns
- parse_and_merge: robust timestamp parsing and merge with sentiment
- aggregate_daily: compute per-account per-day summaries

Keep code small and well-documented so it's easy to use from a notebook
or from a Streamlit app.
"""
from typing import Tuple
import pandas as pd
import numpy as np


def canonicalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase, underscores, no spaces."""
    mapping = {c: c.strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns}
    return df.rename(columns=mapping)


def load_data(sentiment_path: str = 'data/fear_greed_index.csv', trades_path: str = 'data/historical_data.csv') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read CSVs and canonicalize columns. Returns (sentiment, trades)."""
    sentiment = pd.read_csv(sentiment_path)
    trades = pd.read_csv(trades_path)
    sentiment = canonicalize_cols(sentiment)
    trades = canonicalize_cols(trades)
    return sentiment, trades


def _try_parse_ts(series: pd.Series) -> pd.Series:
    """Attempt parsing a time column that could be epoch ms, epoch s, or textual.

    Returns a pandas.DatetimeIndex (dtype datetime64[ns]) with NaT for failures.
    """
    # try numeric epoch parsing first
    s_numeric = pd.to_numeric(series, errors='coerce')
    dt_ms = pd.to_datetime(s_numeric, unit='ms', origin='unix', errors='coerce')
    dt_s = pd.to_datetime(s_numeric, unit='s', origin='unix', errors='coerce')
    dt_text = pd.to_datetime(series, errors='coerce')
    # prefer ms -> s -> text
    return dt_ms.fillna(dt_s).fillna(dt_text)


def parse_and_merge(sentiment: pd.DataFrame, trades: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parse timestamps, normalize to daily keys, merge sentiment onto trades, and return (merged, sentiment).

    The function will add `trade_time` (datetime) and `day` (normalized midnight) to `trades`,
    and will add `day` (datetime) to `sentiment`.
    """
    # sentiment date
    date_cols = [c for c in sentiment.columns if 'date' in c]
    if not date_cols:
        raise ValueError('No date-like column found in sentiment data')
    sentiment['date_dt'] = pd.to_datetime(sentiment[date_cols[0]], errors='coerce')
    sentiment['day'] = pd.to_datetime(sentiment['date_dt']).dt.normalize()

    # pick a timestamp-like column in trades
    ts_candidates = [c for c in trades.columns if 'time' in c or 'timestamp' in c]
    chosen_col = None
    chosen_dt = None
    best_count = -1
    # evaluate candidates by how many non-NA datetimes we get
    for c in ts_candidates:
        dt = _try_parse_ts(trades[c])
        non_na = dt.notna().sum()
        if non_na > best_count:
            best_count = non_na
            chosen_col = c
            chosen_dt = dt

    # fallback: try numeric columns with large medians (likely epoch)
    if best_count <= 0:
        numeric_cols = [c for c in trades.columns if pd.api.types.is_numeric_dtype(trades[c])]
        for c in numeric_cols:
            med = trades[c].abs().median() if len(trades[c]) else 0
            if med > 1e9:  # heuristic threshold
                dt = _try_parse_ts(trades[c])
                non_na = dt.notna().sum()
                if non_na > best_count:
                    best_count = non_na
                    chosen_col = c
                    chosen_dt = dt

    # if still not found, try textual date-like columns
    if best_count <= 0:
        text_date_cols = [c for c in trades.columns if 'date' in c or 'day' in c]
        for c in text_date_cols:
            dt = pd.to_datetime(trades[c], errors='coerce')
            non_na = dt.notna().sum()
            if non_na > best_count:
                best_count = non_na
                chosen_col = c
                chosen_dt = dt

    if chosen_col is None or chosen_dt is None or best_count == 0:
        trades['trade_time'] = pd.NaT
    else:
        trades['trade_time'] = chosen_dt

    trades['day'] = pd.to_datetime(trades['trade_time']).dt.normalize()

    # merge on normalized day
    merged = trades.merge(sentiment[['day', 'classification', 'value']], on='day', how='left')
    merged['classification'] = merged['classification'].fillna('Unknown')

    return merged, sentiment


def aggregate_daily(merged: pd.DataFrame, account_col_candidates=None) -> pd.DataFrame:
    """Aggregate merged trade-level data to per-account per-day summaries.

    The function tries to find an account column automatically. Returns `daily` DataFrame
    with columns: account, day, pnl, trades_count, wins, win_rate, avg_size (optional), avg_leverage (optional), classification, value
    """
    if account_col_candidates is None:
        account_col_candidates = [c for c in merged.columns if 'account' in c or c.lower().startswith('acc')]
    account_col = account_col_candidates[0] if account_col_candidates else None
    if account_col is None:
        raise ValueError('No account-like column found in merged data')

    # find pnl column heuristically
    possible_pnl = [c for c in merged.columns if 'closed' in c and 'pnl' in c]
    if not possible_pnl:
        possible_pnl = [c for c in merged.columns if 'pnl' in c]
    pnl_col = possible_pnl[0] if possible_pnl else None
    if pnl_col is not None:
        merged['_closed_pnl'] = pd.to_numeric(merged[pnl_col], errors='coerce')
    else:
        merged['_closed_pnl'] = np.nan

    merged['win'] = merged['_closed_pnl'] > 0

    # basic aggregation
    daily = merged.groupby([account_col, 'day']).agg(
        pnl=pd.NamedAgg(column='_closed_pnl', aggfunc='sum'),
        trades_count=pd.NamedAgg(column='_closed_pnl', aggfunc='count'),
        wins=pd.NamedAgg(column='win', aggfunc='sum')
    ).reset_index()

    # optional averages
    size_cols = [c for c in merged.columns if 'size' in c]
    if size_cols:
        daily['avg_size'] = merged.groupby([account_col, 'day'])[size_cols[0]].mean().values
    lev_cols = [c for c in merged.columns if 'lev' in c]
    if lev_cols:
        daily['avg_leverage'] = merged.groupby([account_col, 'day'])[lev_cols[0]].mean().values

    daily['win_rate'] = daily['wins'] / daily['trades_count']

    # join sentiment classification back (by day)
    if 'classification' in merged.columns:
        daily = daily.merge(merged[['day', 'classification', 'value']].drop_duplicates('day'), on='day', how='left')

    # rename account column to `account` for consistency in downstream code
    if account_col != 'account':
        daily = daily.rename(columns={account_col: 'account'})

    return daily
