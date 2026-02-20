"""Fancy Streamlit dashboard for Trader Performance vs Fear/Greed.

Run with: `streamlit run streamlit_app.py` from the project root.
"""
import sys
from datetime import timedelta, date

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from analysis import load_data, parse_and_merge, aggregate_daily

# page config
st.set_page_config(layout='wide', page_title='Trader vs Sentiment', page_icon='📈')

# Guard for direct python invocation
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except Exception:
    get_script_run_ctx = None

if get_script_run_ctx is None or get_script_run_ctx() is None:
    print('This app must be run with Streamlit. Run:')
    print('    streamlit run streamlit_app.py')
    sys.exit(0)


@st.cache_data
def cached_load(sent_path, trades_path):
    return load_data(sent_path, trades_path)


def prepare_ui_and_data():
    st.sidebar.header('Data & Filters')
    sent_path = st.sidebar.text_input('Sentiment CSV', 'data/fear_greed_index.csv')
    trades_path = st.sidebar.text_input('Trades CSV', 'data/historical_data.csv')

    st.sidebar.markdown('---')
    # Set the default dates
    start_default = date(2018, 1, 1)
    end_default = date.today()
    date_min = st.sidebar.date_input('Start date (optional)', value=start_default)
    date_max = st.sidebar.date_input('End date (optional)', value=end_default)
    top_n = st.sidebar.slider('Top accounts to show', 5, 50, 20)

    load_button = st.sidebar.button('Load & Process')
    # Persist chosen paths/filters so reruns (e.g., download) can reuse them
    if load_button:
        st.session_state['last_params'] = dict(sent_path=sent_path, trades_path=trades_path,
                                                date_min=str(date_min), date_max=str(date_max), top_n=top_n)
        st.session_state['loaded'] = True
    return sent_path, trades_path, date_min, date_max, top_n, load_button


def main():
    sent_path, trades_path, date_min, date_max, top_n, load_button = prepare_ui_and_data()

    st.title('Trader Performance vs Market Sentiment')
    st.markdown('Interactive dashboard exploring how Fear/Greed relates to trader behaviour and daily PnL.')

    # allow persisted loaded state so reruns (from downloads) do not clear the view
    loaded_flag = st.session_state.get('loaded', False)
    if not (load_button or loaded_flag):
        st.info('Use the sidebar and click **Load & Process** to run the analysis.')
        return

    # If we have cached results in session_state from a prior load, reuse them
    if st.session_state.get('daily') is not None and not load_button:
        daily = st.session_state['daily']
        merged = st.session_state['merged']
        sentiment = st.session_state.get('sentiment')
    else:
        with st.spinner('Loading data...'):
            sentiment, trades = cached_load(sent_path, trades_path)
            merged, sentiment = parse_and_merge(sentiment, trades)
            daily = aggregate_daily(merged)
        # save to session_state so download-button reruns reuse the data
        st.session_state['daily'] = daily
        st.session_state['merged'] = merged
        st.session_state['sentiment'] = sentiment

    # prepare session storage for model/cluster outputs
    if 'model_results' not in st.session_state:
        st.session_state['model_results'] = None
    if 'acct_clusters' not in st.session_state:
        st.session_state['acct_clusters'] = None

    if daily.empty:
        st.error('No daily data produced — check your CSVs and timestamp parsing.')
        st.write('Preview merged trades:')
        st.dataframe(merged.head())
        return

    # apply optional date filters
    if isinstance(date_min, pd.Timestamp) or hasattr(date_min, 'year'):
        try:
            # convert to datetime64
            dmin = pd.to_datetime(date_min)
            daily = daily[daily['day'] >= dmin]
        except Exception:
            pass
    if isinstance(date_max, pd.Timestamp) or hasattr(date_max, 'year'):
        try:
            dmax = pd.to_datetime(date_max) + timedelta(days=1) - timedelta(seconds=1)
            daily = daily[daily['day'] <= dmax]
        except Exception:
            pass

    # KPI cards
    total_trades = int(merged.shape[0])
    unique_accounts = int(daily['account'].nunique())
    total_pnl = float(daily['pnl'].sum())

    k1, k2, k3, k4 = st.columns([2,2,2,3])
    k1.metric('Total trades', f'{total_trades:,}')
    k2.metric('Unique accounts', f'{unique_accounts:,}')
    k3.metric('Total PnL', f'${total_pnl:,.0f}')
    avg_trades = daily['trades_count'].mean()
    k4.metric('Avg trades/day', f'{avg_trades:.1f}')

    st.markdown('---')

    # Top row charts: pnl time series and distribution by sentiment
    col1, col2 = st.columns([2,1])

    with col1:
        st.subheader('Daily PnL over time')
        pnl_ts = daily.groupby('day')['pnl'].sum().reset_index()
        fig_ts = px.line(pnl_ts, x='day', y='pnl', title='Daily total PnL', markers=True)
        st.plotly_chart(fig_ts, use_container_width=True)
        st.markdown("**Why this matters**: The daily PnL time series shows aggregate profit/loss across all accounts each day. Look for regime changes, persistent drawdowns, or spikes that coincide with extreme sentiment values. A downward trend suggests deteriorating trader performance overall.")

    with col2:
        st.subheader('PnL distribution by Sentiment')
        if 'classification' in daily.columns:
            fig_box = px.box(daily, x='classification', y='pnl', points='outliers', title='Daily PnL by Sentiment')
            st.plotly_chart(fig_box, use_container_width=True)
            st.markdown("**Why this matters**: This boxplot compares the spread and central tendency of daily PnL across sentiment regimes (e.g., Fear vs Greed). Wider spreads or lower medians on Fear days indicate worse outcomes for traders when sentiment is fearful.")

    st.markdown('---')

    # Mid row: trades count and top accounts
    c1, c2 = st.columns([1.6,1])
    with c1:
        st.subheader('Trades per Day by Sentiment')
        fig_tr = px.box(daily, x='classification', y='trades_count', title='Trades per Day by Sentiment')
        st.plotly_chart(fig_tr, use_container_width=True)
        st.markdown("**Why this matters**: Changes in trade frequency across sentiment regimes reveal behavioural shifts — e.g., more trades during Greed may indicate overtrading. Monitor whether higher activity correlates with better or worse PnL.")

    with c2:
        st.subheader('Top accounts by total PnL')
        acct = daily.groupby('account').agg(total_pnl=('pnl','sum'), total_trades=('trades_count','sum')).reset_index()
        acct = acct.sort_values('total_pnl', ascending=False).head(top_n)
        st.dataframe(acct)
        # treemap
        if not acct.empty:
            fig_tree = px.treemap(acct, path=['account'], values='total_pnl', title='Top accounts PnL Treemap')
            st.plotly_chart(fig_tree, use_container_width=True)
            st.markdown("**Why this matters**: The treemap surfaces which accounts contribute most to aggregate PnL. Use it to detect concentration risk and identify accounts to profile further.")

    st.markdown('---')

    # Allow CSV download of daily
    csv = daily.to_csv(index=False).encode('utf-8')
    st.download_button('Download daily CSV', csv, file_name='daily_summary.csv', mime='text/csv')

    st.markdown('---')
    st.write('Data preview (daily):')
    st.dataframe(daily.sort_values('pnl', ascending=False).head(100))

    # Modeling & Clustering section
    st.markdown('---')
    st.header('Modeling & Clustering')
    import model as mdl
    import insights as ins

    # Run full modeling pipeline automatically and display each step
    with st.spinner('Running clustering and training (this may take a moment)...'):
        try:
            acct_clusters = mdl.cluster_accounts(daily, n_clusters=3)
            st.session_state['acct_clusters'] = acct_clusters
        except Exception as e:
            acct_clusters = None
            st.error(f'Clustering failed: {e}')
        try:
            model_results = mdl.train_predictive_model(daily)
            st.session_state['model_results'] = model_results
        except Exception as e:
            model_results = None
            st.error(f'Model training failed: {e}')

    # Display clustering results (auto-run produced `acct_clusters`)
    st.subheader('Clustering results')
    acct_clusters = st.session_state.get('acct_clusters')
    if acct_clusters is not None:
        st.write('Top accounts per cluster (sample):')
        st.dataframe(acct_clusters.head(50))
        fig_c = px.histogram(acct_clusters, x='cluster', title='Cluster membership counts')
        st.plotly_chart(fig_c, use_container_width=True)
        st.markdown("**Why this matters**: Clustering groups traders into behavioural archetypes (e.g., high-leverage low-win vs low-leverage high-win). This helps tailor risk rules and product offerings by cluster.")
        fig_sc = px.scatter(acct_clusters, x='mean_leverage', y='win_rate', color='cluster', size='total_trades', hover_name='account', title='Clusters: leverage vs win_rate')
        st.plotly_chart(fig_sc, use_container_width=True)
        st.markdown("**Interpretation tip**: Clusters with high mean_leverage and low win_rate are high-risk and may benefit from leverage caps or guidance.")
    else:
        st.info('Clustering not available.')

    # Display model results (auto-run produced `model_results`)
    st.subheader('Predictive model results')
    model_results = st.session_state.get('model_results')
    if model_results is not None:
        st.success(f"Model accuracy (test): {model_results['accuracy']:.3f}")
        fi = model_results['importances'].reset_index()
        fi.columns = ['feature','importance']
        fig_fi = px.bar(fi, x='feature', y='importance', title='Feature importances')
        st.plotly_chart(fig_fi, use_container_width=True)
        st.markdown("**Why this matters**: Feature importances show which variables drive next-day profitability predictions. For example, if sentiment `value` ranks highly, market sentiment materially informs short-term trader outcomes.")
        cr = model_results['report']
        cr_df = pd.DataFrame(cr).transpose()
        st.write('Classification report (test):')
        st.dataframe(cr_df)
        # ROC AUC if probability predictions available
        try:
            from sklearn.metrics import roc_auc_score, roc_curve
            y_test = model_results.get('y_test')
            y_prob = model_results.get('y_prob')
            if y_test is not None and y_prob is not None:
                auc = roc_auc_score(y_test, y_prob)
                st.write(f'ROC AUC: {auc:.3f}')
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                roc_fig = px.area(x=fpr, y=tpr, title=f'ROC curve (AUC={auc:.3f})', labels={'x':'FPR','y':'TPR'})
                roc_fig.add_shape(type='line', x0=0, x1=1, y0=0, y1=1, line=dict(dash='dash'))
                st.plotly_chart(roc_fig, use_container_width=True)
                st.markdown("**Why this matters**: ROC AUC summarises predictive discrimination; higher values mean the model better separates profitable vs non-profitable next days. Use probabilities for risk-threshold rules rather than raw classifications.")
        except Exception:
            pass
    else:
        st.info('Model results not available.')

    # Insights
    st.markdown('---')
    st.header('Automated Insights')
    acct_clusters = st.session_state.get('acct_clusters')
    model_results = st.session_state.get('model_results')
    the_insights = ins.generate_insights(daily, acct_clusters=acct_clusters, model_results=model_results)
    for s in the_insights:
        st.write('- ' + s)

    st.markdown('---')
    st.header('Output charts & tables')
    st.markdown('Download CSV snapshots of key outputs:')
    # daily CSV already provided above — add clusters and model test set
    if acct_clusters is not None:
        csv_acct = acct_clusters.to_csv(index=False).encode('utf-8')
        st.download_button('Download account clusters CSV', csv_acct, file_name='account_clusters.csv', mime='text/csv')
    if model_results is not None:
        X_test = model_results.get('X_test')
        y_test = model_results.get('y_test')
        y_prob = model_results.get('y_prob')
        if X_test is not None and y_test is not None:
            df_test = X_test.copy()
            df_test['y_test'] = y_test.values
            if y_prob is not None:
                df_test['y_prob'] = y_prob
            csv_test = df_test.to_csv(index=False).encode('utf-8')
            st.download_button('Download model test set CSV', csv_test, file_name='model_test_set.csv', mime='text/csv')

    st.markdown('---')
    st.header('Write-up (methodology, insights, recommendations)')
    try:
        with open('writeup.md', 'r', encoding='utf-8') as f:
            writeup = f.read()
            st.markdown(writeup)
    except Exception:
        st.info('Write-up not found. See README.md for a summary.')


if __name__ == '__main__':
    main()