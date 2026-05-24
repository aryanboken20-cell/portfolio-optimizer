"""
Portfolio Optimization Dashboard
================================
A lightweight, institutional-style portfolio analytics app.

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data.loader import (
    DataLoadError,
    TRADING_DAYS,
    compute_returns,
    cumulative_returns,
    fetch_prices,
    validate_tickers,
)
from utils.metrics import (
    drawdown_series,
    portfolio_series,
    rolling_volatility,
    summary_metrics,
)
from utils.optimizer import (
    efficient_frontier,
    estimate_covariance,
    maximize_sharpe,
    minimize_volatility,
    risk_contribution,
)
from utils.risk import asset_betas, stress_test, var_report
from utils.simulation import monte_carlo_portfolios, rebalancing_simulation
from visuals.charts import (
    allocation_bar,
    allocation_donut,
    correlation_heatmap,
    cumulative_returns_chart,
    drawdown_chart,
    efficient_frontier_chart,
    rebalancing_chart,
    return_distribution_chart,
    risk_contribution_chart,
    rolling_volatility_chart,
    stress_test_chart,
)


# ---------------------------------------------------------------------------
# Page config + CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


_load_css()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def metric_card(label: str, value: str, kind: str = "neutral", delta: str | None = None) -> str:
    """Render a custom metric card. `kind` ∈ {positive, negative, neutral}."""
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value {kind}">{value}</div>'
        f'{delta_html}'
        f"</div>"
    )


def fmt_pct(x: float, places: int = 2) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "—"
    return f"{x:.{places}%}"


def fmt_num(x: float, places: int = 2) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "—"
    return f"{x:.{places}f}"


# ---------------------------------------------------------------------------
# Sidebar — all inputs live here
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Portfolio")

    default_tickers = "AAPL, MSFT, NVDA, GOOGL, AMZN, JPM, XOM, JNJ"
    ticker_input = st.text_input(
        "Tickers (comma-separated)",
        value=default_tickers,
        help="Stock tickers separated by commas. Bad tickers are dropped with a warning.",
    )

    benchmark = st.text_input(
        "Benchmark",
        value="SPY",
        help="Benchmark ticker for beta / alpha / tracking error. Default is SPY (S&P 500 ETF).",
    )

    st.markdown("### Date Range")
    today = date.today()
    default_start = today - timedelta(days=365 * 3)
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date = st.date_input("Start", value=default_start, max_value=today - timedelta(days=30))
    with col_d2:
        end_date = st.date_input("End", value=today, max_value=today)

    st.markdown("### Parameters")
    rf_rate = st.slider(
        "Risk-free rate (annual)",
        min_value=0.0, max_value=0.10, value=0.04, step=0.005,
        format="%.3f",
        help="Annualized risk-free rate used in Sharpe, Sortino, alpha calculations.",
    )

    allow_short = st.checkbox(
        "Allow short selling",
        value=False,
        help="If unchecked, weights are constrained to [0, 1].",
    )

    cov_method = st.selectbox(
        "Covariance estimator",
        options=["sample", "ledoit_wolf"],
        index=1,
        format_func=lambda x: "Sample (MLE)" if x == "sample" else "Ledoit-Wolf shrinkage",
        help="Ledoit-Wolf shrinks toward a structured target — more stable with many assets.",
    )

    st.markdown("### Simulation")
    n_simulations = st.select_slider(
        "Monte Carlo portfolios",
        options=[1000, 2500, 5000, 10000, 25000, 50000],
        value=10000,
    )

    st.markdown("### Risk")
    var_confidence = st.select_slider(
        "VaR confidence",
        options=[0.90, 0.95, 0.99],
        value=0.95,
        format_func=lambda x: f"{x:.0%}",
    )

    st.markdown("---")
    run = st.button("Run Analysis", use_container_width=True, type="primary")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="hero-title">Portfolio Optimization Dashboard</div>'
    '<div class="hero-subtitle">Modern Portfolio Theory · Risk Analytics · Stress Testing</div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main pipeline (runs on button click or first load)
# ---------------------------------------------------------------------------

if "ran_once" not in st.session_state:
    st.session_state.ran_once = False

if run or st.session_state.ran_once:
    st.session_state.ran_once = True

    # --- Parse tickers ---
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    if len(tickers) < 2:
        st.error("Please enter at least 2 tickers.")
        st.stop()

    all_tickers = tuple(tickers + [benchmark.strip().upper()])

    # --- Fetch data ---
    with st.spinner("Fetching market data from Yahoo Finance…"):
        try:
            prices = fetch_prices(all_tickers, start_date, end_date)
        except DataLoadError as e:
            st.error(f"Data load failed: {e}")
            st.stop()

    missing = validate_tickers(prices.columns, all_tickers)
    if missing:
        st.warning(f"These tickers could not be loaded and were dropped: {', '.join(missing)}")

    bench_sym = benchmark.strip().upper()
    if bench_sym not in prices.columns:
        st.error(f"Benchmark {bench_sym} could not be loaded. Cannot compute beta/alpha.")
        st.stop()

    asset_tickers = [t for t in prices.columns if t != bench_sym]
    if len(asset_tickers) < 2:
        st.error("Need at least 2 valid asset tickers (excluding benchmark).")
        st.stop()

    asset_prices = prices[asset_tickers]
    benchmark_prices = prices[bench_sym]

    asset_returns = compute_returns(asset_prices)
    benchmark_returns = compute_returns(benchmark_prices)

    # --- Core statistics ---
    mean_returns = asset_returns.mean()
    cov_matrix = estimate_covariance(asset_returns, method=cov_method)

    # --- Optimize ---
    with st.spinner("Optimizing portfolios…"):
        max_sharpe = maximize_sharpe(mean_returns, cov_matrix, rf_rate, allow_short)
        min_vol = minimize_volatility(mean_returns, cov_matrix, rf_rate, allow_short)
        frontier = efficient_frontier(mean_returns, cov_matrix, rf_rate, allow_short, n_points=50)

    # --- Monte Carlo ---
    with st.spinner(f"Running {n_simulations:,} Monte Carlo portfolios…"):
        mc = monte_carlo_portfolios(mean_returns, cov_matrix, n_simulations, rf_rate, allow_short)

    # ---------------------------------------------------------------
    # Top-line metric cards (max Sharpe portfolio)
    # ---------------------------------------------------------------
    ms_weights = max_sharpe.as_series()
    ms_port_returns = portfolio_series(max_sharpe.weights, asset_returns)
    ms_metrics = summary_metrics(ms_port_returns, benchmark_returns, rf_rate)

    st.markdown('<div class="section-header">Max Sharpe Portfolio — Headline Metrics</div>',
                unsafe_allow_html=True)

    cards = [
        ("Expected Return", fmt_pct(ms_metrics["Annual Return"]),
         "positive" if ms_metrics["Annual Return"] > 0 else "negative"),
        ("Volatility", fmt_pct(ms_metrics["Annual Volatility"]), "neutral"),
        ("Sharpe Ratio", fmt_num(ms_metrics["Sharpe Ratio"]),
         "positive" if ms_metrics["Sharpe Ratio"] > 1 else "neutral"),
        ("Sortino Ratio", fmt_num(ms_metrics["Sortino Ratio"]),
         "positive" if ms_metrics["Sortino Ratio"] > 1 else "neutral"),
        ("Max Drawdown", fmt_pct(ms_metrics["Max Drawdown"]), "negative"),
        ("Beta", fmt_num(ms_metrics.get("Beta", float("nan"))), "neutral"),
        ("Alpha", fmt_pct(ms_metrics.get("Alpha", float("nan"))),
         "positive" if ms_metrics.get("Alpha", 0) > 0 else "negative"),
        ("Info Ratio", fmt_num(ms_metrics.get("Information Ratio", float("nan"))), "neutral"),
    ]
    cols = st.columns(len(cards))
    for col, (label, val, kind) in zip(cols, cards):
        col.markdown(metric_card(label, val, kind), unsafe_allow_html=True)

    # ---------------------------------------------------------------
    # Tabs
    # ---------------------------------------------------------------
    tab_opt, tab_perf, tab_risk, tab_stress, tab_export = st.tabs([
        "🎯 Optimization",
        "📈 Performance",
        "⚠️ Risk",
        "💥 Stress & Rebalancing",
        "📥 Export",
    ])

    # =====================================================
    # TAB 1 — Optimization
    # =====================================================
    with tab_opt:
        col_l, col_r = st.columns([1.4, 1])

        with col_l:
            ms_point = (max_sharpe.volatility, max_sharpe.expected_return)
            mv_point = (min_vol.volatility, min_vol.expected_return)
            bench_ann_ret = float(benchmark_returns.mean() * TRADING_DAYS)
            bench_ann_vol = float(benchmark_returns.std() * np.sqrt(TRADING_DAYS))
            bench_point = (bench_ann_vol, bench_ann_ret, bench_sym)

            st.plotly_chart(
                efficient_frontier_chart(frontier, mc, ms_point, mv_point, bench_point),
                use_container_width=True,
            )

        with col_r:
            st.plotly_chart(
                allocation_donut(ms_weights, title="Max Sharpe Allocation"),
                use_container_width=True,
            )

        # Side-by-side comparison of optimal portfolios
        st.markdown('<div class="section-header">Portfolio Comparison</div>', unsafe_allow_html=True)

        comparison = pd.DataFrame({
            "Max Sharpe": max_sharpe.as_series(),
            "Min Volatility": min_vol.as_series(),
            "Equal Weight": pd.Series(
                np.full(len(asset_tickers), 1.0 / len(asset_tickers)),
                index=asset_tickers,
            ),
        })

        col_a, col_b = st.columns([1.5, 1])
        with col_a:
            st.plotly_chart(
                allocation_bar({c: comparison[c] for c in comparison.columns}),
                use_container_width=True,
            )
        with col_b:
            comparison_metrics = []
            for name, w in comparison.items():
                pr = portfolio_series(w.values, asset_returns)
                m = summary_metrics(pr, benchmark_returns, rf_rate)
                comparison_metrics.append({
                    "Portfolio": name,
                    "Return": m["Annual Return"],
                    "Vol": m["Annual Volatility"],
                    "Sharpe": m["Sharpe Ratio"],
                    "MaxDD": m["Max Drawdown"],
                })
            comp_df = pd.DataFrame(comparison_metrics).set_index("Portfolio")
            st.dataframe(
                comp_df.style.format({
                    "Return": "{:.2%}", "Vol": "{:.2%}",
                    "Sharpe": "{:.2f}", "MaxDD": "{:.2%}",
                }),
                use_container_width=True,
            )

        # Correlation
        st.markdown('<div class="section-header">Asset Correlation Matrix</div>', unsafe_allow_html=True)
        st.plotly_chart(correlation_heatmap(asset_returns.corr()), use_container_width=True)

    # =====================================================
    # TAB 2 — Performance
    # =====================================================
    with tab_perf:
        # Cumulative returns — max Sharpe vs benchmark vs equal weight
        eq_returns = portfolio_series(
            np.full(len(asset_tickers), 1.0 / len(asset_tickers)),
            asset_returns,
        )
        cum = {
            "Max Sharpe": cumulative_returns(ms_port_returns),
            "Equal Weight": cumulative_returns(eq_returns),
            bench_sym: cumulative_returns(benchmark_returns),
        }
        st.plotly_chart(
            cumulative_returns_chart(cum, title="Cumulative Returns — Growth of $1"),
            use_container_width=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                drawdown_chart(drawdown_series(ms_port_returns), "Max Sharpe — Drawdown"),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                rolling_volatility_chart(rolling_volatility(ms_port_returns, 30)),
                use_container_width=True,
            )

        # Full metric table — both portfolios + benchmark
        st.markdown('<div class="section-header">Full Performance Summary</div>', unsafe_allow_html=True)
        bench_metrics = summary_metrics(benchmark_returns, benchmark_returns, rf_rate)
        mv_port_returns = portfolio_series(min_vol.weights, asset_returns)
        mv_metrics = summary_metrics(mv_port_returns, benchmark_returns, rf_rate)

        all_metrics = pd.DataFrame({
            "Max Sharpe": ms_metrics,
            "Min Volatility": mv_metrics,
            f"{bench_sym} (Benchmark)": bench_metrics,
        })
        # Format percentage rows differently than ratio rows
        pct_rows = ["Annual Return", "Annual Volatility", "Max Drawdown", "Alpha", "Tracking Error"]
        styled = all_metrics.style.format({
            col: lambda v, _row=row: (f"{v:.2%}" if _row in pct_rows and not np.isnan(v)
                                       else f"{v:.3f}" if not np.isnan(v) else "—")
            for col in all_metrics.columns for row in all_metrics.index
        })
        # Simpler: format the whole frame with a row-aware function
        def _fmt(v, row):
            if pd.isna(v):
                return "—"
            if row in pct_rows:
                return f"{v:.2%}"
            return f"{v:.3f}"
        formatted = all_metrics.copy().astype(object)
        for r in all_metrics.index:
            for c in all_metrics.columns:
                formatted.loc[r, c] = _fmt(all_metrics.loc[r, c], r)
        st.dataframe(formatted, use_container_width=True)

    # =====================================================
    # TAB 3 — Risk
    # =====================================================
    with tab_risk:
        alpha_lvl = 1 - var_confidence
        var_horizon = st.radio(
            "VaR horizon",
            options=[1, 5, 10, 20],
            index=0,
            horizontal=True,
            format_func=lambda d: f"{d}-day",
        )
        var = var_report(ms_port_returns, alpha=alpha_lvl, horizon_days=var_horizon)

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(metric_card(
            f"Historical VaR ({var_confidence:.0%}, {var_horizon}d)",
            fmt_pct(var.historical_var), "negative",
        ), unsafe_allow_html=True)
        c2.markdown(metric_card(
            f"Parametric VaR",
            fmt_pct(var.parametric_var), "negative",
        ), unsafe_allow_html=True)
        c3.markdown(metric_card(
            f"Cornish-Fisher VaR",
            fmt_pct(var.cornish_fisher_var), "negative",
        ), unsafe_allow_html=True)
        c4.markdown(metric_card(
            f"CVaR / Expected Shortfall",
            fmt_pct(var.cvar), "negative",
        ), unsafe_allow_html=True)

        st.caption(
            "Three VaR methods are shown because they make different assumptions. "
            "Historical uses the empirical distribution. Parametric assumes Gaussian. "
            "Cornish-Fisher adjusts the Gaussian quantile for skew and kurtosis."
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                return_distribution_chart(
                    ms_port_returns,
                    var_value=var.historical_var if var_horizon == 1 else None,
                    cvar_value=var.cvar if var_horizon == 1 else None,
                ),
                use_container_width=True,
            )
        with col2:
            rc = risk_contribution(max_sharpe.weights, cov_matrix)
            st.plotly_chart(
                risk_contribution_chart(rc, ms_weights),
                use_container_width=True,
            )

    # =====================================================
    # TAB 4 — Stress + Rebalancing
    # =====================================================
    with tab_stress:
        # Stress test
        betas = asset_betas(asset_returns, benchmark_returns)
        stress = stress_test(max_sharpe.weights, betas.reindex(asset_tickers).fillna(1.0))

        col1, col2 = st.columns([1.4, 1])
        with col1:
            st.plotly_chart(stress_test_chart(stress), use_container_width=True)
        with col2:
            st.markdown("**Asset Betas (vs benchmark)**")
            beta_df = betas.reindex(asset_tickers).round(2).to_frame("Beta")
            st.dataframe(beta_df, use_container_width=True)
            st.caption(
                "Stress P&L is estimated as Σ wᵢ × βᵢ × market shock. "
                "This is a first-order approximation — real crisis correlations are non-linear."
            )

        # Rebalancing
        st.markdown('<div class="section-header">Rebalancing Simulation</div>', unsafe_allow_html=True)
        rebal_freq = st.radio(
            "Rebalancing frequency",
            options=["ME", "QE", "YE"],
            index=1,
            horizontal=True,
            format_func=lambda x: {"ME": "Monthly", "QE": "Quarterly", "YE": "Annual"}[x],
        )
        rebal_df = rebalancing_simulation(asset_returns, ms_weights, rebalance_freq=rebal_freq)
        st.plotly_chart(rebalancing_chart(rebal_df), use_container_width=True)

        rebal_final = rebal_df["rebalanced_equity"].iloc[-1] - 1
        bh_final = rebal_df["buy_hold_equity"].iloc[-1] - 1
        diff = rebal_final - bh_final
        st.caption(
            f"Final P&L: rebalanced **{rebal_final:.2%}** vs buy-and-hold **{bh_final:.2%}** "
            f"(difference: **{diff:+.2%}**)."
        )

    # =====================================================
    # TAB 5 — Export
    # =====================================================
    with tab_export:
        st.markdown("Download portfolio data as CSV for further analysis.")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                "📥 Max Sharpe weights",
                data=ms_weights.to_csv().encode(),
                file_name="max_sharpe_weights.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "📥 Efficient frontier",
                data=frontier.drop(columns=["weights"]).to_csv(index=False).encode(),
                file_name="efficient_frontier.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col3:
            full_report = pd.DataFrame({
                "Max Sharpe": ms_metrics,
                "Min Volatility": mv_metrics,
                f"{bench_sym}": bench_metrics,
            })
            st.download_button(
                "📥 Full metrics report",
                data=full_report.to_csv().encode(),
                file_name="metrics_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("**Raw data preview**")
        st.dataframe(prices.tail(10), use_container_width=True)

else:
    # Landing state
    st.info("👈 Configure your portfolio in the sidebar and click **Run Analysis** to begin.")
    st.markdown("""
    ### What this dashboard does

    - **Optimization**: SLSQP-based mean-variance optimization. Finds the max-Sharpe (tangency)
      and minimum-volatility portfolios, plus the full efficient frontier.
    - **Monte Carlo**: 10k+ random portfolios visualize the feasible set.
    - **Risk**: VaR (historical / parametric / Cornish-Fisher), CVaR, risk contribution decomposition.
    - **Benchmark**: Beta, alpha, tracking error, information ratio vs your chosen benchmark.
    - **Stress testing**: 7 historical crisis scenarios applied through asset betas.
    - **Rebalancing**: Monthly/quarterly/annual rebalancing vs buy-and-hold.

    Data is pulled from Yahoo Finance via `yfinance` and cached for the session.
    """)
