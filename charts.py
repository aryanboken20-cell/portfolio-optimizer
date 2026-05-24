"""
Plotly chart factories. Each function takes data and returns a `go.Figure`.

Keeping all chart construction here makes the Streamlit page code thin and
the look-and-feel consistent. Every chart uses the dark theme from theme.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from visuals.theme import ASSET_PALETTE, COLORS, plotly_layout


# ---------------------------------------------------------------------------
# Efficient frontier + Monte Carlo cloud
# ---------------------------------------------------------------------------

def efficient_frontier_chart(
    frontier: pd.DataFrame,
    mc_portfolios: pd.DataFrame | None = None,
    max_sharpe: tuple[float, float] | None = None,
    min_vol: tuple[float, float] | None = None,
    benchmark: tuple[float, float, str] | None = None,
) -> go.Figure:
    """
    Efficient frontier with optional Monte Carlo cloud underneath and
    markers for the max-Sharpe and min-vol portfolios.
    """
    fig = go.Figure()

    # Background: Monte Carlo cloud colored by Sharpe
    if mc_portfolios is not None and not mc_portfolios.empty:
        fig.add_trace(go.Scattergl(
            x=mc_portfolios["volatility"],
            y=mc_portfolios["return"],
            mode="markers",
            marker=dict(
                size=4,
                color=mc_portfolios["sharpe"],
                colorscale="Viridis",
                opacity=0.55,
                colorbar=dict(
                    title=dict(text="Sharpe", font=dict(color=COLORS["text"])),
                    tickfont=dict(color=COLORS["muted"]),
                    bgcolor=COLORS["panel"],
                    outlinewidth=0,
                    thickness=12,
                ),
            ),
            name="Monte Carlo",
            hovertemplate="Vol: %{x:.2%}<br>Ret: %{y:.2%}<br>Sharpe: %{marker.color:.2f}<extra></extra>",
        ))

    # Foreground: efficient frontier curve
    fig.add_trace(go.Scatter(
        x=frontier["volatility"],
        y=frontier["return"],
        mode="lines",
        line=dict(color=COLORS["accent"], width=3),
        name="Efficient Frontier",
        hovertemplate="Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
    ))

    if max_sharpe is not None:
        fig.add_trace(go.Scatter(
            x=[max_sharpe[0]], y=[max_sharpe[1]],
            mode="markers",
            marker=dict(size=16, color=COLORS["warn"], symbol="star",
                        line=dict(color="white", width=1)),
            name="Max Sharpe",
            hovertemplate="Max Sharpe<br>Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
        ))

    if min_vol is not None:
        fig.add_trace(go.Scatter(
            x=[min_vol[0]], y=[min_vol[1]],
            mode="markers",
            marker=dict(size=14, color=COLORS["info"], symbol="diamond",
                        line=dict(color="white", width=1)),
            name="Min Volatility",
            hovertemplate="Min Vol<br>Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
        ))

    if benchmark is not None:
        fig.add_trace(go.Scatter(
            x=[benchmark[0]], y=[benchmark[1]],
            mode="markers",
            marker=dict(size=14, color=COLORS["danger"], symbol="x-thin",
                        line=dict(color=COLORS["danger"], width=3)),
            name=benchmark[2],
            hovertemplate=f"{benchmark[2]}<br>Vol: %{{x:.2%}}<br>Ret: %{{y:.2%}}<extra></extra>",
        ))

    fig.update_layout(**plotly_layout(
        title="Efficient Frontier",
        height=480,
        xaxis=dict(title="Annualized Volatility", tickformat=".0%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
        yaxis=dict(title="Annualized Return", tickformat=".0%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
    ))
    return fig


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------

def allocation_donut(weights: pd.Series, title: str = "Portfolio Allocation") -> go.Figure:
    """Donut chart of weights. Filters out near-zero allocations for clarity."""
    w = weights[weights.abs() > 1e-4].sort_values(ascending=False)

    fig = go.Figure(go.Pie(
        labels=w.index,
        values=w.values,
        hole=0.55,
        marker=dict(colors=ASSET_PALETTE[:len(w)], line=dict(color=COLORS["bg"], width=2)),
        textinfo="label+percent",
        textfont=dict(color="white", size=11),
        hovertemplate="%{label}<br>Weight: %{percent}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(title=title, height=400, showlegend=False))
    return fig


def allocation_bar(weights_dict: dict[str, pd.Series], title: str = "Allocation Comparison") -> go.Figure:
    """Side-by-side bar chart comparing multiple portfolios' weights."""
    fig = go.Figure()
    palette = [COLORS["accent"], COLORS["info"], COLORS["warn"], COLORS["purple"]]
    for i, (name, w) in enumerate(weights_dict.items()):
        fig.add_trace(go.Bar(
            x=w.index, y=w.values,
            name=name,
            marker=dict(color=palette[i % len(palette)]),
            hovertemplate="%{x}<br>%{y:.2%}<extra></extra>",
        ))
    fig.update_layout(**plotly_layout(
        title=title, height=400, barmode="group",
        yaxis=dict(title="Weight", tickformat=".0%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
    ))
    return fig


# ---------------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------------

def correlation_heatmap(corr: pd.DataFrame, title: str = "Asset Correlation") -> go.Figure:
    """Diverging heatmap centered at 0."""
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns, y=corr.index,
        colorscale="RdBu_r",
        zmid=0, zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text:.2f}",
        textfont=dict(size=10, color=COLORS["text"]),
        colorbar=dict(
            tickfont=dict(color=COLORS["muted"]),
            outlinewidth=0, thickness=12,
        ),
        hovertemplate="%{x} – %{y}<br>ρ = %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(title=title, height=480))
    return fig


# ---------------------------------------------------------------------------
# Time-series charts
# ---------------------------------------------------------------------------

def cumulative_returns_chart(series_dict: dict[str, pd.Series], title: str = "Cumulative Returns") -> go.Figure:
    """Plot growth of $1 for multiple series on the same axis."""
    fig = go.Figure()
    palette = [COLORS["accent"], COLORS["info"], COLORS["warn"], COLORS["purple"], COLORS["danger"]]
    for i, (name, s) in enumerate(series_dict.items()):
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values,
            mode="lines",
            name=name,
            line=dict(color=palette[i % len(palette)], width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra></extra>",
        ))
    fig.update_layout(**plotly_layout(
        title=title, height=400,
        yaxis=dict(title="Growth of $1", gridcolor=COLORS["grid"],
                   tickfont=dict(color=COLORS["muted"])),
    ))
    return fig


def drawdown_chart(dd: pd.Series, title: str = "Drawdown") -> go.Figure:
    """Filled drawdown area chart — visually emphasizes risk periods."""
    fig = go.Figure(go.Scatter(
        x=dd.index, y=dd.values,
        mode="lines",
        fill="tozeroy",
        line=dict(color=COLORS["danger"], width=1.5),
        fillcolor="rgba(248, 81, 73, 0.25)",
        name="Drawdown",
        hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2%}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(
        title=title, height=320,
        yaxis=dict(title="Drawdown", tickformat=".0%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
        showlegend=False,
    ))
    return fig


def rolling_volatility_chart(vol: pd.Series, title: str = "Rolling Volatility (30-day)") -> go.Figure:
    """Annualized rolling volatility line."""
    fig = go.Figure(go.Scatter(
        x=vol.index, y=vol.values,
        mode="lines",
        line=dict(color=COLORS["warn"], width=2),
        name="Rolling Vol",
        hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:.2%}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(
        title=title, height=320,
        yaxis=dict(title="Annualized Volatility", tickformat=".0%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
        showlegend=False,
    ))
    return fig


# ---------------------------------------------------------------------------
# Risk-specific
# ---------------------------------------------------------------------------

def risk_contribution_chart(rc: pd.Series, weights: pd.Series) -> go.Figure:
    """
    Two-bar comparison: each asset's weight vs its risk contribution.
    Reveals which assets contribute more risk than their weight suggests.
    """
    rc = rc.sort_values(ascending=False)
    weights = weights.reindex(rc.index)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=rc.index, y=weights.values,
        name="Capital Weight",
        marker=dict(color=COLORS["info"]),
        hovertemplate="%{x}<br>Weight: %{y:.2%}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=rc.index, y=rc.values,
        name="Risk Contribution",
        marker=dict(color=COLORS["danger"]),
        hovertemplate="%{x}<br>Risk: %{y:.2%}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(
        title="Capital vs Risk Contribution",
        height=380, barmode="group",
        yaxis=dict(tickformat=".0%", gridcolor=COLORS["grid"],
                   tickfont=dict(color=COLORS["muted"])),
    ))
    return fig


def return_distribution_chart(returns: pd.Series, var_value: float | None = None,
                              cvar_value: float | None = None) -> go.Figure:
    """Histogram of daily returns with VaR/CVaR markers."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns.values,
        nbinsx=60,
        marker=dict(color=COLORS["accent"], line=dict(color=COLORS["bg"], width=1)),
        name="Daily Returns",
        opacity=0.85,
        hovertemplate="Return: %{x:.2%}<br>Count: %{y}<extra></extra>",
    ))

    if var_value is not None:
        fig.add_vline(x=var_value, line=dict(color=COLORS["warn"], width=2, dash="dash"),
                      annotation_text=f"VaR: {var_value:.2%}", annotation_position="top",
                      annotation_font_color=COLORS["warn"])
    if cvar_value is not None:
        fig.add_vline(x=cvar_value, line=dict(color=COLORS["danger"], width=2, dash="dash"),
                      annotation_text=f"CVaR: {cvar_value:.2%}", annotation_position="bottom",
                      annotation_font_color=COLORS["danger"])

    fig.update_layout(**plotly_layout(
        title="Return Distribution",
        height=380,
        xaxis=dict(title="Daily Return", tickformat=".1%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
        yaxis=dict(title="Frequency", gridcolor=COLORS["grid"],
                   tickfont=dict(color=COLORS["muted"])),
        showlegend=False,
    ))
    return fig


def stress_test_chart(stress_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of portfolio P&L under each stress scenario."""
    fig = go.Figure(go.Bar(
        x=stress_df["portfolio_pnl"],
        y=stress_df["scenario"],
        orientation="h",
        marker=dict(
            color=stress_df["portfolio_pnl"],
            colorscale=[[0, COLORS["danger"]], [0.5, COLORS["warn"]], [1, COLORS["accent"]]],
            cmid=0,
        ),
        text=[f"{p:.1%}" for p in stress_df["portfolio_pnl"]],
        textposition="auto",
        textfont=dict(color="white"),
        hovertemplate="%{y}<br>Market shock: %{customdata:.1%}<br>Portfolio P&L: %{x:.2%}<extra></extra>",
        customdata=stress_df["market_shock"],
    ))
    fig.update_layout(**plotly_layout(
        title="Stress Test Scenarios",
        height=420,
        xaxis=dict(title="Estimated Portfolio P&L", tickformat=".0%",
                   gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
        yaxis=dict(gridcolor=COLORS["grid"], tickfont=dict(color=COLORS["muted"])),
        showlegend=False,
    ))
    return fig


def rebalancing_chart(rebal_df: pd.DataFrame) -> go.Figure:
    """Compare rebalanced vs buy-and-hold equity curves."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rebal_df.index, y=rebal_df["rebalanced_equity"],
        mode="lines", name="Rebalanced",
        line=dict(color=COLORS["accent"], width=2),
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=rebal_df.index, y=rebal_df["buy_hold_equity"],
        mode="lines", name="Buy & Hold",
        line=dict(color=COLORS["info"], width=2, dash="dash"),
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout(
        title="Rebalancing vs Buy & Hold",
        height=380,
        yaxis=dict(title="Growth of $1", gridcolor=COLORS["grid"],
                   tickfont=dict(color=COLORS["muted"])),
    ))
    return fig
