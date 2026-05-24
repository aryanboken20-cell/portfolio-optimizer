"""
Portfolio performance and risk metrics.

All functions take return series in *simple* return space unless noted.
Annualization assumes daily data with 252 trading days per year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import TRADING_DAYS


# ---------------------------------------------------------------------------
# Portfolio-level aggregation
# ---------------------------------------------------------------------------

def portfolio_return(weights: np.ndarray, mean_returns: pd.Series) -> float:
    """Annualized expected return of a portfolio with the given weights."""
    return float(np.dot(weights, mean_returns) * TRADING_DAYS)


def portfolio_volatility(weights: np.ndarray, cov_matrix: pd.DataFrame) -> float:
    """Annualized portfolio volatility (standard deviation)."""
    daily_var = float(weights @ cov_matrix.values @ weights)
    return float(np.sqrt(max(daily_var, 0.0) * TRADING_DAYS))


def portfolio_series(weights: np.ndarray, returns: pd.DataFrame) -> pd.Series:
    """Daily portfolio return series given fixed weights (no rebalancing drift)."""
    return returns @ weights


# ---------------------------------------------------------------------------
# Performance ratios
# ---------------------------------------------------------------------------

def sharpe_ratio(returns: pd.Series, rf_annual: float = 0.0) -> float:
    """
    Annualized Sharpe ratio.
    rf_annual is converted to a daily rate before subtracting from returns.
    """
    if len(returns) < 2:
        return float("nan")
    rf_daily = rf_annual / TRADING_DAYS
    excess = returns - rf_daily
    std = excess.std()
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, rf_annual: float = 0.0, target: float = 0.0) -> float:
    """
    Annualized Sortino ratio — like Sharpe, but penalizes only downside deviation.
    `target` is the minimum acceptable daily return (default 0).
    """
    if len(returns) < 2:
        return float("nan")
    rf_daily = rf_annual / TRADING_DAYS
    excess = returns - rf_daily
    downside = excess[excess < target]
    if len(downside) == 0:
        return float("inf")  # no downside ever — undefined but well-known convention
    downside_std = np.sqrt((downside ** 2).mean())
    if downside_std == 0:
        return float("nan")
    return float(excess.mean() / downside_std * np.sqrt(TRADING_DAYS))


def calmar_ratio(returns: pd.Series) -> float:
    """Annualized return / |max drawdown|. Useful for trend-following strategies."""
    ann_return = (1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1
    mdd = max_drawdown(returns)
    if mdd == 0:
        return float("nan")
    return float(ann_return / abs(mdd))


# ---------------------------------------------------------------------------
# Benchmark-relative metrics
# ---------------------------------------------------------------------------

def beta(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """
    Beta = Cov(portfolio, benchmark) / Var(benchmark).
    Aligns indices first; assumes both series are in the same return space.
    """
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return float("nan")
    cov = aligned.cov().iloc[0, 1]
    var = aligned.iloc[:, 1].var()
    if var == 0:
        return float("nan")
    return float(cov / var)


def alpha(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_annual: float = 0.0,
) -> float:
    """
    Jensen's alpha (annualized): the CAPM intercept.
    α = (R_p - R_f) - β * (R_b - R_f)
    """
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return float("nan")
    rf_daily = rf_annual / TRADING_DAYS
    b = beta(aligned.iloc[:, 0], aligned.iloc[:, 1])
    if np.isnan(b):
        return float("nan")
    rp = aligned.iloc[:, 0].mean()
    rb = aligned.iloc[:, 1].mean()
    daily_alpha = (rp - rf_daily) - b * (rb - rf_daily)
    return float(daily_alpha * TRADING_DAYS)


def tracking_error(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Annualized std of active returns (portfolio - benchmark)."""
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return float("nan")
    active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    return float(active.std() * np.sqrt(TRADING_DAYS))


def information_ratio(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Active return / tracking error. Manager skill metric."""
    te = tracking_error(portfolio_returns, benchmark_returns)
    if te == 0 or np.isnan(te):
        return float("nan")
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1, join="inner").dropna()
    active_ann = (aligned.iloc[:, 0].mean() - aligned.iloc[:, 1].mean()) * TRADING_DAYS
    return float(active_ann / te)


# ---------------------------------------------------------------------------
# Drawdown analytics
# ---------------------------------------------------------------------------

def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown at each point: (equity / running peak) - 1. Always <= 0."""
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    return equity / peak - 1


def max_drawdown(returns: pd.Series) -> float:
    """Most negative drawdown observed (a negative number)."""
    if len(returns) == 0:
        return float("nan")
    return float(drawdown_series(returns).min())


# ---------------------------------------------------------------------------
# Rolling metrics
# ---------------------------------------------------------------------------

def rolling_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
    """Annualized rolling volatility over a trading-day window."""
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def rolling_sharpe(returns: pd.Series, window: int = 60, rf_annual: float = 0.0) -> pd.Series:
    """Annualized rolling Sharpe ratio."""
    rf_daily = rf_annual / TRADING_DAYS
    excess = returns - rf_daily
    return (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(TRADING_DAYS)


# ---------------------------------------------------------------------------
# Convenience: full metric summary
# ---------------------------------------------------------------------------

def summary_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    rf_annual: float = 0.0,
) -> dict[str, float]:
    """
    Returns a dict of every headline metric — used to populate the metric cards.
    Keys are human-readable and consistent across the app.
    """
    ann_return = (1 + portfolio_returns).prod() ** (TRADING_DAYS / len(portfolio_returns)) - 1
    ann_vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS)

    metrics = {
        "Annual Return": float(ann_return),
        "Annual Volatility": float(ann_vol),
        "Sharpe Ratio": sharpe_ratio(portfolio_returns, rf_annual),
        "Sortino Ratio": sortino_ratio(portfolio_returns, rf_annual),
        "Max Drawdown": max_drawdown(portfolio_returns),
        "Calmar Ratio": calmar_ratio(portfolio_returns),
    }

    if benchmark_returns is not None and len(benchmark_returns) > 0:
        metrics["Beta"] = beta(portfolio_returns, benchmark_returns)
        metrics["Alpha"] = alpha(portfolio_returns, benchmark_returns, rf_annual)
        metrics["Tracking Error"] = tracking_error(portfolio_returns, benchmark_returns)
        metrics["Information Ratio"] = information_ratio(portfolio_returns, benchmark_returns)

    return metrics
