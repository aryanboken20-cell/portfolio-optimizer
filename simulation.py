"""
Monte Carlo simulation of portfolio weights.

Note: This is for VISUALIZING the feasible set / cloud of portfolios.
Finding the *optimal* portfolio is done analytically via SLSQP in optimizer.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import TRADING_DAYS
from utils.metrics import portfolio_return, portfolio_volatility


def monte_carlo_portfolios(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    n_simulations: int = 10_000,
    rf_annual: float = 0.0,
    allow_short: bool = False,
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Generate random portfolios and compute their (return, vol, Sharpe).

    Weight generation:
      long-only -> Dirichlet(1, ..., 1) gives uniform on the simplex.
      with shorts -> uniform on [-1, 1]^n then normalize to sum to 1.

    Returns DataFrame indexed by simulation, columns:
        return, volatility, sharpe, w_<ticker_1>, w_<ticker_2>, ...
    """
    rng = np.random.default_rng(seed)
    n_assets = len(mean_returns)
    tickers = list(mean_returns.index)

    if allow_short:
        raw = rng.uniform(-1, 1, size=(n_simulations, n_assets))
        # Normalize each row to sum to 1; reject rows whose sum is ~0
        sums = raw.sum(axis=1, keepdims=True)
        sums[np.abs(sums) < 1e-8] = 1.0
        weights = raw / sums
    else:
        weights = rng.dirichlet(np.ones(n_assets), size=n_simulations)

    # Vectorized return/vol computation — much faster than a Python loop
    daily_mean = mean_returns.values
    cov = cov_matrix.values

    rets = (weights @ daily_mean) * TRADING_DAYS
    # For each row w: w @ cov @ w. Use einsum for speed.
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights) * TRADING_DAYS)
    sharpes = np.where(vols > 0, (rets - rf_annual) / vols, np.nan)

    df = pd.DataFrame({
        "return": rets,
        "volatility": vols,
        "sharpe": sharpes,
    })
    for i, t in enumerate(tickers):
        df[f"w_{t}"] = weights[:, i]
    return df


def rebalancing_simulation(
    returns: pd.DataFrame,
    target_weights: pd.Series,
    rebalance_freq: str = "ME",
) -> pd.DataFrame:
    """
    Simulate periodic rebalancing back to target weights vs a buy-and-hold.

    rebalance_freq: pandas offset string. 'ME' month-end, 'QE' quarter-end,
                    'YE' year-end. (Older 'M'/'Q'/'Y' aliases also accepted
                    and translated for backward compatibility.)

    Returns DataFrame indexed by date with columns:
        rebalanced_equity, buy_hold_equity
    """
    # Backward compat: translate old aliases that pandas 2.x removed
    alias_map = {"M": "ME", "Q": "QE", "Y": "YE", "A": "YE"}
    rebalance_freq = alias_map.get(rebalance_freq, rebalance_freq)

    target_weights = target_weights.reindex(returns.columns).fillna(0.0)

    # --- Buy and hold benchmark: fixed weights, returns compounded ---
    bh_equity = (1 + returns @ target_weights).cumprod()

    # --- Periodic rebalancing ---
    # Track dollar weights w. After each day, w *= (1 + r). The portfolio's
    # equity is just w.sum() (starting at 1). On rebalance dates, we reset to
    # target proportions while preserving total equity.
    rebalance_dates = set(
        returns.resample(rebalance_freq).last().index.intersection(returns.index)
    )

    w = target_weights.values.copy()  # starts summing to 1
    path = []

    for date, r in returns.iterrows():
        w = w * (1 + r.values)         # mark to market
        path.append(float(w.sum()))    # equity = sum of dollar weights
        if date in rebalance_dates:
            w = target_weights.values * w.sum()  # restore target proportions

    rebalanced_equity = pd.Series(path, index=returns.index, name="rebalanced_equity")
    return pd.concat([rebalanced_equity, bh_equity.rename("buy_hold_equity")], axis=1)
