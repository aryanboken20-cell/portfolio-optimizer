"""
Portfolio optimization — Modern Portfolio Theory via SLSQP.

Why SLSQP and not Monte Carlo for finding optima?
  - Monte Carlo samples the feasible set; with N assets the optimum lies on a
    (N-1)-dimensional surface that's vanishingly unlikely to be sampled exactly.
  - SLSQP with analytical-ish gradients converges in milliseconds.
  - We still run Monte Carlo separately for *visualization* of the feasible cloud.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from data.loader import TRADING_DAYS
from utils.metrics import portfolio_return, portfolio_volatility


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class OptimizationResult:
    """Result of a single optimization run."""
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float
    tickers: list[str]

    def as_series(self) -> pd.Series:
        return pd.Series(self.weights, index=self.tickers, name="weight")


# ---------------------------------------------------------------------------
# Covariance estimation
# ---------------------------------------------------------------------------

def estimate_covariance(returns: pd.DataFrame, method: str = "sample") -> pd.DataFrame:
    """
    Estimate the (daily) covariance matrix of asset returns.

    method='sample'      -> standard MLE estimator. Noisy with many assets.
    method='ledoit_wolf' -> Ledoit-Wolf shrinkage toward a structured target.
                            Far more stable when N assets is large relative to T.
    """
    if method == "sample":
        return returns.cov()
    if method == "ledoit_wolf":
        lw = LedoitWolf().fit(returns.values)
        return pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)
    raise ValueError(f"Unknown covariance method: {method!r}")


# ---------------------------------------------------------------------------
# Core optimizers
# ---------------------------------------------------------------------------

def _make_bounds(n: int, allow_short: bool) -> list[tuple[float, float]]:
    return [(-1.0, 1.0) if allow_short else (0.0, 1.0)] * n


def _sum_to_one(w: np.ndarray) -> float:
    return float(np.sum(w) - 1.0)


def maximize_sharpe(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf_annual: float = 0.0,
    allow_short: bool = False,
) -> OptimizationResult:
    """
    Find the tangency portfolio (max Sharpe ratio).
    Minimizes the negative Sharpe ratio subject to weights summing to 1.
    """
    n = len(mean_returns)
    tickers = list(mean_returns.index)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = portfolio_return(w, mean_returns)
        vol = portfolio_volatility(w, cov_matrix)
        if vol == 0:
            return 1e9
        return -(ret - rf_annual) / vol

    result = minimize(
        neg_sharpe,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=_make_bounds(n, allow_short),
        constraints=[{"type": "eq", "fun": _sum_to_one}],
        options={"ftol": 1e-10, "maxiter": 500},
    )

    w = result.x
    ret = portfolio_return(w, mean_returns)
    vol = portfolio_volatility(w, cov_matrix)
    sharpe = (ret - rf_annual) / vol if vol > 0 else float("nan")
    return OptimizationResult(w, ret, vol, sharpe, tickers)


def minimize_volatility(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf_annual: float = 0.0,
    allow_short: bool = False,
    target_return: float | None = None,
) -> OptimizationResult:
    """
    Minimum-variance portfolio. If `target_return` is given, finds the
    minimum-variance portfolio that achieves at least that annualized return —
    this is the building block for the efficient frontier.
    """
    n = len(mean_returns)
    tickers = list(mean_returns.index)

    def objective(w: np.ndarray) -> float:
        return portfolio_volatility(w, cov_matrix)

    constraints: list[dict] = [{"type": "eq", "fun": _sum_to_one}]
    if target_return is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w: portfolio_return(w, mean_returns) - target_return,
        })

    result = minimize(
        objective,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=_make_bounds(n, allow_short),
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )

    w = result.x
    ret = portfolio_return(w, mean_returns)
    vol = portfolio_volatility(w, cov_matrix)
    sharpe = (ret - rf_annual) / vol if vol > 0 else float("nan")
    return OptimizationResult(w, ret, vol, sharpe, tickers)


# ---------------------------------------------------------------------------
# Efficient frontier
# ---------------------------------------------------------------------------

def efficient_frontier(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf_annual: float = 0.0,
    allow_short: bool = False,
    n_points: int = 60,
) -> pd.DataFrame:
    """
    Sweep target returns from min-variance to max-return; solve at each level.
    Returns a DataFrame with columns: ['return', 'volatility', 'sharpe', 'weights'].
    """
    # Bracket the target return range
    min_vol = minimize_volatility(mean_returns, cov_matrix, rf_annual, allow_short)
    r_lo = min_vol.expected_return
    r_hi = float(mean_returns.max() * TRADING_DAYS)

    if r_hi <= r_lo:  # degenerate (single asset etc.)
        r_hi = r_lo + 1e-3

    targets = np.linspace(r_lo, r_hi, n_points)
    rows = []
    for t in targets:
        try:
            res = minimize_volatility(mean_returns, cov_matrix, rf_annual, allow_short, target_return=t)
            rows.append({
                "return": res.expected_return,
                "volatility": res.volatility,
                "sharpe": res.sharpe,
                "weights": res.weights,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Risk contribution decomposition
# ---------------------------------------------------------------------------

def risk_contribution(weights: np.ndarray, cov_matrix: pd.DataFrame) -> pd.Series:
    """
    Decompose total portfolio variance by asset.
    RC_i = w_i * (Σw)_i / (w^T Σ w)
    Sums to 1.0 — these are the *percentage* contributions to risk.
    """
    cov = cov_matrix.values
    port_var = float(weights @ cov @ weights)
    if port_var <= 0:
        return pd.Series(np.zeros_like(weights), index=cov_matrix.columns)
    marginal = cov @ weights
    contribution = weights * marginal / port_var
    return pd.Series(contribution, index=cov_matrix.columns, name="risk_contribution")
