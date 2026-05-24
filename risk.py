"""
Risk metrics: VaR, CVaR, stress testing.

Three VaR methods because each has tradeoffs you'll be asked about:
  1. Historical:    no distributional assumption, but bounded by the worst
                    observed scenario.
  2. Parametric:    Gaussian assumption, closed-form, but underestimates tails.
  3. Cornish-Fisher: parametric with skew/kurtosis adjustments — best of both
                    worlds when sample is moderate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from data.loader import TRADING_DAYS


# ---------------------------------------------------------------------------
# Value at Risk
# ---------------------------------------------------------------------------

def historical_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """
    Historical VaR at confidence level (1 - alpha).
    Returns a NEGATIVE number representing the loss threshold.
    e.g. alpha=0.05 -> 95% VaR -> "5% of days are worse than this loss".
    """
    if len(returns) == 0:
        return float("nan")
    return float(np.quantile(returns, alpha))


def parametric_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """Gaussian VaR: mu + sigma * Φ^-1(alpha)."""
    mu = returns.mean()
    sigma = returns.std()
    return float(mu + sigma * stats.norm.ppf(alpha))


def cornish_fisher_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """
    Modified VaR using Cornish-Fisher expansion to adjust the normal quantile
    for sample skew and excess kurtosis. Better tail behavior than parametric.
    """
    mu = returns.mean()
    sigma = returns.std()
    s = stats.skew(returns)
    k = stats.kurtosis(returns)  # excess kurtosis (Fisher definition)
    z = stats.norm.ppf(alpha)

    z_cf = (
        z
        + (z ** 2 - 1) * s / 6
        + (z ** 3 - 3 * z) * k / 24
        - (2 * z ** 3 - 5 * z) * (s ** 2) / 36
    )
    return float(mu + sigma * z_cf)


def conditional_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """
    CVaR / Expected Shortfall: average loss in the worst alpha of cases.
    Coherent risk measure (unlike VaR) — sub-additive, so diversification
    always reduces it. Preferred by Basel III for capital calculations.
    """
    if len(returns) == 0:
        return float("nan")
    threshold = np.quantile(returns, alpha)
    tail = returns[returns <= threshold]
    if len(tail) == 0:
        return float(threshold)
    return float(tail.mean())


@dataclass
class VaRReport:
    """All VaR/CVaR figures at a given confidence level."""
    confidence: float
    historical_var: float
    parametric_var: float
    cornish_fisher_var: float
    cvar: float
    horizon_days: int = 1

    def scale_to_horizon(self, days: int) -> "VaRReport":
        """sqrt(t) scaling. Strictly only valid for iid Gaussian returns,
        but standard practice for short horizons."""
        scale = np.sqrt(days)
        return VaRReport(
            confidence=self.confidence,
            historical_var=self.historical_var * scale,
            parametric_var=self.parametric_var * scale,
            cornish_fisher_var=self.cornish_fisher_var * scale,
            cvar=self.cvar * scale,
            horizon_days=days,
        )


def var_report(returns: pd.Series, alpha: float = 0.05, horizon_days: int = 1) -> VaRReport:
    """Compute all three VaR variants + CVaR in one shot."""
    base = VaRReport(
        confidence=1 - alpha,
        historical_var=historical_var(returns, alpha),
        parametric_var=parametric_var(returns, alpha),
        cornish_fisher_var=cornish_fisher_var(returns, alpha),
        cvar=conditional_var(returns, alpha),
    )
    return base.scale_to_horizon(horizon_days) if horizon_days != 1 else base


# ---------------------------------------------------------------------------
# Stress testing
# ---------------------------------------------------------------------------

# Historical shocks calibrated to actual S&P 500 moves during those events.
HISTORICAL_SCENARIOS: dict[str, float] = {
    "2008 Financial Crisis (Sep–Oct 2008)": -0.30,
    "COVID-19 Crash (Mar 2020)":             -0.34,
    "Dot-Com Bust (2000–2002 peak loss)":    -0.49,
    "Black Monday (Oct 1987)":               -0.22,
    "2022 Bear Market":                      -0.25,
    "2015–16 China Slowdown":                -0.13,
    "Flash Crash (May 2010, intraday)":      -0.09,
}


def stress_test(
    weights: np.ndarray,
    asset_betas: pd.Series,
    scenarios: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Apply a market shock under each scenario and propagate it through asset
    betas to estimate the portfolio P&L.

    portfolio_shock = Σ w_i * β_i * market_shock

    Args:
        weights:     portfolio weights, ordered like asset_betas.index.
        asset_betas: each asset's beta to the benchmark (market).
        scenarios:   dict of scenario_name -> market shock (decimal). Defaults
                     to the curated historical scenarios above.
    """
    if scenarios is None:
        scenarios = HISTORICAL_SCENARIOS

    weighted_beta = float(np.dot(weights, asset_betas.values))
    rows = []
    for name, shock in scenarios.items():
        rows.append({
            "scenario": name,
            "market_shock": shock,
            "portfolio_pnl": weighted_beta * shock,
        })
    return pd.DataFrame(rows).sort_values("portfolio_pnl")


def asset_betas(returns: pd.DataFrame, benchmark_returns: pd.Series) -> pd.Series:
    """Compute beta of each column in `returns` against `benchmark_returns`."""
    aligned = returns.join(benchmark_returns.rename("__bench__"), how="inner").dropna()
    bench = aligned["__bench__"]
    var_b = bench.var()
    if var_b == 0:
        return pd.Series(np.nan, index=returns.columns)
    betas = {col: aligned[col].cov(bench) / var_b for col in returns.columns}
    return pd.Series(betas, name="beta")
