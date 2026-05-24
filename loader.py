"""
Data loading layer.

All price/return access goes through here. The cache decorator means we hit
yfinance once per (tickers, dates) tuple per session — critical for keeping
the UI snappy on rerun.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

TRADING_DAYS = 252  # convention used throughout the codebase


class DataLoadError(Exception):
    """Raised when ticker data cannot be fetched or is unusable."""


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices(
    tickers: tuple[str, ...],
    start: date,
    end: date,
) -> pd.DataFrame:
    """
    Download adjusted close prices for the given tickers.

    Returns a DataFrame indexed by date, columns = tickers (in input order).
    Tickers that yfinance couldn't resolve are dropped silently — the caller
    should compare returned columns against the input list to warn the user.

    Args:
        tickers: tuple of ticker symbols (tuple so it's hashable for cache).
        start:   first date (inclusive).
        end:     last date (inclusive).

    Raises:
        DataLoadError: if no tickers returned any data.
    """
    if not tickers:
        raise DataLoadError("No tickers provided.")

    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,        # 'Close' is already adjusted for splits/dividends
        progress=False,
        group_by="column",
        threads=True,
    )

    if raw is None or raw.empty:
        raise DataLoadError("yfinance returned no data. Check tickers and date range.")

    # Single-ticker requests return a flat DataFrame; multi-ticker returns MultiIndex.
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]

    # Drop columns that are entirely NaN (bad ticker symbols)
    prices = prices.dropna(axis=1, how="all")
    if prices.empty:
        raise DataLoadError("No valid price data for any of the requested tickers.")

    # Forward-fill short gaps (1–2 day holidays/halts), then drop leading NaNs.
    prices = prices.ffill(limit=3).dropna(how="any")

    # Reorder columns to match requested order (only those that survived)
    ordered = [t for t in tickers if t in prices.columns]
    return prices[ordered]


def compute_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    """
    Convert prices to returns.

    method='simple'  -> P_t / P_{t-1} - 1     (use for portfolio aggregation)
    method='log'     -> ln(P_t / P_{t-1})     (use for compounding / volatility models)

    Portfolio returns r_p = w^T r make sense in *simple* return space.
    """
    if method == "simple":
        returns = prices.pct_change().dropna()
    elif method == "log":
        returns = np.log(prices / prices.shift(1)).dropna()
    else:
        raise ValueError(f"Unknown return method: {method!r}")
    return returns


def cumulative_returns(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Growth of $1 — (1 + r).cumprod(). Works on Series or DataFrame."""
    return (1.0 + returns).cumprod()


def validate_tickers(tickers: Sequence[str], requested: Sequence[str]) -> list[str]:
    """Return a list of requested tickers that were NOT successfully loaded."""
    loaded = set(tickers)
    return [t for t in requested if t not in loaded]
