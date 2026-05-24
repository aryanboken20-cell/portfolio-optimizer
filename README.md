# Portfolio Optimization Dashboard

> A lightweight, institutional-style portfolio analytics platform built with Streamlit. Implements Modern Portfolio Theory, multi-method risk analytics, and crisis stress testing in a clean dark-mode UI.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.32+-FF4B4B.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## Features

### Optimization Engine
- **Markowitz mean-variance optimization** via SLSQP (sequential least squares)
- **Maximum Sharpe ratio** (tangency) portfolio
- **Minimum variance** portfolio
- **Full efficient frontier** sweep over target returns
- **Monte Carlo** simulation of 1k–50k random portfolios (vectorized with `einsum`)
- **Ledoit-Wolf shrinkage** covariance estimator alongside the sample estimator
- Optional **short-selling** constraint toggle

### Risk Analytics
- **Value at Risk** via three independent methods:
  - Historical (empirical quantile)
  - Parametric (Gaussian closed-form)
  - Cornish-Fisher (skew/kurtosis-adjusted)
- **Conditional VaR** (Expected Shortfall) — Basel III compliant
- **Multi-horizon** scaling (1, 5, 10, 20 days)
- **Risk contribution decomposition** — capital weight vs marginal risk
- **Maximum drawdown** with full drawdown series
- **Rolling volatility** and rolling Sharpe ratio

### Performance Metrics
| Metric | Description |
|---|---|
| Annualized Return | Compounded annual growth |
| Annualized Volatility | √252 × daily std |
| Sharpe Ratio | Excess return / total volatility |
| Sortino Ratio | Excess return / downside volatility |
| Calmar Ratio | Annual return / |max drawdown| |
| Beta / Alpha | CAPM regression vs benchmark |
| Tracking Error | Annualized std of active returns |
| Information Ratio | Active return / tracking error |

### Crisis Stress Testing
7 historical scenarios calibrated to actual S&P 500 drawdowns:
- 2008 Financial Crisis · COVID-19 Crash · Dot-Com Bust · Black Monday 1987 · 2022 Bear · 2015–16 China Slowdown · 2010 Flash Crash

Portfolio P&L estimated as `Σ wᵢ × βᵢ × market_shock`.

### Rebalancing Simulation
Monthly / quarterly / annual rebalancing vs buy-and-hold equity curves, with drift tracking between rebalance dates.

### Export
CSV downloads for weights, efficient frontier coordinates, and the full metrics report.

---

## Quick Start

### Local development

```bash
git clone https://github.com/<your-username>/portfolio-optimizer.git
cd portfolio-optimizer
python -m venv venv
source venv/bin/activate                  # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Deploy to Streamlit Community Cloud

1. Push the repository to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account.
3. Click **New app**, pick this repository, set:
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** 3.10 or 3.11
4. Click **Deploy**. First build takes ~3 minutes.

No secrets or environment variables required — yfinance is anonymous.

---

## Project Structure

```
portfolio-optimizer/
├── app.py                      # Streamlit UI / page orchestration (entry point)
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml             # Dark theme
├── data/
│   ├── __init__.py
│   └── loader.py               # yfinance with @st.cache_data
├── utils/
│   ├── __init__.py
│   ├── metrics.py              # Sharpe, Sortino, beta, alpha, drawdown
│   ├── optimizer.py            # SLSQP optimization + efficient frontier
│   ├── risk.py                 # VaR, CVaR, stress scenarios
│   └── simulation.py           # Monte Carlo + rebalancing
├── visuals/
│   ├── __init__.py
│   ├── charts.py               # Plotly chart factories
│   └── theme.py                # Colors + layout templates
└── assets/
    └── style.css               # Metric cards, sidebar polish
```

---

## Design Notes

**Why SLSQP over Monte Carlo for finding the optimum?**
With N assets the efficient frontier is an (N−1)-dimensional surface. Random sampling has vanishing probability of hitting the true optimum as N grows. SLSQP converges analytically in milliseconds. Monte Carlo is retained purely to *visualize* the feasible cloud, which is a useful intuition for non-quant audiences.

**Why log returns sometimes and simple returns elsewhere?**
Portfolio aggregation (`r_p = wᵀr`) is only correct in *simple-return* space. Volatility models and compounding work cleanly in *log-return* space. The codebase uses simple returns by default and is explicit when log returns are needed.

**Why Ledoit-Wolf shrinkage?**
The sample covariance matrix has `N(N+1)/2` parameters estimated from `T × N` data points. With many assets and few samples it's wildly noisy, and optimization amplifies that noise (Michaud's "error maximization" problem). Ledoit-Wolf shrinks toward a structured target (constant correlation) with an analytically-optimal shrinkage intensity.

**Why three VaR methods?**
- Historical is non-parametric but bounded by the worst observed move.
- Parametric is closed-form but assumes Gaussian — fat tails violate this.
- Cornish-Fisher adjusts the Gaussian quantile for sample skew and excess kurtosis; closer to reality without abandoning the parametric framework.

---

## Testing Checklist

- [ ] App boots without errors on a clean install
- [ ] Default tickers (AAPL, MSFT, NVDA, GOOGL, AMZN, JPM, XOM, JNJ) load successfully
- [ ] Bad ticker (e.g. `XXXXX`) is rejected with a warning, not a crash
- [ ] Date range with < 30 days gracefully errors
- [ ] Efficient frontier curves left-to-right (vol increasing → return increasing)
- [ ] Max Sharpe portfolio sits on the frontier and on the capital market line
- [ ] Weights sum to 1.0 (within float tolerance)
- [ ] Short-selling toggle changes the weight bounds visibly
- [ ] Correlation matrix diagonal is 1.0
- [ ] VaR values are negative; CVaR ≤ VaR
- [ ] Stress test scenarios all show losses for a long-only equity portfolio
- [ ] CSV downloads contain expected columns
- [ ] Dark theme is applied to all charts and the page background

---

## Roadmap — ML/AI Extensions

The current build is classical MPT. Natural next steps:

1. **Black-Litterman model** — incorporate subjective views with confidence-weighted Bayesian updating instead of relying purely on noisy historical means.
2. **Hierarchical Risk Parity (HRP)** — replace mean-variance with the López de Prado hierarchical clustering approach, which avoids matrix inversion and produces more stable out-of-sample weights.
3. **GARCH-based covariance** — replace rolling sample covariance with a DCC-GARCH model for time-varying conditional covariances.
4. **Factor models** — Fama-French 5-factor regression to decompose returns into market, size, value, profitability, investment factors.
5. **Reinforcement learning rebalancer** — train a PPO agent on historical episodes to learn dynamic rebalancing policies under transaction costs.
6. **LSTM return forecasting** — replace mean-of-history with a sequence model that conditions on recent dynamics; feed into the optimizer.
7. **LLM news sentiment overlay** — Claude / OpenAI API on company filings + headlines, mapped to a sentiment score that adjusts the prior on expected returns.
8. **Walk-forward backtesting framework** — evaluate strategies on rolling out-of-sample windows with proper survivorship-bias-free universes.

---

## License

MIT
