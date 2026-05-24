"""
Visual theme constants for the dashboard.
Centralizing colors and Plotly layout templates keeps charts consistent.
"""
from __future__ import annotations

# Institutional-style palette: muted backgrounds, single accent for positive,
# warm red for negative/risk, neutral grays for everything else.
COLORS = {
    "bg": "#0E1117",
    "panel": "#161B22",
    "grid": "#21262D",
    "text": "#E6EDF3",
    "muted": "#8B949E",
    "accent": "#00D4AA",      # teal — positive / portfolio
    "accent_dim": "#0A8F75",
    "danger": "#F85149",      # red — drawdowns, VaR
    "warn": "#D29922",        # amber — benchmark
    "info": "#58A6FF",        # blue — secondary series
    "purple": "#A371F7",
}

# Qualitative palette for multi-asset charts (allocation, correlation, etc.)
ASSET_PALETTE = [
    "#00D4AA", "#58A6FF", "#A371F7", "#D29922", "#F85149",
    "#3FB950", "#FF7B72", "#79C0FF", "#D2A8FF", "#FFA657",
    "#56D364", "#FF9492", "#A5D6FF", "#E2C5FF", "#FFC680",
]


def plotly_layout(title: str | None = None, height: int = 420, **overrides) -> dict:
    """
    Standard Plotly layout for dark theme.
    Pass overrides as kwargs (e.g. showlegend=False).
    """
    layout = dict(
        title=dict(text=title, font=dict(size=15, color=COLORS["text"]), x=0.01) if title else None,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"], family="Inter, system-ui, sans-serif", size=12),
        height=height,
        margin=dict(l=50, r=30, t=50 if title else 30, b=45),
        xaxis=dict(
            gridcolor=COLORS["grid"],
            zerolinecolor=COLORS["grid"],
            linecolor=COLORS["grid"],
            tickfont=dict(color=COLORS["muted"]),
        ),
        yaxis=dict(
            gridcolor=COLORS["grid"],
            zerolinecolor=COLORS["grid"],
            linecolor=COLORS["grid"],
            tickfont=dict(color=COLORS["muted"]),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["text"], size=11),
            orientation="h",
            yanchor="bottom", y=1.02, xanchor="right", x=1,
        ),
        hoverlabel=dict(bgcolor=COLORS["panel"], font=dict(color=COLORS["text"], size=12)),
    )
    layout.update(overrides)
    return layout
