"""Hypothetical stress scenarios (category D).

These are illustrative one-off shocks, NOT forecasts and NOT exact historical
replays. Directions are motivated by well-documented episodes (2008 credit
crisis, 2022 inflation shock); magnitudes are round numbers chosen by us.
Private-market shocks are shown as *reported* (smoothed) marks, which typically
lag and understate public-market drawdowns.
"""
from __future__ import annotations

import pandas as pd

from .mandate import ILLIQUID

SCENARIOS = pd.DataFrame({
    "Credit crisis (2008-type)": {
        "US Treasuries 7-10y": 0.15, "TIPS": -0.03, "US IG Corporates": -0.06, "US High Yield": -0.25,
        "US Large Cap": -0.37, "EAFE Equity": -0.42, "EM Equity": -0.50, "US REITs": -0.38,
        "Commodities": -0.35, "Gold": 0.05, "Private Equity": -0.25, "Hedge Funds": -0.18},
    "Inflation shock (2022-type)": {
        "US Treasuries 7-10y": -0.14, "TIPS": -0.10, "US IG Corporates": -0.16, "US High Yield": -0.11,
        "US Large Cap": -0.19, "EAFE Equity": -0.15, "EM Equity": -0.20, "US REITs": -0.25,
        "Commodities": 0.18, "Gold": 0.00, "Private Equity": -0.08, "Hedge Funds": -0.04},
    "Stagflation": {
        "US Treasuries 7-10y": -0.08, "TIPS": 0.03, "US IG Corporates": -0.09, "US High Yield": -0.12,
        "US Large Cap": -0.18, "EAFE Equity": -0.18, "EM Equity": -0.22, "US REITs": -0.15,
        "Commodities": 0.20, "Gold": 0.15, "Private Equity": -0.12, "Hedge Funds": -0.03},
    "AI capex bust": {
        "US Treasuries 7-10y": 0.08, "TIPS": 0.03, "US IG Corporates": 0.02, "US High Yield": -0.08,
        "US Large Cap": -0.30, "EAFE Equity": -0.18, "EM Equity": -0.25, "US REITs": -0.12,
        "Commodities": -0.15, "Gold": 0.08, "Private Equity": -0.20, "Hedge Funds": -0.06},
    "Private markets repricing": {
        "US Treasuries 7-10y": 0.00, "TIPS": 0.00, "US IG Corporates": -0.02, "US High Yield": -0.06,
        "US Large Cap": -0.05, "EAFE Equity": -0.05, "EM Equity": -0.05, "US REITs": -0.15,
        "Commodities": 0.00, "Gold": 0.02, "Private Equity": -0.30, "Hedge Funds": -0.08},
})


def stress_pnl(weights: pd.DataFrame, scenarios: pd.DataFrame = SCENARIOS) -> pd.DataFrame:
    """Portfolio return under each scenario. weights: assets x portfolios."""
    w = weights.reindex(scenarios.index).fillna(0)
    return scenarios.T @ w


def illiquid_share_after(weights: pd.Series, shock: pd.Series) -> float:
    """Denominator effect: weight of illiquid assets after the shock, before rebalancing."""
    after = weights * (1 + shock.reindex(weights.index).fillna(0))
    return float(after[ILLIQUID].sum() / after.sum())


def stress_contributions(w: pd.Series, scenario: str, scenarios: pd.DataFrame = SCENARIOS) -> pd.Series:
    return (w.reindex(scenarios.index).fillna(0) * scenarios[scenario]).sort_values()
