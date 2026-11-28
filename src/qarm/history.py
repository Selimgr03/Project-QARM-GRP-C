"""Historical data: ETF proxies and a walk-forward backtest.

The historical sample is a *different object* from the LTCMA: it measures what
liquid proxies did over one specific period (category C choices: tickers,
dates, frequency). It is used to challenge the forward-looking inputs, not to
replace them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .assumptions import DATA_DIR, historical_cma
from .mandate import ASSETS, Mandate

PROXIES = {
    "US Treasuries 7-10y": "IEF", "TIPS": "TIP", "US IG Corporates": "LQD",
    "US High Yield": "HYG", "US Large Cap": "SPY", "EAFE Equity": "EFA",
    "EM Equity": "EEM", "US REITs": "VNQ", "Commodities": "DBC", "Gold": "GLD",
    "Private Equity": "PSP",   # listed private equity: a liquid, imperfect proxy
    "Hedge Funds": "QAI",      # hedge-fund replication ETF: imperfect proxy
}
CASH_PROXY = "BIL"
HISTORY_FILE = DATA_DIR / "history_monthly.csv"


def load_history(path: Path = HISTORY_FILE) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


def walk_forward(returns: pd.DataFrame, strategy, mandate: Mandate, lookback: int = 60,
                 rebalance_every: int = 12, rf_col: str = "Cash") -> tuple[pd.Series, pd.DataFrame]:
    """Out-of-sample backtest: estimate on the trailing window, hold, rebalance.

    Weights drift between rebalancing dates. Returns (monthly portfolio returns,
    weights at each rebalancing date).
    """
    r = returns[ASSETS].dropna()
    rf = returns[rf_col].reindex(r.index).fillna(0) if rf_col in returns else pd.Series(0.0, index=r.index)
    port, wlog = [], {}
    w = None
    for t in range(lookback, len(r)):
        if (t - lookback) % rebalance_every == 0:
            window = r.iloc[t - lookback:t]
            cma = historical_cma(window, rf=float(rf.iloc[t - lookback:t].mean() * 12))
            w = strategy(cma, mandate).reindex(ASSETS).fillna(0)
            wlog[r.index[t]] = w
        ret = float(w @ r.iloc[t])
        port.append(ret)
        w = w * (1 + r.iloc[t]) / (1 + ret)
    return pd.Series(port, index=r.index[lookback:]), pd.DataFrame(wlog).T


def performance(ret: pd.Series, rf: pd.Series | None = None) -> dict:
    rf = pd.Series(0.0, index=ret.index) if rf is None else rf.reindex(ret.index).fillna(0)
    ex = ret - rf
    wealth = (1 + ret).cumprod()
    dd = wealth / wealth.cummax() - 1
    years = len(ret) / 12
    return {
        "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
        "Volatility": ret.std() * np.sqrt(12),
        "Sharpe": ex.mean() / ret.std() * np.sqrt(12),
        "Max drawdown": dd.min(),
        "Worst 12m": ret.rolling(12).apply(lambda x: (1 + x).prod() - 1).min(),
    }
