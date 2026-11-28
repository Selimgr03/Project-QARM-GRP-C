"""The candidate allocations compared in the app, built from one CMA.

Keeping every strategy behind one function makes the robustness tests fair:
each method sees exactly the same inputs and the same mandate.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from .assumptions import CMA
from .black_litterman import bl_portfolio, calibrate_tau
from .mandate import BENCHMARK, Mandate
from .optimization import Options, max_return_at_vol, max_sharpe, stats
from .resampling import resampled_at_vol
from .risk_budgeting import erc, risk_budget_to_vol

Strategy = Callable[[CMA, Mandate], pd.Series]


def make_strategies(target_vol: float = 0.10, bl_te: float = 0.03,
                    resample_sims: int = 100, fast: bool = False,
                    opts: Options = Options()) -> dict[str, Strategy]:
    """`opts` (turnover / costs vs the current portfolio) applies to the
    mean-variance family. Risk-based methods ignore it (no turnover term)."""
    sims = 30 if fast else resample_sims

    def mvo(c, m):
        return max_return_at_vol(c, target_vol, m, opts)

    def msr(c, m):
        return max_sharpe(c, m)

    def rb(c, m):
        return risk_budget_to_vol(c, target_vol, m)[0]

    def erc_c(c, m):
        return erc(c, m)

    def bl(c, m):
        sr = stats(BENCHMARK, c)["Sharpe ratio"]
        tau = calibrate_tau(c, BENCHMARK, sr, m, bl_te)
        post = bl_portfolio(c, BENCHMARK, sr, tau, m)[1]
        return max_return_at_vol(post, target_vol, m, opts)

    def res(c, m):
        return resampled_at_vol(c, target_vol, m, opts, n_sims=sims)

    def bench(c, m):
        return BENCHMARK.reindex(c.assets).fillna(0)

    return {
        "Mean-variance @ target vol": mvo,
        "Max Sharpe (constrained)": msr,
        "Resampled MV @ target vol": res,
        "Black-Litterman @ target vol": bl,
        "Risk budgeting @ target vol": rb,
        "ERC (constrained)": erc_c,
        "60/40 benchmark": bench,
    }


# Which strategies use expected returns at all (for the sensitivity narrative)
USES_MU = {"Mean-variance @ target vol": True, "Max Sharpe (constrained)": True,
           "Resampled MV @ target vol": True, "Black-Litterman @ target vol": True,
           "Risk budgeting @ target vol": False, "ERC (constrained)": False,
           "60/40 benchmark": False}
