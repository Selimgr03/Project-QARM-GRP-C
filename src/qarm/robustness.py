"""Robustness of allocations to the capital market assumptions.

Three tests, each answering a question a sceptical client would ask:

1. `perturbation_test`  - If the return forecasts are off by their plausible
   error, how much does each method's allocation move?  (stability)
2. `cross_evaluation`   - If we build the portfolio with input set A but the
   world behaves like input set B, how does it do?  (model risk)
3. `return_tornado`     - Which single return assumption moves the
   recommended portfolio the most?  (key-assumption ranking)
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .assumptions import CMA
from .black_litterman import CONFIDENCE_SE, VIEW_CONFIDENCE
from .mandate import Mandate
from .optimization import InfeasibleError, stats, turnover
from .strategies import Strategy


def forecast_se(cma: CMA, confidence: pd.Series = VIEW_CONFIDENCE) -> pd.Series:
    return confidence.reindex(cma.assets).map(CONFIDENCE_SE)


def perturbation_test(strategies: dict[str, Strategy], cma: CMA, mandate: Mandate,
                      n_sims: int = 50, se: pd.Series | None = None, mode: str = "forecast",
                      n_obs: int = 120, seed: int = 0) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Re-optimize under perturbed inputs.

    mode="forecast": μ ~ N(μ_base, diag(se²)), Σ unchanged. se defaults to the
        forecast standard errors implied by our confidence ratings.
    mode="sampling": μ and Σ re-estimated from `n_obs` monthly draws of
        N(μ, Σ), i.e. the estimation error of a purely historical approach.
        This also moves the risk-based methods, which ignore μ.
    Returns a summary table and the simulated weights per strategy.
    """
    from .resampling import sample_cma

    se = forecast_se(cma) if se is None else se
    rng = np.random.default_rng(seed)
    if mode == "forecast":
        draws = [replace(cma, mu=cma.mu + rng.normal(0, 1, len(cma.mu)) * se.values)
                 for _ in range(n_sims)]
    else:
        draws = [sample_cma(cma, n_obs, rng) for _ in range(n_sims)]
    rows, all_w = {}, {}
    for name, fn in strategies.items():
        base = fn(cma, mandate)
        ws = []
        for c in draws:
            try:
                ws.append(fn(c, mandate))
            except (InfeasibleError, RuntimeError):
                continue
        W = pd.DataFrame(ws)
        all_w[name] = W
        to = W.apply(lambda w: turnover(w, base), axis=1)
        rows[name] = {
            "Avg. turnover vs base": to.mean(),
            "95th pct turnover": to.quantile(0.95),
            "Avg. weight std (pp)": W.std().mean() * 100,
            "Max weight std (pp)": W.std().max() * 100,
        }
    return pd.DataFrame(rows).T, all_w


def cross_evaluation(strategies: dict[str, Strategy], scenarios: dict[str, CMA],
                     build_on: CMA, mandate: Mandate, metric: str = "Sharpe ratio",
                     objective: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build every portfolio on `build_on`, then evaluate it under every scenario.

    Returns (metric table strategies x scenarios, weights). If `objective` is
    given, a second metric 'shortfall vs objective' can be derived by callers.
    """
    weights = {name: fn(build_on, mandate) for name, fn in strategies.items()}
    table = pd.DataFrame({sc: {n: stats(w, c)[metric] for n, w in weights.items()}
                          for sc, c in scenarios.items()})
    return table, pd.DataFrame(weights)


def reoptimization_drift(strategy: Strategy, scenarios: dict[str, CMA], base: CMA,
                         mandate: Mandate) -> pd.DataFrame:
    """Weights re-optimized under each scenario, and turnover vs the base solution."""
    w0 = strategy(base, mandate)
    out = {"Base": w0}
    for name, c in scenarios.items():
        try:
            out[name] = strategy(c, mandate)
        except (InfeasibleError, RuntimeError):
            continue
    W = pd.DataFrame(out)
    W.loc["Turnover vs base"] = [turnover(W[c].drop("Turnover vs base", errors="ignore"), w0)
                                 for c in W.columns]
    return W


def return_tornado(strategy: Strategy, cma: CMA, mandate: Mandate, bump: float = 0.01) -> pd.Series:
    """Turnover of the allocation when one asset's expected return moves ±bump."""
    base = strategy(cma, mandate)
    res = {}
    for a in cma.assets:
        moves = []
        for s in (+bump, -bump):
            mu = cma.mu.copy(); mu[a] += s
            try:
                moves.append(turnover(strategy(replace(cma, mu=mu), mandate), base))
            except (InfeasibleError, RuntimeError):
                moves.append(np.nan)
        res[a] = np.nanmax(moves)
    return pd.Series(res).sort_values(ascending=False)


def optimizers_curse(strategies: dict[str, Strategy], cma: CMA, mandate: Mandate,
                     objective: float, n_sims: int = 50, se: pd.Series | None = None,
                     seed: int = 1) -> pd.DataFrame:
    """Promised vs delivered return when forecasts are noisy.

    Treat the base μ as our best guess of the truth. In each draw:
        truth    = μ + e1,   forecast = truth + e2,   e1, e2 ~ N(0, se²)
    Each strategy is built on the forecast and evaluated on the truth.
    An optimizer systematically loads on assets whose forecast error is positive,
    so its *promised* return overstates the *delivered* one (Smith & Winkler, 2006,
    "The optimizer's curse"; Michaud, 1989). Methods that ignore μ cannot suffer it.
    """
    se = forecast_se(cma) if se is None else se
    rng = np.random.default_rng(seed)
    rows = {k: {"promised": [], "delivered": []} for k in strategies}
    for _ in range(n_sims):
        truth = cma.mu + rng.normal(0, 1, len(se)) * se.values
        fc = truth + rng.normal(0, 1, len(se)) * se.values
        c_fc, c_tr = replace(cma, mu=fc), replace(cma, mu=truth)
        for k, fn in strategies.items():
            try:
                w = fn(c_fc, mandate)
            except (InfeasibleError, RuntimeError):
                continue
            g = "Expected return (geom. ≈ μ - σ²/2)"
            rows[k]["promised"].append(stats(w, c_fc)[g])
            rows[k]["delivered"].append(stats(w, c_tr)[g])
    out = {}
    for k, r in rows.items():
        p, d = np.array(r["promised"]), np.array(r["delivered"])
        out[k] = {"Promised (on forecast)": p.mean(), "Delivered (on truth)": d.mean(),
                  "Curse (promised - delivered)": (p - d).mean(),
                  "P(delivered < objective)": (d < objective).mean()}
    return pd.DataFrame(out).T
