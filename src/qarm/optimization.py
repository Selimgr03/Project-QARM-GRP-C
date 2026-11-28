"""Mean-variance optimization under the mandate (LN 1-3).

All problems are written in the course notation:
  * gamma-problem   min 1/2 x'Σx - γ x'(μ - r1)          (LN 1, LN 3)
  * sigma-problem   max x'μ  s.t. sqrt(x'Σx) <= σ*        (LN 1)
  * benchmarked     min 1/2 (x-b)'Σ(x-b) - γ (x-b)'μ      (LN 2)
  * linear policy constraints  S x <= T,  1'x = 1          (LN 1, LN 3)
  * turnover        x = x0 + Δ+ - Δ-,  1'(Δ+ + Δ-) <= τ+   (LN 3, Scherer 2007)
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from .assumptions import CMA
from .mandate import Mandate


class InfeasibleError(RuntimeError):
    pass


@dataclass
class Options:
    """Implementation options shared by the optimizers."""

    constrained: bool = True            # apply the mandate (else: only 1'x = 1)
    long_only_if_unconstrained: bool = False
    x0: pd.Series | None = None         # current portfolio (turnover / costs)
    max_turnover: float | None = None   # one-way sum |x - x0|
    cost_bps: float = 0.0               # proportional transaction cost per unit traded


def _sigma(cma: CMA) -> np.ndarray:
    s = cma.cov.values
    return (s + s.T) / 2


def _policy(x, y_scale, mandate: Mandate, opts: Options, n: int):
    """Linear constraints S x <= T * scale (scale = 1, or kappa when homogenized)."""
    cons = [cp.sum(x) == y_scale]
    if opts.constrained:
        S, T = mandate.linear_constraints()
        cons.append(S.values @ x <= T.values * y_scale)
    elif opts.long_only_if_unconstrained:
        cons.append(x >= 0)
    return cons


def _trading(x, opts: Options, n: int):
    """Turnover variables. Returns (constraints, traded amount expression)."""
    if opts.x0 is None or (opts.max_turnover is None and opts.cost_bps == 0):
        return [], 0
    x0 = opts.x0.values
    dp, dm = cp.Variable(n, nonneg=True), cp.Variable(n, nonneg=True)
    cons = [x == x0 + dp - dm]
    traded = cp.sum(dp + dm)
    if opts.max_turnover is not None:
        cons.append(traded <= opts.max_turnover)
    return cons, traded


def _solve(prob: cp.Problem, what: str):
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        prob.solve()
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise InfeasibleError(f"{what}: solver status '{prob.status}'")


def _clean(x: np.ndarray, assets) -> pd.Series:
    w = pd.Series(np.where(np.abs(x) < 1e-7, 0.0, x), index=assets)
    return w / w.sum()


# --------------------------------------------------------------------------- #
def gamma_portfolio(cma: CMA, gamma: float, mandate: Mandate, opts: Options = Options(),
                    benchmark: pd.Series | None = None) -> pd.Series:
    """γ-problem. With a benchmark b it is the tracking-error problem of LN 2."""
    n = len(cma.assets)
    x = cp.Variable(n)
    sig, ex = _sigma(cma), cma.mu.values - cma.rf
    b = np.zeros(n) if benchmark is None else benchmark.reindex(cma.assets).values
    tc, traded = _trading(x, opts, n)
    obj = 0.5 * cp.quad_form(x - b, cp.psd_wrap(sig)) - gamma * ((x - b) @ ex - opts.cost_bps / 1e4 * traded)
    _solve(cp.Problem(cp.Minimize(obj), _policy(x, 1, mandate, opts, n) + tc), "gamma-problem")
    return _clean(x.value, cma.assets)


def min_variance(cma: CMA, mandate: Mandate, opts: Options = Options()) -> pd.Series:
    return gamma_portfolio(cma, 0.0, mandate, opts)


def max_return_at_vol(cma: CMA, target_vol: float, mandate: Mandate,
                      opts: Options = Options()) -> pd.Series:
    """σ-problem: highest expected return with volatility <= target."""
    n = len(cma.assets)
    x = cp.Variable(n)
    sig = _sigma(cma)
    tc, traded = _trading(x, opts, n)
    cons = _policy(x, 1, mandate, opts, n) + tc + [cp.quad_form(x, cp.psd_wrap(sig)) <= target_vol ** 2]
    _solve(cp.Problem(cp.Maximize(x @ cma.mu.values - opts.cost_bps / 1e4 * traded), cons),
           f"max return at σ={target_vol:.1%}")
    return _clean(x.value, cma.assets)


def max_sharpe(cma: CMA, mandate: Mandate, opts: Options = Options()) -> pd.Series:
    """Tangency portfolio under linear constraints (Charnes-Cooper homogenization).

    With y = κx:  min y'Σy  s.t. (μ - r)'y = 1, S y <= T κ, 1'y = κ, κ >= 0.
    Exact for any linear policy; turnover limits are not homogeneous and are ignored here.
    """
    n = len(cma.assets)
    y, k = cp.Variable(n), cp.Variable(nonneg=True)
    cons = _policy(y, k, mandate, opts, n) + [(cma.mu.values - cma.rf) @ y == 1]
    _solve(cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(_sigma(cma)))), cons), "max Sharpe")
    return _clean(y.value / k.value, cma.assets)


def efficient_frontier(cma: CMA, mandate: Mandate, opts: Options = Options(),
                       n_points: int = 30, max_vol: float | None = None) -> pd.DataFrame:
    """Frontier traced by the σ-problem on a volatility grid. Rows = portfolios."""
    w_min = min_variance(cma, mandate, opts)
    v_min = portfolio_vol(w_min, cma)
    if max_vol is None:
        # highest-return feasible portfolio bounds the grid
        n = len(cma.assets)
        x = cp.Variable(n)
        tc, _ = _trading(x, opts, n)
        cons = _policy(x, 1, mandate, opts, n) + tc
        if not opts.constrained and not opts.long_only_if_unconstrained:
            max_vol = 0.30  # unconstrained frontier is unbounded: cap the plot
        else:
            _solve(cp.Problem(cp.Maximize(x @ cma.mu.values), cons), "max return")
            max_vol = portfolio_vol(_clean(x.value, cma.assets), cma)
    rows = []
    for v in np.linspace(v_min, max_vol, n_points):
        try:
            w = w_min if v <= v_min + 1e-9 else max_return_at_vol(cma, v, mandate, opts)
        except InfeasibleError:
            continue
        rows.append(w)
    return pd.DataFrame(rows).reset_index(drop=True)


def benchmark_frontier(cma: CMA, benchmark: pd.Series, mandate: Mandate,
                       opts: Options = Options(), gammas=None) -> pd.DataFrame:
    """Efficient frontier in (TE volatility, expected excess return) space (LN 2)."""
    gammas = np.geomspace(1e-3, 2.0, 30) if gammas is None else gammas
    rows = [gamma_portfolio(cma, g, mandate, opts, benchmark) for g in gammas]
    return pd.DataFrame(rows).reset_index(drop=True)


def max_information_ratio(cma: CMA, benchmark: pd.Series, mandate: Mandate,
                          opts: Options = Options()) -> pd.Series:
    """Tangency portfolio w.r.t. the benchmark: highest IR on the constrained frontier."""
    front = benchmark_frontier(cma, benchmark, mandate, opts, np.geomspace(1e-3, 3.0, 60))
    irs = [information_ratio(w, benchmark, cma) for _, w in front.iterrows()]
    return front.iloc[int(np.nanargmax(irs))]


# --------------------------------------------------------------------------- #
# Portfolio statistics
# --------------------------------------------------------------------------- #
def portfolio_vol(w: pd.Series, cma: CMA) -> float:
    x = w.reindex(cma.assets).fillna(0).values
    return float(np.sqrt(x @ _sigma(cma) @ x))


def tracking_error(w: pd.Series, b: pd.Series, cma: CMA) -> float:
    d = (w.reindex(cma.assets).fillna(0) - b.reindex(cma.assets).fillna(0)).values
    return float(np.sqrt(max(d @ _sigma(cma) @ d, 0.0)))


def information_ratio(w: pd.Series, b: pd.Series, cma: CMA) -> float:
    te = tracking_error(w, b, cma)
    if te < 1e-8:
        return np.nan
    d = w.reindex(cma.assets).fillna(0) - b.reindex(cma.assets).fillna(0)
    return float(d @ cma.mu / te)


def beta(w: pd.Series, b: pd.Series, cma: CMA) -> float:
    """β(w | b) = w'Σb / b'Σb  (LN 2, covariance method)."""
    s = _sigma(cma)
    x, y = w.reindex(cma.assets).fillna(0).values, b.reindex(cma.assets).fillna(0).values
    return float(x @ s @ y / (y @ s @ y))


def stats(w: pd.Series, cma: CMA, benchmark: pd.Series | None = None) -> dict:
    mu = float(w.reindex(cma.assets).fillna(0) @ cma.mu)
    vol = portfolio_vol(w, cma)
    out = {
        "Expected return (arith.)": mu,
        "Expected return (geom. ≈ μ - σ²/2)": mu - vol ** 2 / 2,
        "Volatility": vol,
        "Sharpe ratio": (mu - cma.rf) / vol if vol > 0 else np.nan,
        "Real return (geom.)": (1 + mu - vol ** 2 / 2) / (1 + cma.inflation) - 1,
    }
    if benchmark is not None:
        out["Tracking error"] = tracking_error(w, benchmark, cma)
        out["Information ratio"] = information_ratio(w, benchmark, cma)
        out["Beta vs benchmark"] = beta(w, benchmark, cma)
    return out


def turnover(w: pd.Series, x0: pd.Series) -> float:
    return float((w - x0.reindex(w.index).fillna(0)).abs().sum())
