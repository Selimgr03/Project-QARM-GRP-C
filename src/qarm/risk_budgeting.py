"""Risk budgeting and diversification measures (LN 5-6)."""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.stats import norm

from .assumptions import CMA
from .mandate import Mandate


# --------------------------------------------------------------------------- #
# Risk contributions (Euler allocation, LN 5)
# --------------------------------------------------------------------------- #
def risk_contributions(w: pd.Series, cma: CMA) -> pd.DataFrame:
    """Marginal, absolute and relative volatility risk contributions.

    MR_i = (Σx)_i / σ(x),  RC_i = x_i MR_i,  RC*_i = RC_i / σ(x);  Σ RC_i = σ(x).
    """
    x = w.reindex(cma.assets).fillna(0).values
    s = cma.cov.values
    sx = s @ x
    vol = np.sqrt(x @ sx)
    mr = sx / vol
    rc = x * mr
    return pd.DataFrame({"Weight": x, "Marginal risk": mr, "Risk contribution": rc,
                         "Risk contribution (%)": rc / vol}, index=cma.assets)


def gaussian_var_es(w: pd.Series, cma: CMA, alpha: float = 0.99,
                    horizon_years: float = 1.0) -> dict:
    """Gaussian VaR / ES of the loss L = -R and their Euler contributions (LN 6)."""
    x = w.reindex(cma.assets).fillna(0).values
    s = cma.cov.values * horizon_years
    mu = cma.mu.values * horizon_years
    vol = np.sqrt(x @ s @ x)
    z = norm.ppf(alpha)
    k_es = norm.pdf(z) / (1 - alpha)
    var = -x @ mu + z * vol
    es = -x @ mu + k_es * vol
    rc_var = x * (-mu + z * (s @ x) / vol)
    rc_es = x * (-mu + k_es * (s @ x) / vol)
    return {"VaR": float(var), "ES": float(es),
            "contrib": pd.DataFrame({"VaR contribution": rc_var, "ES contribution": rc_es},
                                    index=cma.assets)}


# --------------------------------------------------------------------------- #
# Risk budgeting portfolios
# --------------------------------------------------------------------------- #
def risk_budgeting(cma: CMA, budgets: pd.Series | None = None,
                   mandate: Mandate | None = None) -> pd.Series:
    """Risk budgeting portfolio via the convex log-barrier program.

        y* = argmin 1/2 y'Σy - Σ b_i ln y_i ,  y > 0 ;   x = y / 1'y

    Its first-order condition gives y_i (Σy)_i = b_i, i.e. risk contributions
    proportional to the budgets (Maillard, Roncalli & Teiletche, 2010).
    If a mandate is passed, its constraints are imposed in homogeneous form
    (S y <= T 1'y). Then exact budgets are generally no longer attainable and the
    result is the constrained risk-budgeting portfolio (Richard & Roncalli, 2019).
    """
    n = len(cma.assets)
    b = np.full(n, 1 / n) if budgets is None else budgets.reindex(cma.assets).values
    b = b / b.sum()
    s = cma.cov.values
    s = (s + s.T) / 2
    y = cp.Variable(n, pos=True)
    cons = []
    if mandate is not None:
        S, T = mandate.linear_constraints()
        # y > 0 is already enforced by the log barrier: drop the 'x_i >= 0' rows
        keep = ~S.index.str.endswith(">= 0")
        cons.append(S.values[keep] @ y <= T.values[keep] * cp.sum(y))
    active = b > 0
    obj = 0.5 * cp.quad_form(y, cp.psd_wrap(s)) - b[active] @ cp.log(y[active])
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"risk budgeting: {prob.status}")
    x = np.maximum(y.value, 0)
    return pd.Series(x / x.sum(), index=cma.assets)


def erc(cma: CMA, mandate: Mandate | None = None) -> pd.Series:
    return risk_budgeting(cma, None, mandate)


def equal_weight(cma: CMA) -> pd.Series:
    return pd.Series(1 / len(cma.assets), index=cma.assets)


def most_diversified(cma: CMA, mandate: Mandate | None = None) -> pd.Series:
    """Maximum diversification ratio portfolio (Choueifaty & Coignard, 2008).

    Max DR = x'σ / sqrt(x'Σx) is homogeneous of degree 0, so we solve
    min y'Σy s.t. σ'y = 1, y >= 0 (+ homogeneous mandate constraints), x = y/1'y.
    """
    n = len(cma.assets)
    s = cma.cov.values
    y = cp.Variable(n, nonneg=True)
    cons = [cma.vol.values @ y == 1]
    if mandate is not None:
        S, T = mandate.linear_constraints()
        cons.append(S.values @ y <= T.values * cp.sum(y))
    cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap((s + s.T) / 2))), cons).solve(solver=cp.CLARABEL)
    x = np.maximum(y.value, 0)
    return pd.Series(x / x.sum(), index=cma.assets)


# --------------------------------------------------------------------------- #
# Diversification / concentration measures (LN 6)
# --------------------------------------------------------------------------- #
def herfindahl(p: np.ndarray, normalized: bool = True) -> float:
    p = np.asarray(p, float); p = p / p.sum(); n = len(p)
    h = float((p ** 2).sum())
    return (n * h - 1) / (n - 1) if normalized else h


def gini(p: np.ndarray) -> float:
    """Gini index from the Lorenz curve: 0 = equal, -> 1 = fully concentrated."""
    p = np.sort(np.asarray(p, float) / np.sum(p))
    n = len(p)
    lorenz = np.cumsum(p)
    # area under Lorenz curve with the trapezoid rule on the grid i/n
    b_area = (np.concatenate([[0], lorenz[:-1]]) + lorenz).sum() / (2 * n)
    return float((0.5 - b_area) / (0.5 - 1 / (2 * n))) if n > 1 else 0.0


def shannon_diversity(p: np.ndarray) -> float:
    """exp(entropy): effective number of positions (n for uniform, 1 for one asset)."""
    p = np.asarray(p, float); p = p[p > 1e-12] / p[p > 1e-12].sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def diversification_ratio(w: pd.Series, cma: CMA) -> float:
    x = w.reindex(cma.assets).fillna(0).values
    return float(x @ cma.vol.values / np.sqrt(x @ cma.cov.values @ x))


def diversification_report(w: pd.Series, cma: CMA) -> pd.Series:
    rc = risk_contributions(w, cma)["Risk contribution (%)"].clip(lower=0).values
    x = w.reindex(cma.assets).fillna(0).clip(lower=0).values
    return pd.Series({
        "Diversification ratio": diversification_ratio(w, cma),
        "Effective number of assets (weights)": shannon_diversity(x),
        "Effective number of assets (risk)": shannon_diversity(rc),
        "Herfindahl* (weights)": herfindahl(x),
        "Herfindahl* (risk)": herfindahl(rc),
        "Gini (weights)": gini(x),
        "Gini (risk)": gini(rc),
    })


GROWTH = ["US High Yield", "US Large Cap", "EAFE Equity", "EM Equity", "US REITs", "Private Equity"]


def tilted_budgets(assets: list[str], theta: float) -> pd.Series:
    """Blend equal risk budgets (θ=0) with budgets on growth assets only (θ=1)."""
    eq = pd.Series(1 / len(assets), index=assets)
    gr = pd.Series([1.0 if a in GROWTH else 0.0 for a in assets], index=assets)
    gr = gr / gr.sum()
    b = (1 - theta) * eq + theta * gr
    return b / b.sum()


def risk_budget_to_vol(cma: CMA, target_vol: float, mandate: Mandate | None = None,
                       tol: float = 1e-4) -> tuple[pd.Series, pd.Series, float]:
    """Find the growth tilt θ whose risk-budgeting portfolio has volatility = target.

    Unlevered ERC usually runs far below a foundation's risk budget, which is why
    industry risk parity uses leverage (Asness, Frazzini & Pedersen, 2012). The
    mandate forbids leverage, so we tilt the risk budgets towards growth assets
    instead. Returns (weights, budgets, theta). If even θ=1 cannot reach the
    target, the θ=1 portfolio is returned.
    """
    def vol_at(t):
        w = risk_budgeting(cma, tilted_budgets(cma.assets, t), mandate)
        x = w.values
        return float(np.sqrt(x @ cma.cov.values @ x)), w

    lo, hi = 0.0, 0.999
    v_hi, w_hi = vol_at(hi)
    if v_hi <= target_vol:
        return w_hi, tilted_budgets(cma.assets, hi), hi
    v_lo, w_lo = vol_at(lo)
    if v_lo >= target_vol:
        return w_lo, tilted_budgets(cma.assets, lo), lo
    for _ in range(40):
        mid = (lo + hi) / 2
        v, w = vol_at(mid)
        if abs(v - target_vol) < tol:
            break
        lo, hi = (mid, hi) if v < target_vol else (lo, mid)
    return w, tilted_budgets(cma.assets, mid), mid
