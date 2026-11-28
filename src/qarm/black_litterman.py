"""Black-Litterman model (LN 4).

Our use of the model: the *prior* is the return vector implied by the client's
policy benchmark (reverse optimization), and the J.P. Morgan LTCMA forecasts enter
as *views* whose uncertainty Ω comes from our own assessment of how well each
forecast is supported by independent evidence (research/assumption_validation.md).
LTCMA numbers are therefore treated as noisy opinions, not as truth.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .assumptions import CMA
from .mandate import Mandate
from .optimization import Options, gamma_portfolio, tracking_error

# Standard error (annual, return units) we attach to a 10-15y forecast,
# by confidence level from the validation table.
CONFIDENCE_SE = {"High": 0.005, "Moderate": 0.010, "Low": 0.020}

VIEW_CONFIDENCE = pd.Series({
    "US Treasuries 7-10y": "High",      # starting yield explains most of 10y bond return
    "TIPS": "High",
    "US IG Corporates": "Moderate",     # yield minus expected default/downgrade losses
    "US High Yield": "Moderate",
    "US Large Cap": "Moderate",         # building blocks well grounded, margin/valuation path is judgment
    "EAFE Equity": "Moderate",
    "EM Equity": "Low",                 # FX and valuation assumptions dominate
    "US REITs": "Moderate",
    "Commodities": "Low",               # weak theoretical anchor for long-run return
    "Gold": "Low",                      # no cash flows, no valuation anchor
    "Private Equity": "Low",            # median-manager estimate, smoothing, fees, dispersion
    "Hedge Funds": "Low",               # manager selection, survivorship in indices
})


def implied_returns(cma: CMA, x0: pd.Series, sharpe: float) -> tuple[pd.Series, float]:
    """Reverse optimization (LN 4, slides 4-7).

    π̃ = SR(x0) Σx0 / sqrt(x0'Σx0),  μ̃ = r + π̃,  φ = SR / σ(x0) = 1/γ.
    """
    x = x0.reindex(cma.assets).fillna(0).values
    s = cma.cov.values
    vol = np.sqrt(x @ s @ x)
    pi = sharpe * (s @ x) / vol
    phi = sharpe / vol
    return pd.Series(cma.rf + pi, index=cma.assets), phi


def absolute_views(views: pd.Series, confidence: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P = I_k (one absolute view per asset), Q = view values, Ω = diag(se²)."""
    k = len(views)
    se = confidence.reindex(views.index).map(CONFIDENCE_SE).values
    return np.eye(k), views.values, np.diag(se ** 2)


def posterior(mu_prior: pd.Series, sigma: pd.DataFrame, P: np.ndarray, Q: np.ndarray,
              Omega: np.ndarray, tau: float) -> tuple[pd.Series, pd.DataFrame]:
    """μ̄ = μ̃ + ΓP'(PΓP' + Ω)^-1 (Q - Pμ̃),  Σ̄ = Γ - ΓP'(PΓP' + Ω)^-1 PΓ,  Γ = τΣ."""
    G = tau * sigma.values
    m = mu_prior.values
    A = P @ G @ P.T + Omega
    K = G @ P.T @ np.linalg.solve(A, np.eye(len(Q)))
    mu_bar = m + K @ (Q - P @ m)
    sig_bar = G - K @ P @ G
    idx = mu_prior.index
    return pd.Series(mu_bar, index=idx), pd.DataFrame(sig_bar, index=idx, columns=idx)


def bl_cma(cma: CMA, x0: pd.Series, sharpe: float, tau: float,
           views: pd.Series | None = None, confidence: pd.Series | None = None) -> tuple[CMA, dict]:
    """CMA whose expected returns are the BL posterior (Σ kept = Σ̂, LN 4 slide 17)."""
    views = cma.mu if views is None else views
    confidence = VIEW_CONFIDENCE if confidence is None else confidence
    mu_prior, phi = implied_returns(cma, x0, sharpe)
    P, Q, Om = absolute_views(views, confidence)
    mu_bar, _ = posterior(mu_prior, cma.cov, P, Q, Om, tau)
    out = replace(cma, mu=mu_bar, name=f"Black-Litterman (τ={tau:.3f})")
    return out, {"prior": mu_prior, "views": views, "posterior": mu_bar, "phi": phi,
                 "gamma": 1 / phi, "omega_se": np.sqrt(np.diag(Om))}


def bl_portfolio(cma: CMA, x0: pd.Series, sharpe: float, tau: float, mandate: Mandate,
                 opts: Options = Options(), **kw) -> tuple[pd.Series, CMA, dict]:
    """γ-problem with posterior returns and the implied γ = 1/φ (LN 4, step 5)."""
    post, info = bl_cma(cma, x0, sharpe, tau, **kw)
    w = gamma_portfolio(post, info["gamma"], mandate, opts)
    return w, post, info


def calibrate_tau(cma: CMA, x0: pd.Series, sharpe: float, mandate: Mandate,
                  target_te: float, opts: Options = Options(), lo: float = 1e-4,
                  hi: float = 2.0, **kw) -> float:
    """Choose τ so that the BL portfolio has the target tracking error vs x0 (LN 4, step 6).

    TE is monotone increasing in τ (more weight on views). Bisection in log τ.
    """
    def te(t):
        w, _, _ = bl_portfolio(cma, x0, sharpe, t, mandate, opts, **kw)
        return tracking_error(w, x0, cma)

    if te(hi) < target_te:
        return hi
    if te(lo) > target_te:
        return lo
    a, b = np.log(lo), np.log(hi)
    for _ in range(40):
        m = (a + b) / 2
        if te(np.exp(m)) < target_te:
            a = m
        else:
            b = m
        if b - a < 1e-3:
            break
    return float(np.exp((a + b) / 2))
