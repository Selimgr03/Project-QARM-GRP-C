"""Covariance estimation (LN 3): sample covariance and Ledoit-Wolf shrinkage."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ledoit_wolf_constant_corr(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Ledoit & Wolf (2004) shrinkage towards the constant-correlation target.

    Sigma_hat = delta * F + (1 - delta) * S, where F keeps the sample variances and
    sets every correlation to the average sample correlation (LN 3, slide 10).
    The optimal delta minimizes the expected Frobenius loss; this is the
    estimator of "Honey, I Shrunk the Sample Covariance Matrix",
    Journal of Portfolio Management 30(4), 2004.

    Returns (shrunk covariance, delta). Uses the 1/T sample covariance as in the paper
    (checked against PyPortfolioOpt with the same normalization: identical delta).
    """
    x = returns.dropna().values
    t, n = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / t
    var = np.diag(s)
    sd = np.sqrt(var)
    corr = s / np.outer(sd, sd)
    rbar = (corr.sum() - n) / (n * (n - 1))
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, var)

    # pi: asymptotic variances of sample covariances
    y = x ** 2
    pi_mat = y.T @ y / t - s ** 2
    pi_hat = pi_mat.sum()

    # rho: asymptotic covariances between target and sample entries
    term1 = (x ** 3).T @ x / t          # E[x_i^3 x_j]
    term2 = var[:, None] * s            # s_ii s_ij
    theta = term1 - term2               # theta_{ii,ij}
    np.fill_diagonal(theta, 0.0)
    rho_off = rbar * ((np.outer(1 / sd, sd)) * theta).sum()
    rho_hat = np.diag(pi_mat).sum() + rho_off

    gamma_hat = np.linalg.norm(f - s, "fro") ** 2
    kappa = (pi_hat - rho_hat) / gamma_hat
    delta = float(max(0.0, min(1.0, kappa / t)))
    shrunk = delta * f + (1 - delta) * s
    cols = returns.columns
    return pd.DataFrame(shrunk, index=cols, columns=cols), delta


def annualize(mu_m: pd.Series, cov_m: pd.DataFrame, periods: int = 12):
    return mu_m * periods, cov_m * periods
