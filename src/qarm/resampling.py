"""Resampled efficiency (Michaud) - LN 3.

Step 1  draw T observations from N(μ, Σ) and re-estimate (μ̂, Σ̂)
Step 2  compute the efficient portfolios under (μ̂, Σ̂)
Step 3  repeat
Step 4  average the weights portfolio by portfolio (rank association)

`n_obs` controls how much estimation error we inject: it is the length of the
history (in months) the inputs are assumed to be estimated from.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .assumptions import CMA
from .mandate import Mandate
from .optimization import (InfeasibleError, Options, efficient_frontier,
                           max_return_at_vol, min_variance)


def sample_cma(cma: CMA, n_obs: int, rng: np.random.Generator, periods: int = 12) -> CMA:
    r = rng.multivariate_normal(cma.mu.values / periods, cma.cov.values / periods, size=n_obs)
    mu = r.mean(axis=0) * periods
    cov = np.cov(r, rowvar=False) * periods
    vol = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vol, vol)
    idx = cma.mu.index
    return replace(cma, mu=pd.Series(mu, index=idx), vol=pd.Series(vol, index=idx),
                   corr=pd.DataFrame(corr, index=idx, columns=idx))


def resampled_frontier(cma: CMA, mandate: Mandate, opts: Options = Options(),
                       n_sims: int = 100, n_obs: int = 120, n_points: int = 15,
                       seed: int = 42) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Average of simulated frontiers, matched by rank along each frontier."""
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_sims):
        f = efficient_frontier(sample_cma(cma, n_obs, rng), mandate, opts, n_points=n_points)
        if len(f) == n_points:
            sims.append(f)
    avg = sum(sims) / len(sims)
    return avg, sims


def resampled_at_vol(cma: CMA, target_vol: float, mandate: Mandate, opts: Options = Options(),
                     n_sims: int = 200, n_obs: int = 120, seed: int = 7) -> pd.Series:
    """Average of σ-problem solutions across resampled inputs (falls back to min variance)."""
    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(n_sims):
        s = sample_cma(cma, n_obs, rng)
        try:
            acc.append(max_return_at_vol(s, target_vol, mandate, opts))
        except InfeasibleError:
            acc.append(min_variance(s, mandate, opts))
    w = pd.concat(acc, axis=1).mean(axis=1)
    return w / w.sum()
