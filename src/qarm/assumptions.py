"""Capital market assumptions: loading, covariance construction and scenarios.

Input sets (see research/assumption_validation.md for the categories):
  * LTCMA 2027 (category B: institutional forward-looking estimate)
  * Historical estimates from ETF proxies (category C: our estimation choices)
  * Stress / alternative scenarios (category D: hypothetical, not forecasts)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .mandate import ASSETS, GROUPS, ILLIQUID, INFLATION_NAME, RISK_FREE_NAME, UNIVERSE

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class CMA:
    """A coherent set of inputs for the optimizers (annual, decimal units)."""

    name: str
    mu: pd.Series          # arithmetic expected returns
    vol: pd.Series
    corr: pd.DataFrame
    rf: float
    inflation: float = 0.024
    source: str = ""

    @property
    def cov(self) -> pd.DataFrame:
        v = self.vol.values
        return pd.DataFrame(self.corr.values * np.outer(v, v),
                            index=self.mu.index, columns=self.mu.index)

    @property
    def assets(self) -> list[str]:
        return list(self.mu.index)


# --------------------------------------------------------------------------- #
# LTCMA
# --------------------------------------------------------------------------- #
def load_ltcma_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = pd.read_csv(DATA_DIR / "ltcma_2027_usd_stats.csv", index_col=0)
    corr = pd.read_csv(DATA_DIR / "ltcma_2027_usd_corr.csv", index_col=0)
    return stats, corr


def nearest_psd(corr: pd.DataFrame, eps: float = 1e-8) -> pd.DataFrame:
    """Clip negative eigenvalues and rescale to unit diagonal.

    Needed because published correlations are rounded to 2 decimals, which can
    make the matrix slightly indefinite. A no-op when the matrix is already PSD.
    """
    c = corr.values
    w, v = np.linalg.eigh(c)
    if w.min() >= eps:
        return corr
    c2 = v @ np.diag(np.clip(w, eps, None)) @ v.T
    d = np.sqrt(np.diag(c2))
    c2 = c2 / np.outer(d, d)
    return pd.DataFrame(c2, index=corr.index, columns=corr.columns)


def ltcma_cma(assets: list[str] | None = None) -> CMA:
    assets = assets or ASSETS
    stats, corr = load_ltcma_tables()
    names = [UNIVERSE[a] for a in assets]
    mu = pd.Series(stats.loc[names, "arithmetic_2027"].values, index=assets)
    vol = pd.Series(stats.loc[names, "volatility"].values, index=assets)
    c = corr.loc[names, names].copy()
    c.index = c.columns = assets
    return CMA(
        name="LTCMA 2027 (J.P. Morgan)",
        mu=mu, vol=vol, corr=nearest_psd(c),
        rf=float(stats.loc[RISK_FREE_NAME, "arithmetic_2027"]),
        inflation=float(stats.loc[INFLATION_NAME, "compound_2027"]),
        source="J.P. Morgan AM, 2027 LTCMA, USD assumptions, pp. 68-69",
    )


def ltcma_compound(assets: list[str] | None = None) -> pd.Series:
    assets = assets or ASSETS
    stats, _ = load_ltcma_tables()
    return pd.Series(stats.loc[[UNIVERSE[a] for a in assets], "compound_2027"].values,
                     index=assets)


# --------------------------------------------------------------------------- #
# Historical
# --------------------------------------------------------------------------- #
def historical_cma(returns: pd.DataFrame, rf: float, inflation: float = 0.024,
                   periods_per_year: int = 12, shrink: bool = True) -> CMA:
    """Annualized sample moments from monthly simple returns.

    The covariance can be shrunk with Ledoit-Wolf (constant correlation target).
    Means are NOT shrunk here: they are the weakest input and are exactly what
    the robustness tab challenges.
    """
    from .estimators import ledoit_wolf_constant_corr

    r = returns[ASSETS].dropna()
    mu = r.mean() * periods_per_year
    cov = ledoit_wolf_constant_corr(r)[0] if shrink else r.cov()
    cov = cov * periods_per_year
    vol = pd.Series(np.sqrt(np.diag(cov)), index=cov.index)
    corr = pd.DataFrame(cov.values / np.outer(vol, vol), index=cov.index, columns=cov.columns)
    label = f"Historical {r.index[0]:%Y-%m} to {r.index[-1]:%Y-%m}" + (" (LW shrunk Σ)" if shrink else "")
    return CMA(name=label, mu=mu, vol=vol, corr=corr, rf=rf, inflation=inflation,
               source="ETF proxies, monthly total returns (yfinance)")


# --------------------------------------------------------------------------- #
# Scenario transforms (category D: hypothetical, not forecasts)
# --------------------------------------------------------------------------- #
def shift_returns(cma: CMA, shifts: dict[str, float], name: str | None = None) -> CMA:
    mu = cma.mu.copy()
    for k, v in shifts.items():
        targets = GROUPS.get(k, [k])
        mu[targets] += v
    return replace(cma, mu=mu, name=name or cma.name + " (shifted μ)")


def scale_vol(cma: CMA, factor: float | dict[str, float], name: str | None = None) -> CMA:
    vol = cma.vol.copy()
    if isinstance(factor, dict):
        for k, f in factor.items():
            vol[GROUPS.get(k, [k])] *= f
    else:
        vol *= factor
    return replace(cma, vol=vol, name=name or cma.name + " (scaled σ)")


def set_cross_correlation(cma: CMA, group_a: list[str], group_b: list[str],
                          value: float | None = None, add: float | None = None,
                          name: str | None = None) -> CMA:
    """Override or shift correlations between two groups, then repair PSD."""
    c = cma.corr.copy()
    for i in group_a:
        for j in group_b:
            if i == j:
                continue
            new = value if value is not None else float(np.clip(c.loc[i, j] + add, -0.99, 0.99))
            c.loc[i, j] = c.loc[j, i] = new
    return replace(cma, corr=nearest_psd(c), name=name or cma.name + " (corr. override)")


def stock_bond_regime(cma: CMA, rho: float = 0.5) -> CMA:
    """Inflation-driven regime: equities and nominal bonds positively correlated."""
    bonds = ["US Treasuries 7-10y", "TIPS", "US IG Corporates"]
    return set_cross_correlation(cma, GROUPS["Equity"] + ["US REITs"], bonds, value=rho,
                                 name=f"Stock-bond correlation = {rho:+.2f}")


def desmooth_alternatives(cma: CMA, vol_mult: float = 1.5, corr_add: float = 0.15) -> CMA:
    """Undo appraisal smoothing in PE / hedge-fund risk estimates.

    Reported private-market and hedge-fund returns are serially correlated
    (Getmansky, Lo & Makarov, 2004), which understates volatility and correlation
    with public equity. The multipliers are illustrative, not estimated.
    """
    out = scale_vol(cma, {k: vol_mult for k in ILLIQUID})
    out = set_cross_correlation(out, ILLIQUID, GROUPS["Equity"] + ["US High Yield", "US REITs"],
                                add=corr_add)
    return replace(out, name=f"De-smoothed alternatives (σ x{vol_mult}, ρ +{corr_add})")


def lower_equity_premium(cma: CMA, cut: float = 0.02) -> CMA:
    """Valuation-based haircut on equity-like returns (CAPE-style view)."""
    return shift_returns(cma, {"Equity": -cut, "Private Equity": -cut},
                         name=f"Equity premium -{cut:.1%}")


def vanguard_adjusted(base: CMA) -> CMA:
    """Replace expected returns with Vanguard VCMM mid-points where available (category B).

    A second institutional forecast with the same as-of date (Sept 30, 2026) but a
    different methodology (statistical factor model + Monte Carlo, vs J.P. Morgan's
    building blocks + qualitative overlay). Not fully independent: both start from
    yields and valuations.

    Equity-like assets Vanguard does not report in its summary (private equity,
    REITs) receive the same haircut as US equities (our choice, category C), so
    the scenario does not mechanically favour the assets left at LTCMA values.
    """
    v = pd.read_csv(DATA_DIR / "vanguard_vcmm_2026q3.csv", index_col=0)
    mu = base.mu.copy()
    ltcma_geo = ltcma_compound(list(mu.index))
    for a, row in v.iterrows():
        if a in mu.index:
            geo = (row.vanguard_low + row.vanguard_high) / 2
            mu[a] = geo + base.vol[a] ** 2 / 2
    us = v.loc["US Large Cap"]
    gap = (us.vanguard_low + us.vanguard_high) / 2 - ltcma_geo["US Large Cap"]
    for a in ("Private Equity", "US REITs"):
        mu[a] += gap
    return replace(base, mu=mu, name="Vanguard VCMM mid-points (Sep 2026)",
                   source="Vanguard VCMM, 30 Sep 2026; LTCMA elsewhere")


def scenario_set(base: CMA) -> dict[str, CMA]:
    """Standard alternative input sets used in the robustness analysis."""
    return {
        base.name: base,
        "Vanguard VCMM returns": vanguard_adjusted(base),
        "Equity premium -2%": lower_equity_premium(base, 0.02),
        "Stock-bond ρ = +0.5": stock_bond_regime(base, 0.5),
        "De-smoothed alternatives": desmooth_alternatives(base),
        "Vol +25%": scale_vol(base, 1.25, name="All volatilities +25%"),
        "Alternatives return -2%": shift_returns(base, {"Alternatives": -0.02},
                                                 name="Alternatives return -2%"),
    }


def ltcma_2026_returns(base: CMA) -> CMA:
    """Previous edition's forecasts (compound 2026 + σ²/2), same Σ.

    Shows how much each method would trade purely because J.P. Morgan revised
    its numbers by one year. The 2026 risk matrix is not in the 2027 report, so the
    2027 volatilities and correlations are kept (approximation).
    """
    stats, _ = load_ltcma_tables()
    geo = pd.Series([stats.loc[UNIVERSE[a], "compound_2026"] for a in base.assets], index=base.assets)
    return replace(base, mu=geo + base.vol ** 2 / 2, name="LTCMA 2026 returns (previous edition)")
