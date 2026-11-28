"""Client mandate: investable universe, policy benchmark and investment constraints.

Everything in this module is a *modelling choice* (category C in our
assumption framework), not a market fact. It is kept in one place so the
mandate can be read, challenged and changed without touching the optimizers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Short label -> exact LTCMA 2027 asset-class name
UNIVERSE: dict[str, str] = {
    "US Treasuries 7-10y": "U.S. Intermediate Treasuries",
    "TIPS": "TIPS",
    "US IG Corporates": "U.S. Inv Grade Corporate Bonds",
    "US High Yield": "U.S. High Yield Bonds",
    "US Large Cap": "U.S. Large Cap",
    "EAFE Equity": "EAFE Equity",
    "EM Equity": "Emerging Markets Equity",
    "US REITs": "U.S. REITs",
    "Commodities": "Commodities",
    "Gold": "Gold",
    "Private Equity": "Private Equity",
    "Hedge Funds": "Diversified Hedge Funds",
}
ASSETS = list(UNIVERSE)
RISK_FREE_NAME = "U.S. Cash"
INFLATION_NAME = "U.S. Inflation"

GROUPS: dict[str, list[str]] = {
    "Fixed income": ["US Treasuries 7-10y", "TIPS", "US IG Corporates", "US High Yield"],
    "Equity": ["US Large Cap", "EAFE Equity", "EM Equity"],
    "Real assets": ["US REITs", "Commodities", "Gold"],
    "Alternatives": ["Private Equity", "Hedge Funds"],
}
ILLIQUID = ["Private Equity", "Hedge Funds"]

# Policy benchmark: a 60/40 portfolio expressed inside the universe.
# Equity split roughly follows MSCI ACWI regional weights (US / developed ex-US / EM);
# the bond sleeve stands in for the Bloomberg US Aggregate.
BENCHMARK = pd.Series(
    {"US Large Cap": 0.38, "EAFE Equity": 0.14, "EM Equity": 0.08,
     "US Treasuries 7-10y": 0.25, "US IG Corporates": 0.15}
).reindex(ASSETS, fill_value=0.0)

# Portfolio the foundation holds today (starting point for turnover control).
CURRENT = pd.Series(
    {"US Large Cap": 0.30, "EAFE Equity": 0.12, "EM Equity": 0.08,
     "US Treasuries 7-10y": 0.25, "US IG Corporates": 0.10, "US High Yield": 0.05,
     "US REITs": 0.05, "Private Equity": 0.05}
).reindex(ASSETS, fill_value=0.0)


@dataclass
class Mandate:
    """Investment policy of the (fictional) client."""

    name: str = "Fondation Lémanique pour la Recherche Médicale"
    base_currency: str = "USD"
    aum_musd: float = 400.0
    horizon_years: str = "10-15"
    spending_rate: float = 0.04          # annual payout
    max_volatility: float = 0.11         # risk tolerance set by the board
    max_weight: float = 0.35             # any single asset class
    min_fixed_income: float = 0.25       # liquidity / payout coverage
    max_equity: float = 0.55
    em_share_of_equity: float = 1 / 3    # EM <= 1/3 of total equity
    max_illiquid: float = 0.20           # PE + hedge funds
    max_private_equity: float = 0.12
    max_commodities: float = 0.075
    max_real_assets: float = 0.20
    long_only: bool = True
    assets: list[str] = field(default_factory=lambda: list(ASSETS))

    def return_objective(self, inflation: float) -> float:
        """Nominal compound return needed to pay out and keep real value."""
        return (1 + self.spending_rate) * (1 + inflation) - 1

    # ------------------------------------------------------------------ #
    # Constraints in the course's matrix form  S x <= T  (and 1'x = 1)
    # ------------------------------------------------------------------ #
    def linear_constraints(self) -> tuple[pd.DataFrame, pd.Series]:
        """Return (S, T) such that the mandate is S x <= T, plus labels.

        Bounds are included so the whole policy is visible in one matrix,
        exactly like the Sx <= T stacking of LN 1 / LN 3.
        """
        a = self.assets
        idx = {k: i for i, k in enumerate(a)}
        rows, rhs, labels = [], [], []

        def add(coefs: dict[str, float], t: float, label: str):
            r = np.zeros(len(a))
            for k, v in coefs.items():
                r[idx[k]] = v
            rows.append(r); rhs.append(t); labels.append(label)

        for k in a:
            add({k: 1.0}, self.max_weight, f"{k} <= {self.max_weight:.0%}")
            if self.long_only:
                add({k: -1.0}, 0.0, f"{k} >= 0")
        add({k: -1.0 for k in GROUPS["Fixed income"]}, -self.min_fixed_income,
            f"Fixed income >= {self.min_fixed_income:.0%}")
        add({k: 1.0 for k in GROUPS["Equity"]}, self.max_equity,
            f"Equity <= {self.max_equity:.0%}")
        # x_EM <= s * (x_US + x_EAFE + x_EM)  <=>  -s x_US - s x_EAFE + (1-s) x_EM <= 0
        s = self.em_share_of_equity
        add({"US Large Cap": -s, "EAFE Equity": -s, "EM Equity": 1 - s}, 0.0,
            "EM <= 1/3 of equity")
        add({k: 1.0 for k in ILLIQUID}, self.max_illiquid,
            f"Illiquid alternatives <= {self.max_illiquid:.0%}")
        add({"Private Equity": 1.0}, self.max_private_equity,
            f"Private equity <= {self.max_private_equity:.0%}")
        add({"Commodities": 1.0}, self.max_commodities,
            f"Commodities <= {self.max_commodities:.1%}")
        add({k: 1.0 for k in GROUPS["Real assets"]}, self.max_real_assets,
            f"Real assets <= {self.max_real_assets:.0%}")
        S = pd.DataFrame(rows, index=labels, columns=a)
        T = pd.Series(rhs, index=labels, name="T")
        return S, T

    def check(self, w: pd.Series, tol: float = 1e-6) -> pd.DataFrame:
        """Evaluate every constraint for a weight vector (for audit display)."""
        S, T = self.linear_constraints()
        lhs = S.values @ w.reindex(self.assets).fillna(0).values
        out = pd.DataFrame({"value": lhs, "limit": T.values}, index=S.index)
        out["ok"] = out["value"] <= out["limit"] + tol
        budget = float(w.sum())
        out.loc["Fully invested (sum = 100%)"] = [budget, 1.0, abs(budget - 1) < 1e-4]
        return out


def group_weights(w: pd.Series) -> pd.Series:
    return pd.Series({g: float(w.reindex(m).sum()) for g, m in GROUPS.items()})
