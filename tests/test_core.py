"""Numerical checks of the course results the code relies on."""
import numpy as np
import pandas as pd
import pytest

from qarm.assumptions import ltcma_cma, nearest_psd, scenario_set
from qarm.black_litterman import bl_cma, implied_returns
from qarm.estimators import ledoit_wolf_constant_corr
from qarm.mandate import BENCHMARK, CURRENT, Mandate
from qarm.optimization import (Options, beta, efficient_frontier, gamma_portfolio,
                               max_return_at_vol, max_sharpe, min_variance, portfolio_vol,
                               stats, tracking_error, turnover)
from qarm.risk_budgeting import (equal_weight, erc, gini, herfindahl, risk_budgeting,
                                 risk_contributions, shannon_diversity)


@pytest.fixture(scope="module")
def cma():
    return ltcma_cma()


@pytest.fixture(scope="module")
def mandate():
    return Mandate()


def test_ltcma_inputs(cma):
    assert len(cma.assets) == 12
    assert np.allclose(np.diag(cma.corr), 1)
    assert np.linalg.eigvalsh(cma.cov.values).min() > 0
    # spot checks against the printed table (p. 68)
    assert cma.mu["US Large Cap"] == pytest.approx(0.0895)
    assert cma.vol["Private Equity"] == pytest.approx(0.2031)
    assert cma.corr.loc["US Large Cap", "US High Yield"] == pytest.approx(0.74, abs=0.01)
    assert cma.rf == pytest.approx(0.032)


def test_nearest_psd_repairs():
    c = pd.DataFrame([[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]])
    fixed = nearest_psd(c)
    assert np.linalg.eigvalsh(fixed.values).min() > -1e-10
    assert np.allclose(np.diag(fixed), 1)


def test_mandate_respected(cma, mandate):
    for w in [max_return_at_vol(cma, 0.10, mandate), max_sharpe(cma, mandate),
              min_variance(cma, mandate), erc(cma, mandate)]:
        assert mandate.check(w)["ok"].all()


def test_sigma_problem_hits_target(cma, mandate):
    w = max_return_at_vol(cma, 0.10, mandate)
    assert portfolio_vol(w, cma) == pytest.approx(0.10, abs=1e-4)


def test_unconstrained_gmv_closed_form(cma, mandate):
    """x_gmv = Σ^-1 1 / 1'Σ^-1 1 (LN 1)."""
    w = min_variance(cma, mandate, Options(constrained=False))
    inv = np.linalg.solve(cma.cov.values, np.ones(12))
    assert np.allclose(w.values, inv / inv.sum(), atol=1e-5)


def test_unconstrained_tangency_closed_form(cma, mandate):
    """x* ∝ Σ^-1 (μ - r1)  (LN 1)."""
    w = max_sharpe(cma, mandate, Options(constrained=False))
    t = np.linalg.solve(cma.cov.values, cma.mu.values - cma.rf)
    assert np.allclose(w.values, t / t.sum(), atol=1e-5)


def test_frontier_monotone(cma, mandate):
    f = efficient_frontier(cma, mandate, n_points=12)
    mus = f.values @ cma.mu.values
    assert np.all(np.diff(mus) >= -1e-6)


def test_tracking_error_and_beta(cma):
    assert tracking_error(BENCHMARK, BENCHMARK, cma) == 0
    assert beta(BENCHMARK, BENCHMARK, cma) == pytest.approx(1)
    # beta of a portfolio = weighted average of asset betas (LN 2)
    asset_betas = np.array([beta(pd.Series(np.eye(12)[i], index=cma.assets), BENCHMARK, cma)
                            for i in range(12)])
    assert beta(CURRENT, BENCHMARK, cma) == pytest.approx(CURRENT.values @ asset_betas)


def test_turnover_constraint(cma, mandate):
    w = max_return_at_vol(cma, 0.10, mandate, Options(x0=CURRENT, max_turnover=0.15))
    assert turnover(w, CURRENT) <= 0.15 + 1e-5


def test_erc_equal_contributions(cma):
    rc = risk_contributions(erc(cma), cma)["Risk contribution (%)"]
    assert np.allclose(rc, 1 / 12, atol=1e-4)
    assert rc.sum() == pytest.approx(1)


def test_risk_budgets_respected(cma):
    b = pd.Series(np.linspace(1, 3, 12), index=cma.assets); b /= b.sum()
    rc = risk_contributions(risk_budgeting(cma, b), cma)["Risk contribution (%)"]
    assert np.allclose(rc, b, atol=1e-4)


def test_erc_between_mv_and_ew(cma, mandate):
    """σ(x_mv) <= σ(x_erc) <= σ(x_ew)  (LN 5)."""
    mv = min_variance(cma, mandate, Options(constrained=False, long_only_if_unconstrained=True))
    assert portfolio_vol(mv, cma) <= portfolio_vol(erc(cma), cma) <= portfolio_vol(equal_weight(cma), cma)


def test_concentration_indices():
    assert herfindahl(np.ones(5)) == pytest.approx(0)
    assert herfindahl(np.array([1, 0, 0, 0.])) == pytest.approx(1)
    assert gini(np.ones(5)) == pytest.approx(0)
    assert shannon_diversity(np.ones(7)) == pytest.approx(7)


def test_black_litterman_limits(cma, mandate):
    sr = stats(BENCHMARK, cma)["Sharpe ratio"]
    prior, phi = implied_returns(cma, BENCHMARK, sr)
    # reverse optimization recovers the benchmark (unconstrained γ-problem, γ = 1/φ)
    w = gamma_portfolio(cma.__class__(**{**cma.__dict__, "mu": prior}), 1 / phi, mandate,
                        Options(constrained=False))
    assert np.allclose(w.values, BENCHMARK.values, atol=1e-4)
    # τ -> 0: posterior = prior ; τ large: posterior -> views
    post0, _ = bl_cma(cma, BENCHMARK, sr, 1e-9)
    assert np.allclose(post0.mu, prior, atol=1e-6)
    postinf, _ = bl_cma(cma, BENCHMARK, sr, 1e4)
    assert np.allclose(postinf.mu, cma.mu, atol=1e-4)


def test_ledoit_wolf_shrinks_less_with_more_data(cma):
    rng = np.random.default_rng(0)
    d = []
    for t in (36, 360):
        r = pd.DataFrame(rng.multivariate_normal(cma.mu / 12, cma.cov / 12, t))
        d.append(ledoit_wolf_constant_corr(r)[1])
    assert 0 <= d[1] < d[0] <= 1


def test_scenarios_valid(cma):
    for c in scenario_set(cma).values():
        assert np.linalg.eigvalsh(c.cov.values).min() > 0
def test_research_table_parses():
    from pathlib import Path
    d = pd.read_csv(Path(__file__).resolve().parents[1] / "research" / "assumptions.csv")
    assert d.shape[1] == 11 and d["category"].isin(list("ABCD")).all()


def test_optimizers_curse_hits_optimizer_not_risk_budgeting(cma, mandate):
    from qarm.optimization import max_return_at_vol
    from qarm.risk_budgeting import risk_budget_to_vol
    from qarm.robustness import optimizers_curse
    s = {"mv": lambda c, m: max_return_at_vol(c, 0.10, m),
         "rb": lambda c, m: risk_budget_to_vol(c, 0.10, m)[0]}
    r = optimizers_curse(s, cma, mandate, 0.065, n_sims=15)
    assert r.loc["mv", "Curse (promised - delivered)"] > 0.002
    assert abs(r.loc["rb", "Curse (promised - delivered)"]) < 0.002
