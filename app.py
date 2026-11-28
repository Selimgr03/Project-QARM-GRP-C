"""Streamlit app: strategic allocation for the Fondation Lémanique (QARM II project).

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qarm import assumptions as A  # noqa: E402
from qarm.black_litterman import (CONFIDENCE_SE, VIEW_CONFIDENCE, bl_cma,  # noqa: E402
                                  calibrate_tau)
from qarm.history import PROXIES, load_history, performance, walk_forward  # noqa: E402
from qarm.mandate import (ASSETS, BENCHMARK, CURRENT, GROUPS,  # noqa: E402
                          Mandate, group_weights)
from qarm.optimization import (Options, efficient_frontier, max_sharpe,  # noqa: E402
                               portfolio_vol, stats, tracking_error, turnover)
from qarm.resampling import resampled_frontier  # noqa: E402
from qarm.risk_budgeting import (diversification_report, gaussian_var_es,  # noqa: E402
                                 risk_contributions)
from qarm.robustness import (cross_evaluation, optimizers_curse,  # noqa: E402
                             perturbation_test, return_tornado)
from qarm.strategies import USES_MU, make_strategies  # noqa: E402
from qarm.stress import SCENARIOS, illiquid_share_after, stress_pnl  # noqa: E402

st.set_page_config(page_title="Fondation Lémanique · Strategic allocation", layout="wide",
                   page_icon="🏔️")

# --------------------------------------------------------------------------- #
# Visual system: a dark navy control panel on the side, white rounded cards
# on a light background for everything else. Only chrome lives here: colours
# that mean something (which asset is which, which strategy is which) are
# defined further down and untouched by this.
# --------------------------------------------------------------------------- #
INK = "#141B33"
SLATE = "#64708A"
PAPER = "#F2F4F9"
CARD = "#FFFFFF"
BORDER = "#E6E9F2"
SIDEBAR_BG = "#0F1B38"
SIDEBAR_CARD = "#182747"
SIDEBAR_LINE = "#263A63"
SIDEBAR_TEXT = "#C9D0E6"
SIDEBAR_MUTED = "#8793B3"
ACCENT = "#2F6FED"
TEAL = "#17A398"
GOLD = "#D99A3D"
PLUM = "#8F6BB0"
SHADOW = "0 1px 2px rgba(20,27,51,.05), 0 6px 18px rgba(20,27,51,.06)"
FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
GROUP_COLOR = {"Fixed income": TEAL, "Equity": ACCENT, "Real assets": GOLD, "Alternatives": PLUM}

st.markdown(f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT_SANS}; }}
.stApp {{ background: {PAPER}; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1260px; }}
h1, h2, h3 {{ color: {INK}; font-weight: 700; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.18rem; margin-top: 0.2rem; }}
h3 {{ font-size: 1.0rem; }}
[data-testid="stCaptionContainer"] {{ color: {SLATE}; }}

.qarm-eyebrow {{
  font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: {SLATE}; font-weight: 700; margin-bottom: 0.25rem;
}}
.qarm-title {{ font-size: 1.95rem; font-weight: 700; color: {INK}; margin: 0 0 1rem 0; }}
.qarm-chip-row {{ display: flex; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 1.4rem; }}
.qarm-chip {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 0.55rem 1.05rem;
  box-shadow: {SHADOW}; min-width: 112px;
}}
.qarm-chip-label {{ font-size: 0.63rem; letter-spacing: 0.07em; text-transform: uppercase; color: {SLATE}; }}
.qarm-chip-value {{ font-size: 1.05rem; font-weight: 700; color: {INK}; font-variant-numeric: tabular-nums; }}

/* Pill-style tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 5px;
  gap: 0.2rem; box-shadow: {SHADOW}; width: fit-content;
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
  height: auto; border-radius: 10px; padding: 0.5rem 1.05rem; color: {SLATE}; font-weight: 600;
  font-size: 0.86rem;
}}
[data-testid="stTabs"] [aria-selected="true"] {{ background: {ACCENT}; color: #FFFFFF; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ display: none; }}
[data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none; }}

/* Cards: every bordered container becomes a soft, shadowed panel */
[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: {BORDER} !important; border-radius: 16px !important; box-shadow: {SHADOW};
  background: {CARD};
}}
div[data-testid="stVerticalBlockBorderWrapper"] > div {{ border-radius: 16px; }}

/* Metrics -> small stat cards, with native +/- deltas doing the work */
[data-testid="stMetric"] {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; box-shadow: {SHADOW};
  padding: 0.85rem 1rem 0.7rem 1rem;
}}
[data-testid="stMetricLabel"] {{ color: {SLATE}; font-size: 0.67rem; letter-spacing: 0.06em; text-transform: uppercase; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-size: 1.4rem; font-variant-numeric: tabular-nums; }}

[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 12px; overflow: hidden; }}
hr {{ border-color: {BORDER}; margin: 1.2rem 0; }}

/* Sidebar: the dark control panel */
[data-testid="stSidebar"] {{ background-color: {SIDEBAR_BG} !important; }}
[data-testid="stSidebar"] * {{ color: {SIDEBAR_TEXT}; }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: #FFFFFF; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: {SIDEBAR_MUTED}; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] {{ background-color: #FFFFFF; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] *,
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{
  color: {INK}; -webkit-text-fill-color: {INK};
}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{
  background-color: {SIDEBAR_CARD}; border: 1px solid {SIDEBAR_LINE}; border-radius: 12px;
}}
[data-testid="stSidebar"] [data-testid="stTickBarMin"], [data-testid="stSidebar"] [data-testid="stTickBarMax"] {{
  color: {SIDEBAR_MUTED};
}}
[data-testid="stSidebar"] hr {{ border-color: {SIDEBAR_LINE}; }}
</style>
""", unsafe_allow_html=True)

RECOMMENDED = "Risk budgeting @ target vol"
GROUP_OF = {a: g for g, members in GROUPS.items() for a in members}
PALETTE = {
    "US Treasuries 7-10y": "#0F5C6E", "TIPS": "#2E8A99", "US IG Corporates": "#6FB3B8",
    "US High Yield": "#A9D4D1", "US Large Cap": "#1F2A5A", "EAFE Equity": "#3D4F8F",
    "EM Equity": "#7A86BF", "US REITs": "#9C6B30", "Commodities": "#C9964F",
    "Gold": "#E3C27A", "Private Equity": "#6B3E5E", "Hedge Funds": "#A77C9A",
}
STRAT_COLORS = {
    "Mean-variance @ target vol": "#B23A48", "Max Sharpe (constrained)": "#E07A5F",
    "Resampled MV @ target vol": "#8E7DBE", "Black-Litterman @ target vol": "#3D5A80",
    "Risk budgeting @ target vol": "#0F5C6E", "ERC (constrained)": "#81B29A",
    "60/40 benchmark": "#6C757D",
}
pct = lambda x: f"{x:.1%}"  # noqa: E731


def style_fig(fig: go.Figure, **layout) -> go.Figure:
    """Shared chart chrome (font, transparent background, light grid) on top of a chart's own
    data and layout. Never touches traces, category colours, or values."""
    fig.update_layout(
        font=dict(family=FONT_SANS, size=12, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT_SANS, size=11)),
    )
    fig.update_xaxes(showgrid=True, gridcolor=BORDER, zeroline=False, showline=True, linecolor=BORDER)
    fig.update_yaxes(showgrid=True, gridcolor=BORDER, zeroline=False, showline=False)
    if layout:
        fig.update_layout(**layout)
    return fig


def kpi_card(col, label: str, value: str, delta: str | None = None, inverse: bool = False, help: str | None = None):
    col.metric(label, value, delta=delta, delta_color=("inverse" if inverse else "normal"), help=help)


# --------------------------------------------------------------------------- #
# Cached computations (arguments are primitives so Streamlit can hash them)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_cma(source: str, eq_shift: float, alt_shift: float, sb_rho: float | None,
            desmooth: bool, vol_mult: float) -> A.CMA:
    base = A.ltcma_cma()
    if source == "Vanguard VCMM returns (Sep 2026)":
        cma = A.vanguard_adjusted(base)
    elif source.startswith("Historical"):
        hist = load_history()
        cma = A.historical_cma(hist, rf=float(hist["Cash"].mean() * 12), inflation=base.inflation)
    else:
        cma = base
    if eq_shift:
        cma = A.shift_returns(cma, {"Equity": eq_shift, "Private Equity": eq_shift})
    if alt_shift:
        cma = A.shift_returns(cma, {"Alternatives": alt_shift})
    if sb_rho is not None:
        cma = A.stock_bond_regime(cma, sb_rho)
    if desmooth:
        cma = A.desmooth_alternatives(cma)
    if vol_mult != 1.0:
        cma = A.scale_vol(cma, vol_mult)
    return cma


def make_mandate(mk: tuple) -> Mandate:
    max_vol, max_w, min_fi, max_eq, max_ill = mk
    return Mandate(max_volatility=max_vol, max_weight=max_w, min_fixed_income=min_fi,
                   max_equity=max_eq, max_illiquid=max_ill)


def make_opts(tk: tuple) -> Options:
    max_to, cost = tk
    if max_to is None and cost == 0:
        return Options()
    return Options(x0=CURRENT, max_turnover=max_to, cost_bps=cost)


@st.cache_data(show_spinner=False)
def run_strategies(ck: tuple, mk: tuple, target_vol: float, bl_te: float,
                   tk: tuple) -> tuple[pd.DataFrame, dict]:
    cma, m = get_cma(*ck), make_mandate(mk)
    strats = make_strategies(target_vol, bl_te, resample_sims=60, opts=make_opts(tk))
    out, errors = {}, {}
    for name, fn in strats.items():
        try:
            out[name] = fn(cma, m)
        except Exception as e:  # infeasible for this method: report it, keep the others
            errors[name] = str(e)
    return pd.DataFrame(out), errors


@st.cache_data(show_spinner=False)
def frontier(ck: tuple, mk: tuple, constrained: bool) -> pd.DataFrame:
    opts = Options(constrained=constrained, long_only_if_unconstrained=not constrained)
    return efficient_frontier(get_cma(*ck), make_mandate(mk), opts, n_points=30)


@st.cache_data(show_spinner=False)
def resampled(ck: tuple, mk: tuple, n_sims: int, n_obs: int) -> pd.DataFrame:
    return resampled_frontier(get_cma(*ck), make_mandate(mk), n_sims=n_sims, n_obs=n_obs,
                              n_points=15)[0]


@st.cache_data(show_spinner=False)
def perturbation(ck: tuple, mk: tuple, target_vol: float, mode: str, n_sims: int) -> pd.DataFrame:
    s = make_strategies(target_vol, fast=True)
    s.pop("Resampled MV @ target vol")  # nested Monte Carlo: too slow for a live demo
    return perturbation_test(s, get_cma(*ck), make_mandate(mk), n_sims=n_sims, mode=mode)[0]


@st.cache_data(show_spinner=False)
def cross_eval(ck: tuple, mk: tuple, target_vol: float, metric: str) -> pd.DataFrame:
    s = make_strategies(target_vol, fast=True)
    base = get_cma(*ck)
    return cross_evaluation(s, A.scenario_set(base), base, make_mandate(mk), metric=metric)[0]


@st.cache_data(show_spinner=False)
def curse(ck: tuple, mk: tuple, target_vol: float, n_sims: int) -> pd.DataFrame:
    s = make_strategies(target_vol, fast=True)
    s.pop("Resampled MV @ target vol")
    m = make_mandate(mk)
    c = get_cma(*ck)
    return optimizers_curse(s, c, m, m.return_objective(c.inflation), n_sims=n_sims)


@st.cache_data(show_spinner=False)
def revision_turnover(mk: tuple, target_vol: float) -> pd.Series:
    """Turnover each method would need if LTCMA 2027 were replaced by the 2026 edition."""
    s = make_strategies(target_vol, fast=True)
    s.pop("Resampled MV @ target vol")
    m, c27 = make_mandate(mk), A.ltcma_cma()
    c26 = A.ltcma_2026_returns(c27)
    return pd.Series({k: turnover(fn(c27, m), fn(c26, m)) for k, fn in s.items()})


@st.cache_data(show_spinner=False)
def tornado(ck: tuple, mk: tuple, target_vol: float, strategy: str) -> pd.Series:
    s = make_strategies(target_vol, fast=True)[strategy]
    return return_tornado(s, get_cma(*ck), make_mandate(mk))


@st.cache_data(show_spinner=False)
def backtest(mk: tuple, target_vol: float, lookback: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = load_history()
    s = make_strategies(target_vol, fast=True)
    s.pop("Resampled MV @ target vol")
    rets, rows = {}, {}
    for name, fn in s.items():
        r, _ = walk_forward(hist, fn, make_mandate(mk), lookback=lookback)
        rets[name] = r
        rows[name] = performance(r, hist["Cash"])
    return pd.DataFrame(rets), pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# Sidebar: client inputs
# --------------------------------------------------------------------------- #
hist_available = load_history() is not None
with st.sidebar:
    st.header("Controls")
    sources = ["LTCMA 2027 (J.P. Morgan)", "Vanguard VCMM returns (Sep 2026)"]
    if hist_available:
        sources.append("Historical ETF proxies (LW-shrunk Σ)")
    source = st.selectbox("Capital market assumptions", sources,
                          help="Forward-looking institutional estimates (category B) or a historical sample (category C).")
    target_vol = st.slider("Target volatility", 0.06, 0.12, 0.10, 0.005, format="%.3f",
                           help="Risk level for the target-vol strategies. Board limit: 11%.")
    with st.expander("Mandate constraints", expanded=False):
        max_vol = st.slider("Board volatility limit", 0.08, 0.14, 0.11, 0.005)
        max_w = st.slider("Max weight per asset class", 0.20, 0.50, 0.35, 0.05)
        min_fi = st.slider("Min fixed income", 0.10, 0.50, 0.25, 0.05)
        max_eq = st.slider("Max equity", 0.30, 0.70, 0.55, 0.05)
        max_ill = st.slider("Max illiquid alternatives", 0.0, 0.30, 0.20, 0.05)
    with st.expander("Implementation", expanded=False):
        to_choice = st.select_slider("Turnover limit vs current portfolio",
                                     ["None", "10%", "20%", "30%", "50%"], value="None")
        cost = st.slider("Transaction cost (bps per unit traded)", 0, 50, 0, 5)
        bl_te = st.slider("Black-Litterman: target TE vs benchmark", 0.01, 0.06, 0.03, 0.005)
    with st.expander("What if the assumptions are wrong?", expanded=False):
        st.caption("Category D: hypothetical shocks applied on top of the selected inputs.")
        eq_shift = st.slider("Equity & PE expected return shift", -0.03, 0.02, 0.0, 0.005)
        alt_shift = st.slider("Alternatives expected return shift", -0.03, 0.02, 0.0, 0.005)
        sb_on = st.checkbox("Override stock-bond correlation")
        sb_rho = st.slider("Equity vs bond correlation", -0.5, 0.8, 0.5, 0.1) if sb_on else None
        desmooth = st.checkbox("De-smooth alternatives (σ ×1.5, ρ +0.15)")
        vol_mult = st.slider("Scale all volatilities", 0.8, 1.5, 1.0, 0.05)

ck = (source, eq_shift, alt_shift, sb_rho, desmooth, vol_mult)
mk = (max_vol, max_w, min_fi, max_eq, max_ill)
tk = (None if to_choice == "None" else float(to_choice.strip("%")) / 100, float(cost))
cma = get_cma(*ck)
mandate = make_mandate(mk)
objective = mandate.return_objective(cma.inflation)

with st.spinner("Optimizing portfolios…"):
    W, errors = run_strategies(ck, mk, target_vol, bl_te, tk)
for name, err in errors.items():
    st.warning(f"{name}: no feasible solution with these settings ({err}).")

S = pd.DataFrame({k: stats(W[k], cma, BENCHMARK) for k in W.columns})

# --------------------------------------------------------------------------- #
# Masthead
# --------------------------------------------------------------------------- #
st.markdown('<div class="qarm-eyebrow">Strategic allocation review</div>', unsafe_allow_html=True)
st.markdown(f'<div class="qarm-title">{mandate.name}</div>', unsafe_allow_html=True)
chips = [
    ("Assets", f"USD {mandate.aum_musd:.0f}m"), ("Horizon", f"{mandate.horizon_years}y"),
    ("Spends", f"{pct(mandate.spending_rate)}/yr"), ("Needs", f"{pct(objective)}/yr"),
    ("Vol. limit", pct(mandate.max_volatility)), ("Inputs", cma.name),
]
st.markdown(
    '<div class="qarm-chip-row">' + "".join(
        f'<div class="qarm-chip"><div class="qarm-chip-label">{k}</div>'
        f'<div class="qarm-chip-value">{v}</div></div>' for k, v in chips
    ) + "</div>", unsafe_allow_html=True,
)
st.caption(
    "A Geneva-based medical-research foundation, fictional and built for this project. The "
    "question it faces: how to split USD 400m across twelve asset classes. Six construction "
    "methods are compared here against a 60/40 policy benchmark. All figures are forward-looking "
    "estimates, not guarantees."
)

tabs = st.tabs(["Mandate", "Market assumptions", "Portfolio construction", "Risk analysis",
                "Robustness", "Investment decision"])

# --------------------------------------------------------------------------- #
# 1. Mandate
# --------------------------------------------------------------------------- #
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("#### The client")
        st.markdown(f"""
The **{mandate.name}** (fictional) is a Geneva-based foundation that funds medical
research grants worldwide and reports in US dollars.

- Assets: USD {mandate.aum_musd:.0f}m, perpetual horizon, strategic review every 10-15 years
- Spending rule: {mandate.spending_rate:.0%} of assets per year, must preserve real value
- Return objective: (1 + {mandate.spending_rate:.0%}) × (1 + CPI) − 1 = **{pct(objective)}** compound
- Risk tolerance: volatility ≤ **{pct(mandate.max_volatility)}**; no leverage, no short selling
- Liquidity: at least {pct(mandate.min_fixed_income)} in bonds (2+ years of grants and
  capital calls); illiquid alternatives ≤ {pct(mandate.max_illiquid)}
- Governance: the board wants to understand *why* each allocation is held
        """)
    with c2.container(border=True):
        st.markdown("#### Investment policy constraints")
        chk = mandate.check(W[RECOMMENDED]) if RECOMMENDED in W else mandate.check(BENCHMARK)
        show = chk[~chk.index.str.endswith(">= 0")]
        st.dataframe(show.style.format({"value": "{:.1%}", "limit": "{:.1%}"}), use_container_width=True,
                     height=380)
        st.caption("Values shown for the recommended portfolio.")
    with st.expander("The same policy in the course's matrix form  S x ≤ T  (LN 1, LN 3)"):
        Smat, T = mandate.linear_constraints()
        st.dataframe(pd.concat([Smat.round(3), T], axis=1), use_container_width=True)
        st.caption("Plus the budget constraint 1ᵀx = 1. The EM rule x_EM ≤ ⅓(x_US + x_EAFE + x_EM) "
                   "becomes −⅓x_US − ⅓x_EAFE + ⅔x_EM ≤ 0.")
    with st.container(border=True):
        st.markdown("#### Current portfolio vs policy benchmark")
        g = pd.DataFrame({"Current": group_weights(CURRENT), "60/40 benchmark": group_weights(BENCHMARK)})
        st.dataframe(g.style.format(pct), use_container_width=True)

# --------------------------------------------------------------------------- #
# 2. Market assumptions
# --------------------------------------------------------------------------- #
with tabs[1]:
    with st.container(border=True):
        st.markdown("#### Where every number comes from")
        comp = A.ltcma_compound()
        tbl = pd.DataFrame({
            "Expected return (arith.)": cma.mu, "Volatility": cma.vol,
            "LTCMA compound": comp,
            "Our confidence": VIEW_CONFIDENCE,
            "Forecast s.e. used in BL": VIEW_CONFIDENCE.map(CONFIDENCE_SE),
            "Group": pd.Series(GROUP_OF),
        })
        st.dataframe(tbl.style.format(pct, subset=["Expected return (arith.)", "Volatility",
                                                   "LTCMA compound", "Forecast s.e. used in BL"]),
                     use_container_width=True)
        st.caption(f"Source: {cma.source}. Risk-free rate {pct(cma.rf)}; inflation {pct(cma.inflation)}. "
                   "Arithmetic returns feed the optimizer; compound returns are what the client earns.")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**J.P. Morgan vs Vanguard, same as-of date (30 Sep 2026)**")
        van = A.vanguard_adjusted(A.ltcma_cma())
        cmp_ = pd.DataFrame({"J.P. Morgan LTCMA": A.ltcma_cma().mu, "Vanguard VCMM (mid)": van.mu})
        fig = go.Figure()
        for col, colr in zip(cmp_.columns, [ACCENT, GOLD]):
            fig.add_bar(x=cmp_.index, y=cmp_[col], name=col, marker_color=colr)
        fig.update_layout(barmode="group", yaxis_tickformat=".1%", height=360, margin=dict(t=10),
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.caption("Bonds agree (both anchored on observable yields). Equities differ by 1.2-2.2pp in "
                   "arithmetic terms: that is judgment, not data. PE and REITs receive the US equity gap.")
    with c2.container(border=True):
        st.markdown("**Correlation matrix used**")
        fig = px.imshow(cma.corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
                        aspect="auto")
        fig.update_layout(height=410, margin=dict(t=10), coloraxis_showscale=False)
        fig.update_traces(textfont_size=9)
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with st.container(border=True):
        st.markdown("**Black-Litterman: LTCMA forecasts treated as views, not facts**")
        sr = stats(BENCHMARK, cma)["Sharpe ratio"]
        tau = calibrate_tau(cma, BENCHMARK, sr, mandate, bl_te)
        _, info = bl_cma(cma, BENCHMARK, sr, tau)
        bl_df = pd.DataFrame({"Equilibrium prior (from 60/40)": info["prior"], "View (input set)": info["views"],
                              "Posterior": info["posterior"]})
        fig = go.Figure()
        for col, colr in zip(bl_df.columns, ["#A9D4D1", GOLD, ACCENT]):
            fig.add_bar(x=bl_df.index, y=bl_df[col], name=col, marker_color=colr)
        fig.update_layout(barmode="group", yaxis_tickformat=".1%", height=360, margin=dict(t=10),
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.caption(f"τ = {tau:.4f}, calibrated so that the BL portfolio has a {pct(bl_te)} tracking error "
                   f"vs the benchmark (LN 4). Implied risk aversion φ = {info['phi']:.2f}. Low-confidence views "
                   "(PE, hedge funds, EM, commodities, gold) move the prior least.")

    with st.container(border=True):
        st.markdown("#### Assumption validation table")
        st.caption("A = empirically established · B = institutional forecast · C = our modelling choice · "
                   "D = hypothetical scenario. Full text and references in research/assumption_validation.md.")
        rt = pd.read_csv(Path(__file__).parent / "research" / "assumptions.csv")
        cat = st.multiselect("Category", ["A", "B", "C", "D"], default=["A", "B", "C"])
        st.dataframe(rt[rt.category.isin(cat)].set_index("id"), use_container_width=True, height=380)

# --------------------------------------------------------------------------- #
# 3. Portfolio construction
# --------------------------------------------------------------------------- #
with tabs[2]:
    with st.container(border=True):
        st.markdown("#### Six construction methods and the 60/40 benchmark, same inputs, same mandate")
        long = W.reset_index(names="Asset").melt("Asset", var_name="Strategy", value_name="Weight")
        fig = px.bar(long, x="Strategy", y="Weight", color="Asset", color_discrete_map=PALETTE,
                     category_orders={"Asset": ASSETS, "Strategy": list(W.columns)})
        fig.update_layout(yaxis_tickformat=".0%", height=450, legend_title=None, margin=dict(t=10))
        st.plotly_chart(style_fig(fig), use_container_width=True)
        fmt = {r: pct for r in S.index if r not in ("Sharpe ratio", "Information ratio", "Beta vs benchmark")}
        St = S.T.copy()
        St["Meets objective"] = St["Expected return (geom. ≈ μ - σ²/2)"] >= objective
        St["Within vol limit"] = St["Volatility"] <= mandate.max_volatility + 1e-6
        st.dataframe(St.style.format(fmt).format("{:.2f}", subset=["Sharpe ratio", "Information ratio",
                                                                    "Beta vs benchmark"]),
                     use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Efficient frontier")
        fr_c = frontier(ck, mk, True)
        fr_u = frontier(ck, mk, False)
        pts = lambda F: (np.sqrt(np.einsum("ij,jk,ik->i", F.values, cma.cov.values, F.values)),  # noqa: E731
                         F.values @ cma.mu.values)
        fig = go.Figure()
        v, m_ = pts(fr_u)
        fig.add_scatter(x=v, y=m_, mode="lines", name="Long-only, no mandate", line=dict(color="#ADB5BD", dash="dot"))
        v, m_ = pts(fr_c)
        fig.add_scatter(x=v, y=m_, mode="lines", name="With mandate constraints", line=dict(color=ACCENT, width=3))
        tan = max_sharpe(cma, mandate)
        tv, tm = portfolio_vol(tan, cma), float(tan @ cma.mu)
        xs = np.linspace(0, 0.16, 20)
        fig.add_scatter(x=xs, y=cma.rf + (tm - cma.rf) / tv * xs, mode="lines", name="Capital market line",
                        line=dict(color=GOLD, dash="dash"))
        fig.add_scatter(x=cma.vol, y=cma.mu, mode="markers+text", text=cma.assets, textposition="top center",
                        marker=dict(color=[PALETTE[a] for a in cma.assets], size=9), name="Asset classes",
                        textfont=dict(size=10))
        for k in W.columns:
            fig.add_scatter(x=[S.loc["Volatility", k]], y=[S.loc["Expected return (arith.)", k]], mode="markers",
                            marker=dict(size=14, symbol="diamond", color=STRAT_COLORS.get(k, "#333")), name=k)
        fig.add_vline(x=mandate.max_volatility, line=dict(color="#B23A48", dash="dot"),
                      annotation_text="Board limit")
        fig.update_layout(xaxis_title="Volatility", yaxis_title="Expected return (arithmetic)",
                          xaxis_tickformat=".0%", yaxis_tickformat=".1%", height=540,
                          xaxis_range=[0, 0.24], margin=dict(t=10))
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.caption("The tangency portfolio is the constrained maximum Sharpe ratio portfolio (Charnes-Cooper "
                   "homogenization). Without leverage, the client cannot move along the CML above it.")

# --------------------------------------------------------------------------- #
# 4. Risk analysis
# --------------------------------------------------------------------------- #
with tabs[3]:
    pick = st.selectbox("Portfolio", list(W.columns), index=list(W.columns).index(RECOMMENDED)
                        if RECOMMENDED in W else 0, key="risk_pick")
    w = W[pick]
    rc = risk_contributions(w, cma)
    c1, c2 = st.columns([1.3, 1])
    with c1.container(border=True):
        st.markdown("**Weight vs risk contribution (Euler, LN 5)**")
        d = rc[["Weight", "Risk contribution (%)"]].reset_index(names="Asset").melt(
            "Asset", var_name="Measure", value_name="Share")
        fig = px.bar(d, x="Asset", y="Share", color="Measure", barmode="group",
                     color_discrete_sequence=["#A9D4D1", ACCENT])
        fig.update_layout(yaxis_tickformat=".0%", height=400, margin=dict(t=10), legend_title=None)
        st.plotly_chart(style_fig(fig), use_container_width=True)
        grp = rc.groupby(pd.Series(GROUP_OF))[["Weight", "Risk contribution (%)"]].sum()
        st.dataframe(grp.style.format(pct), use_container_width=True)
    with c2.container(border=True):
        alpha = st.select_slider("Confidence level", [0.95, 0.99], value=0.99)
        ve = gaussian_var_es(w, cma, alpha)
        st.metric(f"1-year Gaussian VaR {alpha:.0%}", pct(ve["VaR"]),
                  help="Loss not exceeded with probability α over one year, normal returns.")
        st.metric(f"1-year Gaussian ES {alpha:.0%}", pct(ve["ES"]))
        st.metric("In USD", f"{ve['VaR'] * mandate.aum_musd:.0f}m VaR · {ve['ES'] * mandate.aum_musd:.0f}m ES")
        st.markdown("**Diversification (LN 6)**")
        st.dataframe(diversification_report(w, cma).rename("Value").to_frame().style.format("{:.2f}"),
                     use_container_width=True)
        st.caption("Gaussian VaR/ES understate tail risk for fat-tailed and smoothed assets; see Robustness.")
    r1, r2, r3 = st.columns(3)
    kpi_card(r1, "Tracking error", pct(tracking_error(w, BENCHMARK, cma)))
    kpi_card(r2, "Information ratio", f"{S.loc['Information ratio', pick]:.2f}")
    kpi_card(r3, "Beta vs benchmark", f"{S.loc['Beta vs benchmark', pick]:.2f}")

# --------------------------------------------------------------------------- #
# 5. Robustness (sensitivity, hypothetical stress, historical backtest)
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.markdown("#### Does the answer survive if the inputs are wrong?")
    with st.container(border=True):
        st.markdown("**1. Model risk: build on the selected inputs, evaluate under each alternative world**")
        metric = st.radio("Metric", ["Expected return (geom. ≈ μ - σ²/2)", "Sharpe ratio", "Volatility"],
                          horizontal=True)
        with st.spinner("Evaluating across scenarios…"):
            ce = cross_eval(ck, mk, target_vol, metric)
        fmt_ = "{:.2f}" if metric == "Sharpe ratio" else "{:.2%}"
        sty = ce.style.format(fmt_).background_gradient(axis=None, cmap="BuGn" if metric != "Volatility" else "OrRd")
        st.dataframe(sty, use_container_width=True)
        if metric.startswith("Expected"):
            st.caption(f"Objective: {pct(objective)} compound. Each column re-evaluates the *same* weights.")

    with st.container(border=True):
        st.markdown("**2. Stability: how much does each method trade when inputs move?**")
        c1, c2 = st.columns([1, 1])
        with c1:
            mode = st.radio("Perturbation", ["forecast", "sampling"], horizontal=True,
                            format_func=lambda m: "Forecast error in μ (confidence-based)" if m == "forecast"
                            else "Sampling error in μ and Σ (10y of data)")
        with c2:
            n_sims = st.slider("Simulations", 10, 60, 20, 10)
        with st.spinner("Re-optimizing under perturbed inputs…"):
            pt = perturbation(ck, mk, target_vol, mode, n_sims)
        fig = px.bar(pt.reset_index(names="Strategy"), x="Strategy", y="Avg. turnover vs base",
                     color="Strategy", color_discrete_map=STRAT_COLORS,
                     error_y=pt["95th pct turnover"] - pt["Avg. turnover vs base"])
        fig.update_layout(yaxis_tickformat=".0%", showlegend=False, height=360, margin=dict(t=10))
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.caption("Turnover vs the base solution, averaged over simulations (whisker: 95th percentile). "
                   "Methods that ignore μ do not move in the forecast-error test.")

    with st.container(border=True):
        st.markdown("**3. Which single forecast matters most?**")
        tsel = st.selectbox("Strategy", [k for k in W.columns if USES_MU.get(k)], index=0)
        with st.spinner("Bumping each expected return by ±1pp…"):
            tor = tornado(ck, mk, target_vol, tsel)
        fig = px.bar(tor.iloc[::-1], orientation="h", color_discrete_sequence=["#B23A48"])
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="Turnover after a ±1pp change", yaxis_title=None,
                          showlegend=False, height=400, margin=dict(t=10))
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with st.container(border=True):
        st.markdown("**4. Composition along the frontier: Markowitz vs resampled (Michaud, LN 3)**")
        c1, c2 = st.columns(2)
        n_res = st.slider("Resampling: simulations", 20, 100, 40, 20)
        n_obs = st.slider("Resampling: months of data assumed behind the inputs", 60, 360, 120, 60)
        for col, F, title in [(c1, frontier(ck, mk, True), "Mean-variance"),
                              (c2, resampled(ck, mk, n_res, n_obs), "Resampled")]:
            vols = np.sqrt(np.einsum("ij,jk,ik->i", F.values, cma.cov.values, F.values))
            Fp = F.copy(); Fp.index = vols
            d = Fp.reset_index(names="Vol").melt("Vol", var_name="Asset", value_name="Weight")
            fig = px.area(d, x="Vol", y="Weight", color="Asset", color_discrete_map=PALETTE,
                          category_orders={"Asset": ASSETS})
            fig.update_layout(xaxis_tickformat=".1%", yaxis_tickformat=".0%", height=400,
                              showlegend=(title == "Resampled"), margin=dict(t=30), legend_title=None)
            col.markdown(f"**{title}**")
            col.plotly_chart(style_fig(fig), use_container_width=True)

    with st.container(border=True):
        st.markdown("**5. The optimizer's curse: promised vs delivered return**")
        st.caption("Truth = forecast + noise. Each method is built on a noisy forecast and evaluated on the "
                   "truth (Smith & Winkler, 2006). Optimizers overweight assets whose forecast happens to be too "
                   "high, so they promise more than they deliver.")
        with st.spinner("Simulating noisy forecasts…"):
            cu = curse(ck, mk, target_vol, 30)
        st.dataframe(cu.style.format(pct), use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Hypothetical stress scenarios (category D)")
        st.caption("Illustrative one-off shocks, not forecasts and not exact historical replays. Private-asset "
                   "shocks are reported (smoothed) marks, which lag public markets.")
        pnl = stress_pnl(W)
        st.dataframe(pnl.style.format(pct).background_gradient(axis=None, cmap="Reds_r"), use_container_width=True)
        usd = pnl * mandate.aum_musd
        worst = usd.min()
        st.markdown("Worst scenario loss, USD m: " + " · ".join(f"{k}: **{v:.0f}m**" for k, v in worst.items()))
        c1, c2 = st.columns(2)
        with c1:
            sc = st.selectbox("Scenario detail", list(SCENARIOS.columns))
            st.dataframe(SCENARIOS[[sc]].style.format(pct), use_container_width=True, height=440)
        with c2:
            st.markdown("**Denominator effect** (illiquid share after the shock, limit "
                        f"{pct(mandate.max_illiquid)})")
            den = pd.Series({k: illiquid_share_after(W[k], SCENARIOS[sc]) for k in W.columns})
            st.dataframe(den.rename("Illiquid share after shock").to_frame().style.format(pct)
                         .map(lambda v: "color:#B23A48;font-weight:bold" if v > mandate.max_illiquid else ""),
                         use_container_width=True)
            st.caption("When public assets fall, illiquid holdings mechanically grow as a share of the "
                       "portfolio and can breach the limit without any trade.")

    with st.container(border=True):
        st.markdown("#### Historical backtest on liquid ETF proxies")
        if not hist_available:
            st.info("No historical file found. Run `python scripts/fetch_history.py` once (needs internet) to "
                    "create data/history_monthly.csv, then reload. Proxies: "
                    + ", ".join(f"{k} → {v}" for k, v in PROXIES.items()))
        else:
            hist = load_history()
            st.caption(f"{len(hist)} months, {hist.index[0]:%b %Y} to {hist.index[-1]:%b %Y}. Each year the "
                       "strategies are re-estimated on the trailing window (LW-shrunk Σ, sample μ) and held. "
                       "PSP (listed PE) and QAI (HF replication) are imperfect proxies for private assets.")
            lb = st.select_slider("Estimation window (months)", [36, 60, 84], value=60)
            with st.spinner("Running walk-forward backtest…"):
                R, perf = backtest(mk, target_vol, lb)
            wealth = (1 + R).cumprod()
            fig = px.line(wealth, color_discrete_map=STRAT_COLORS)
            fig.update_layout(yaxis_title="Growth of 1", height=420, legend_title=None, margin=dict(t=10))
            st.plotly_chart(style_fig(fig), use_container_width=True)
            st.dataframe(perf.style.format({"CAGR": pct, "Volatility": pct, "Max drawdown": pct,
                                            "Worst 12m": pct, "Sharpe": "{:.2f}"}), use_container_width=True)
            st.caption("One historical path. Useful to check behaviour and turnover, not to rank strategies.")

# --------------------------------------------------------------------------- #
# 6. Investment decision
# --------------------------------------------------------------------------- #
with tabs[5]:
    if RECOMMENDED not in W:
        st.error("The recommended strategy is infeasible under the current settings.")
    else:
        w = W[RECOMMENDED]
        s = S[RECOMMENDED]
        geo = s["Expected return (geom. ≈ μ - σ²/2)"]

        h1, h2, h3 = st.columns(3)
        kpi_card(h1, "Expected return", pct(geo), delta=f"{(geo - objective) * 100:+.1f}pp vs objective")
        kpi_card(h2, "Volatility", pct(s["Volatility"]),
                 delta=f"{(s['Volatility'] - mandate.max_volatility) * 100:+.1f}pp vs limit", inverse=True)
        kpi_card(h3, "Tracking error vs benchmark", pct(s["Tracking error"]))

        c1, c2 = st.columns([1.15, 1])
        with c1.container(border=True):
            st.markdown("#### We recommend a risk-budgeted allocation")
            st.markdown(
                f"Expected compound return **{pct(geo)}** against a need of **{pct(objective)}**, "
                f"at **{pct(s['Volatility'])}** volatility (benchmark 60/40: "
                f"{pct(S['60/40 benchmark']['Expected return (geom. ≈ μ - σ²/2)'])} at "
                f"{pct(S['60/40 benchmark']['Volatility'])})."
            )
            st.markdown(
                "The portfolio spreads risk across all twelve asset classes, tilted towards growth "
                "assets until it reaches the board's risk level. It does not depend on return "
                "forecasts, so it does not change when J.P. Morgan revises them, which matters for "
                "a foundation holding private equity it cannot trade."
            )
            ok = mandate.check(w)
            st.markdown(f"Mandate compliance: **{int(ok.ok.sum())}/{len(ok)} constraints satisfied**.")
            geo_tab = cross_eval(ck, mk, target_vol, "Expected return (geom. ≈ μ - σ²/2)")
            row = geo_tab.loc[RECOMMENDED]
            st.markdown(f"Meets the {pct(objective)} objective in **{int((row >= objective).sum())} "
                        f"of {len(row)}** alternative input sets:")
            st.dataframe(row.rename("Expected compound return").to_frame().style
                         .format(pct).map(lambda v: "color:#B23A48" if v < objective else ""),
                         use_container_width=True)
        with c2.container(border=True):
            st.markdown("#### Composition by asset class")
            grp_w = group_weights(w)
            fig_d = go.Figure(go.Pie(
                labels=grp_w.index, values=grp_w.values, hole=0.62,
                marker=dict(colors=[GROUP_COLOR.get(g, ACCENT) for g in grp_w.index],
                           line=dict(color=CARD, width=2)),
                texttemplate="%{label}<br>%{percent:.1%}", textposition="outside", sort=False,
                automargin=True,
            ))
            fig_d.add_annotation(text=f"<b>{pct(geo)}</b><br><span style='font-size:11px'>expected return</span>",
                                 showarrow=False, font=dict(size=18, color=INK))
            fig_d.update_layout(height=320, showlegend=False, margin=dict(t=30, b=30, l=40, r=40))
            st.plotly_chart(style_fig(fig_d), use_container_width=True)
            trades = (w - CURRENT).round(4)
            st.caption(f"Moving from the current portfolio requires {pct(turnover(w, CURRENT))} "
                       "one-way turnover (sum of absolute weight changes).")
            st.dataframe(pd.DataFrame({"Current": CURRENT, "Target": w, "Trade": trades})
                         .loc[lambda d: (d.abs() > 1e-4).any(axis=1)]
                         .style.format("{:+.1%}", subset=["Trade"]).format("{:.1%}", subset=["Current", "Target"]),
                         use_container_width=True, height=260)

        with st.container(border=True):
            st.markdown("#### Target weights vs today")
            dfw = pd.DataFrame({"Recommended": w, "Current": CURRENT, "60/40 benchmark": BENCHMARK})
            dfw = dfw[(dfw > 1e-4).any(axis=1)]
            long = dfw.reset_index(names="Asset").melt("Asset", var_name="Portfolio", value_name="Weight")
            fig = px.bar(long, x="Portfolio", y="Weight", color="Asset", color_discrete_map=PALETTE,
                         category_orders={"Asset": ASSETS})
            fig.update_layout(yaxis_tickformat=".0%", height=420, legend_title=None,
                              margin=dict(t=10, b=10))
            st.plotly_chart(style_fig(fig), use_container_width=True)

        with st.container(border=True):
            st.markdown("#### The trade-off, stated plainly")
            st.markdown(
                "On expected return alone, mean-variance wins: it beats the risk-budgeted portfolio in "
                "every input set we tested, even after correcting for the optimizer's curse. "
                "We still recommend risk budgeting, and this table shows what that choice costs and buys."
            )
            with st.spinner("Comparing the finalists…"):
                cu = curse(ck, mk, target_vol, 30)
                rev = revision_turnover(mk, target_vol)
                geo_all = cross_eval(ck, mk, target_vol, "Expected return (geom. ≈ μ - σ²/2)")
            fin = [k for k in ["Mean-variance @ target vol", "Black-Litterman @ target vol", RECOMMENDED,
                               "60/40 benchmark"] if k in W]
            crisis = stress_pnl(W[fin])
            tbl = pd.DataFrame({
                "Expected compound return": S.loc["Expected return (geom. ≈ μ - σ²/2)", fin],
                "Delivered if forecasts are noisy": cu.loc[fin, "Delivered (on truth)"],
                f"Worst of {geo_all.shape[1]} input sets": geo_all.loc[fin].min(axis=1),
                "Turnover if LTCMA reverts to 2026 edition": rev.reindex(fin),
                "Loss in credit-crisis scenario": crisis.loc["Credit crisis (2008-type)"],
                "Asset classes held (>1%)": (W[fin] > 0.01).sum(),
            })
            st.dataframe(tbl.style.format({c: pct for c in tbl.columns if c != "Asset classes held (>1%)"}),
                         use_container_width=True)
            gap = (cu.loc["Mean-variance @ target vol", "Delivered (on truth)"]
                   - cu.loc[RECOMMENDED, "Delivered (on truth)"]) if RECOMMENDED in cu.index else np.nan
            rec_row = geo_all.loc[RECOMMENDED]
            van_ret = rec_row.get("Vanguard VCMM returns", rec_row.min())
            st.markdown(
                f"**What the client gives up:** about **{pct(gap)} a year** of expected return versus "
                "mean-variance, if the LTCMA is right on average.  \n"
                "**What the client gets:** an allocation that does not reshuffle when forecasts move, "
                "holds every asset class, and keeps private-equity commitments stable.  \n"
                "**The real risk is the equity premium, not the method.** Under Vanguard's lower equity "
                f"forecasts the recommended portfolio earns about {pct(van_ret)} "
                f"against a {pct(objective)} need. Two levers if that happens: accept it for a few years, "
                "or move spending from 4.0% to 3.5% "
                f"(objective {pct(mandate.return_objective(cma.inflation) - 0.005 * (1 + cma.inflation))})."
            )

st.divider()
st.caption("QARM II project, HEC Lausanne. LTCMA figures © J.P. Morgan Asset Management, used for "
           "educational analysis; Vanguard VCMM figures © Vanguard. Not investment advice.")
