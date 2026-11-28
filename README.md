# Fondation Lémanique: strategic allocation under uncertain forecasts

QARM II project, MSc in Finance, HEC Lausanne, autumn 2026.

| | |
|---|---|
| **Live app** | https://fondationlemanique.streamlit.app |
| **Repository** | https://github.com/Selimgr03/Project-QARM-GRP-C.git |
| **Group C** | Selim Grar · Danny Al Fallouji · Diona Avdija |

## Dear Professor Divernois

This repository contains our portfolio management web app and all the code behind it.
As asked in the project brief, there is no written report: the app is the deliverable,
and it is organised the way we would walk a client through a strategic allocation
review. You can open the live link above, or run it locally in two commands (see
"Running the app" below).

If you only have ten minutes, we suggest:

1. **Mandate** tab, to see who the client is and what it needs.
2. **Investment decision** tab, for our recommendation and what it costs.
3. **Robustness** tab, which is the real argument behind the recommendation.
4. The sidebar, especially *Capital market assumptions* (switch from J.P. Morgan to
   Vanguard) and *What if the assumptions are wrong?*. Every chart recomputes.

## The client

The Fondation Lémanique pour la Recherche Médicale is a fictional Geneva foundation
that funds medical research and reports in US dollars. We designed it ourselves so
that the mandate would have the kind of real constraints a board actually imposes.

- USD 400m, perpetual horizon, strategic review every 10-15 years
- Spends 4% of assets a year and must keep its real value, so it needs
  (1 + 4%) × (1 + CPI) − 1 ≈ **6.5% compound**
- Volatility limit **11%**, no leverage, no short selling
- At least 25% in bonds, equity at most 55%, emerging markets at most one third of
  equity (your example constraint from the Projects slides), illiquid alternatives at
  most 20%, private equity at most 12%, commodities at most 7.5%, real assets at most
  20%, no single asset class above 35%
- Benchmark: a 60/40 policy portfolio

Universe: twelve asset classes (Treasuries, TIPS, IG and high-yield credit, US, EAFE
and EM equity, REITs, commodities, gold, private equity, hedge funds).

## Our recommendation

A **risk-budgeted portfolio** at 10% volatility, tilted towards growth assets until it
reaches the board's risk level, instead of using leverage. Expected compound return
about **7.2%** against a 6.5% need, all 32 mandate constraints satisfied.

We are open about what this choice costs. On expected return alone, mean-variance
optimization beats it in every input set we tested, by about 0.7pp a year even after
correcting for the optimizer's curse. We still prefer risk budgeting because it does
not reshuffle when forecasts move: if J.P. Morgan's 2027 numbers went back to its 2026
edition, mean-variance would trade 65% of the portfolio and risk budgeting nothing. A
foundation holding private equity it cannot sell quickly needs stable targets.

The main risk is the equity premium, not the method. Under Vanguard's lower forecasts
(same as-of date, 30 September 2026) the portfolio earns about 6.3%. If that happens,
the board can accept a few years below target or move spending from 4.0% to 3.5%.

## What is in the app

| Tab | What you will find | Lectures |
|---|---|---|
| Mandate | The client, its investment policy, the constraints in `Sx ≤ T` form, current portfolio vs benchmark | LN 1, LN 3 |
| Market assumptions | Where every number comes from, J.P. Morgan vs Vanguard, correlation matrix, Black-Litterman prior / views / posterior, assumption validation table (categories A to D) | LN 4 |
| Portfolio construction | Six methods plus the 60/40 benchmark side by side, statistics, efficient frontier with and without the mandate, CML and tangency portfolio | LN 1-3 |
| Risk analysis | Euler risk contributions, Gaussian VaR and ES in % and USD, diversification ratio, Herfindahl, Gini, Shannon, tracking error, information ratio, beta | LN 2, 5, 6 |
| Robustness | Cross-evaluation across seven input sets, perturbation stability, ±1pp tornado, Markowitz vs resampled frontier composition, optimizer's curse, five hypothetical stress scenarios with USD losses and the denominator effect, historical backtest on ETF proxies | LN 3, 6 |
| Investment decision | Headline figures, composition, trades from today's portfolio, and the trade-off table | |

The sidebar controls the input set, the target volatility, every mandate constraint,
a turnover limit and transaction costs, and "what if" overrides (equity premium,
alternatives, stock-bond correlation, de-smoothing, volatility scaling).

## Methods

- **Mean-variance**: σ-target and γ problems, constrained maximum Sharpe ratio via
  Charnes-Cooper, benchmark-relative frontier, turnover and cost constraints
- **Covariance estimation**: Ledoit-Wolf shrinkage to constant correlation
- **Michaud resampled efficiency**
- **Black-Litterman**: prior implied by the 60/40 benchmark, LTCMA forecasts entered as
  views whose uncertainty reflects our confidence in each, τ calibrated to a tracking
  error target
- **Risk budgeting and ERC** (log-barrier convex program), with a growth tilt calibrated
  to the volatility target
- **Risk measures**: Euler decomposition, Gaussian VaR / ES, concentration and
  diversification measures
- **Robustness**: cross-evaluation, perturbation tests, tornado, optimizer's curse
  simulation, stress testing

The six methods compared in the app are mean-variance at target volatility, constrained
maximum Sharpe, resampled mean-variance, Black-Litterman, risk budgeting and ERC.

## Why we do not simply trust the LTCMA

J.P. Morgan's 2027 Long-Term Capital Market Assumptions are one institutional view,
not the truth. `research/assumption_validation.md` goes through the main inputs one by
one: what independent academic research supports, what contradicts it, our confidence,
and how much the result depends on it. Every input is labelled **A** (empirically
established), **B** (institutional forecast), **C** (our modelling choice) or **D**
(hypothetical scenario). We also run the whole analysis under Vanguard's VCMM
forecasts with the same as-of date. `research/bibliography.md` lists the references
and how each was checked.

## Running the app

Python 3.12 recommended (the versions in `requirements.txt` were tested on it).

```bash
git clone https://github.com/Selimgr03/Project-QARM-GRP-C.git
cd Project QARM GRP C
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first load takes 30 to 60 seconds while the
portfolios are optimised; after that everything is cached.

Tests (unit tests of the course results and an end-to-end run of the app):

```bash
pytest -q
```

The historical backtest uses monthly ETF prices from Yahoo Finance, saved in
`data/history_monthly.csv` by `python scripts/fetch_history.py` (needs internet). Without
that file everything else works normally and the backtest section simply says so.

## Repository layout

```
app.py                     Streamlit app
src/qarm/
  mandate.py               client, universe, benchmark, constraints (S, T)
  assumptions.py           LTCMA / Vanguard / historical inputs, scenario transforms
  estimators.py            Ledoit-Wolf shrinkage
  optimization.py          mean-variance family, TE / IR, statistics
  risk_budgeting.py        ERC, risk budgeting, VaR / ES, diversification measures
  black_litterman.py       implied returns, views, posterior, τ calibration
  resampling.py            Michaud resampling
  strategies.py            the six methods and the benchmark behind one interface
  robustness.py            perturbation, cross-evaluation, tornado, optimizer's curse
  stress.py                hypothetical stress scenarios, denominator effect
  history.py               ETF proxies, walk-forward backtest
data/                      LTCMA, Vanguard and ETF inputs + SOURCE.md
research/                  assumption validation, research table, bibliography
scripts/                   LTCMA parser, history download
tests/                     pytest suite
```

## Data and disclaimers

The LTCMA PDF is not in this repository because J.P. Morgan restricts its distribution
to professional investors. We only store the figures we use, with page references
(`data/SOURCE.md`). The client is fictional. This is an educational project, not
investment advice.
