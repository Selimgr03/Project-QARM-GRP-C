# Independent research and assumption validation

This document is the research backbone of the project. Its job is to answer one
question a client (or professor) will ask:

> *Why should I trust J.P. Morgan's long-term capital market assumptions, and how do
> you know your portfolio is not simply a consequence of those inputs?*

Short answer: we don't ask anyone to trust them. The LTCMA is used as **one
forward-looking institutional reference** (category B). Every key input is checked
against independent research, a second institutional forecast with the same as-of
date (Vanguard VCMM, 30 Sep 2026) is run as an alternative, and the recommended
allocation is chosen *because* it survives when the inputs are wrong.

## 1. Four categories of statements

| Cat. | Meaning | Examples in this project |
|---|---|---|
| **A** | Empirically established relationship (substantial evidence, within conditions) | Estimation error dominates MV optimization; stock-bond correlation is regime dependent; starting yields anchor bond returns |
| **B** | Forward-looking institutional estimate | LTCMA 2027 returns, vols, correlations; Vanguard VCMM ranges |
| **C** | Our modelling choice | Mandate, universe, benchmark, BL confidence → Ω mapping, risk-budget tilt, ETF proxies |
| **D** | Hypothetical stress scenario | Stress shocks, "equity premium −2%", "ρ = +0.5", de-smoothed alternatives |

The app labels every input with its category (Market assumptions tab).

## 2. Assumption table

The full table (assumption, value, source and page, supporting evidence,
contradictory evidence, limitations, decision, confidence, sensitivity) is in
[`assumptions.csv`](assumptions.csv) and rendered in the app. Headlines:

- **Bonds: high confidence.** Starting yields explain most of a 10-year bond return.
  Vanguard's aggregate-bond range (5.1-6.1%) brackets JPM's 5.6%. Two models, same
  answer, because both start from the same observable yield. This is agreement on
  an *observable*, not independent confirmation of a judgment.
- **Public equity: moderate confidence, and the largest disagreement.** JPM's US
  large cap 7.5% compound sits about 1.7pp above Vanguard's 5.8% mid-point; EM is
  2.4pp apart. The academic literature supports valuation-based decomposition as a
  *mechanism* (Campbell & Shiller 1988; Fama & French 2002) but finds weak
  out-of-sample forecasting power (Welch & Goyal 2008; Campbell & Thompson 2008).
  We therefore test a −2pp equity premium and the Vanguard input set.
- **AI productivity: mechanism yes, number no.** Brynjolfsson, Li & Raymond (2025)
  show real task-level gains; Acemoglu (2025) aggregates such gains to ≤0.66% TFP
  over ten years. Neither validates a specific 10-year equity return. We treat the
  "capex supernova" narrative as embedded judgment and do not let it drive weights.
- **Alternatives: low confidence.** JPM states its alternative assumptions are
  median-manager estimates with no investible index (p. 69). Smoothing understates
  risk (Getmansky, Lo & Makarov 2004; Asness, Krail & Liew 2001), index data carry
  survivorship/backfill bias (Fung & Hsieh 2000), and PE evidence vs public markets
  is mixed (Harris, Jenkinson & Kaplan 2014 vs Phalippou & Gottschalg 2009).
  The LTCMA headline "30% alternatives lifts Sharpe by 21%" (p. 4) is precisely the
  kind of conclusion these biases can inflate, so we test it with a de-smoothing
  scenario instead of adopting it.
- **Stock-bond correlation: regime dependent.** Brixton et al. (2023) explain ~70%
  of long-run variation in the US stock-bond correlation with the relative
  volatility of growth and inflation; Baele, Bekaert & Inghelbrecht (2010) show
  short-run moves are poorly explained by fundamentals. JPM already embeds a
  positive correlation of US equity with the aggregate bond index (+0.30); we
  stress it to +0.5 for equities vs Treasuries, TIPS and IG.

## 3. How the research changes the method (not just the slides)

1. **Black-Litterman with LTCMA as views.** The prior is the return vector implied
   by the policy benchmark. Each LTCMA forecast is a view with standard error 0.5%
   (high confidence), 1% (moderate) or 2% (low), taken directly from the table.
   PE's 11.6% is pulled to ~9.1% because we rate it low confidence.
2. **Robustness decides the recommendation.** Methods are compared on (i) stability
   under plausible forecast errors and sampling error, (ii) performance when the
   world follows a different input set (cross-evaluation), (iii) promised vs delivered
   return under noisy forecasts (optimizer's curse), (iv) stress losses.
3. **Risk budgeting as the core.** Because the evidence says expected returns are the
   least reliable input (Chopra & Ziemba 1993; Michaud 1989), the core allocation
   uses risk budgets, with a growth tilt calibrated to the board's volatility
   budget instead of leverage (Asness, Frazzini & Pedersen 2012 explain why
   unlevered ERC runs too little risk).

## 4. Results of the robustness tests (LTCMA base, 10% vol target)

Produced by `src/qarm` with the app's default settings (LTCMA inputs, 10% target
volatility, 20 perturbation draws, 30 optimizer's-curse draws, fixed random seed), so
the numbers below are the ones the app shows when it opens.

| | Mean-variance | Black-Litterman | Risk budgeting | 60/40 |
|---|---|---|---|---|
| Expected compound return (LTCMA) | 7.6% | 7.1% | 7.2% | 6.9% |
| Delivered when forecasts are noisy (optimizer's curse test) | 7.9% vs 8.5% promised | 7.4% vs 7.8% | 7.2% vs 7.2% | 6.9% |
| Worst of 7 input sets | 6.8% (Vanguard) | 6.4% | 6.3% (Vanguard) | 5.7% |
| Input sets meeting CPI + 4% (6.5%) | 7 / 7 | 5 / 7 | 5 / 7 | 5 / 7 |
| Avg. turnover, forecast-error test | ≈100% | ≈63% | 0% | 0% |
| Avg. turnover, sampling-error test | ≈108% | ≈82% | ≈16% | 0% |
| Turnover if LTCMA 2027 reverts to the 2026 edition | 65% | 44% | 0% | 0% |
| Loss in credit-crisis stress | −23% | −20% | −21% | −21% |

The turnover figures move by a few points with the number of simulations; the ranking
does not.

Other findings:
- **Key-assumption ranking (tornado, ±1pp):** the MV portfolio is most sensitive to the
  *Treasury* forecast (≈100% turnover), then TIPS and US large cap. A forecast both
  institutions agree on still dominates the optimizer's output (LN 3 in practice).
- The MV portfolio holds **no US large cap, no Treasuries, no EM** and sits at the 12%
  private-equity cap.

**Honest conclusion.** On expected return, mean-variance wins in every input set we
tested and survives the optimizer's-curse correction (it promises 8.5%, delivers 7.9%,
still ~0.7pp above risk budgeting). We do **not** claim risk budgeting is better on
return. We recommend it because the client is a foundation with illiquid holdings and a
board that must explain its allocation: an allocation that would trade 65% of its
assets because one institution revised its numbers by one year is not implementable
with private equity that cannot be traded. The cost of that choice (~0.7pp a year if
the LTCMA is right on average) is stated in the app.

**The binding risk is the equity premium.** Under Vanguard's forecasts (same as-of
date) the recommended portfolio returns ~6.3% vs a 6.5% need. Levers: accept a
temporary shortfall, or cut spending to 3.5% (objective ≈6.0%, met in all 7 sets).

## 5. Bibliography

See [`bibliography.md`](bibliography.md). Each entry states how it was verified.
