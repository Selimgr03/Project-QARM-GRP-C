# Data sources

## `ltcma_2027_usd_stats.csv` and `ltcma_2027_usd_corr.csv`

Transcribed from J.P. Morgan Asset Management, *2027 Long-Term Capital Market
Assumptions* (31st edition), section "2027 estimates and correlations | U.S. dollar
assumptions", printed pages 68-69 (PDF pages 68-69). Estimates as of September 30, 2026.

- `compound_2027`: 10-15 year compound (geometric) annual return, nominal USD.
- `arithmetic_2027`: arithmetic annual return. **This is the input used in
  mean-variance optimization**, because the MV objective is defined on
  expected (arithmetic) one-period returns.
- `volatility`: annualized volatility.
- `compound_2026`: previous edition, kept to show forecast drift year on year.
- Correlations: full 60x60 matrix, rounded to 2 decimals as printed. Because of
  rounding the full matrix is not exactly positive semi-definite (min eigenvalue
  about -0.017). The code repairs the selected sub-matrix if needed (see
  `qarm.assumptions.nearest_psd`).

Values were parsed from the PDF text layer by `scripts/parse_ltcma.py` and checked
row by row against the printed table (row lengths follow the lower-triangular
layout exactly).

**The LTCMA PDF itself is not committed.** It is marked "for institutional /
wholesale / professional clients and qualified investors only, not for retail use
or distribution". Only the numbers used are stored here, with a page reference.

Important caveat from J.P. Morgan (same page): alternative asset assumptions are
"industry average, median manager, net of fees" estimates with no investible index,
and final forecasts "are based on qualitative analysis".

## `history_monthly.csv` (optional, created by `scripts/fetch_history.py`)

Monthly total-return proxies from liquid ETFs (Yahoo Finance via `yfinance`),
used only for the historical comparison and backtest. See the script for the
ticker mapping and sample period.

## `vanguard_vcmm_2026q3.csv`

Vanguard Investment Strategy Group, "Vanguard Capital Markets Model® forecasts",
published October 21, 2026, VCMM run as of **September 30, 2026** (same as-of date as
the LTCMA 2027). 10-year annualized nominal USD return ranges, read from the summary
text of https://corporate.vanguard.com/content/corporatesite/us/en/corp/vemo/vemo-return-forecasts.html
Only asset classes reported in that summary are included; the others keep LTCMA values
in the "Vanguard-adjusted" scenario. Vanguard ranges are geometric (compound) returns;
the code converts mid-points to arithmetic with μ_arith ≈ μ_geom + σ²/2 using LTCMA σ.
