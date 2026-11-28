"""Download monthly total-return proxies for the historical comparison.

Run once locally (needs internet):   python scripts/fetch_history.py
Writes data/history_monthly.csv (monthly simple returns, adjusted for dividends).
Sample starts when every proxy exists (QAI launched March 2009).
"""
import sys
from pathlib import Path

import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qarm.history import CASH_PROXY, HISTORY_FILE, PROXIES  # noqa: E402

tickers = list(PROXIES.values()) + [CASH_PROXY]
px = yf.download(tickers, start="2009-01-01", auto_adjust=True, progress=False)["Close"]
monthly = px.resample("ME").last()
rets = monthly.pct_change().dropna(how="any")
inv = {v: k for k, v in PROXIES.items()}
inv[CASH_PROXY] = "Cash"
rets = rets.rename(columns=inv)[list(PROXIES) + ["Cash"]]
rets.to_csv(HISTORY_FILE, float_format="%.6f")
print(f"Saved {len(rets)} months, {rets.index[0]:%Y-%m} to {rets.index[-1]:%Y-%m} -> {HISTORY_FILE}")
