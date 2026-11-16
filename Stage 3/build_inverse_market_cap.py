"""
Calculate an inverse-market-cap benchmark from weekly prices and verified share counts.

Input:
  raw_weekly_prices.csv
  historical_shares.csv (copy historical_shares_template.csv and fill it)

historical_shares.csv columns:
  ticker, available_from, shares_outstanding

available_from must be the date the share count became publicly available
(not merely the financial year-end date). The script carries the latest
publicly available share count forward; it does not use future information.
"""
import pandas as pd
import numpy as np
from pathlib import Path

PRICE_FILE = Path("raw_weekly_prices.csv")
SHARES_FILE = Path("historical_shares.csv")
OUT_DIR = Path("inverse_market_cap_outputs")
TICKERS = [
    "ASHOKLEY.NS", "CUMMINSIND.NS", "FEDERALBNK.NS", "INDHOTEL.NS",
    "IPCALAB.NS", "MARICO.NS", "MPHASIS.NS", "PIIND.NS",
    "TATACOMM.NS", "VOLTAS.NS"
]

prices = pd.read_csv(PRICE_FILE, parse_dates=["Date"])
prices = prices[["Date"] + TICKERS].copy()
prices = prices[(prices["Date"] >= "2017-01-01") & (prices["Date"] <= "2022-12-31")]
prices = prices.melt(id_vars="Date", var_name="ticker", value_name="price")

shares = pd.read_csv(SHARES_FILE)
required = {"ticker", "available_from", "shares_outstanding"}
if not required.issubset(shares.columns):
    raise ValueError(f"historical_shares.csv must contain: {sorted(required)}")
shares["available_from"] = pd.to_datetime(shares["available_from"], errors="coerce")
shares["shares_outstanding"] = pd.to_numeric(shares["shares_outstanding"], errors="coerce")
shares = shares.dropna(subset=["available_from", "shares_outstanding"])
shares = shares[shares["ticker"].isin(TICKERS)].sort_values(["ticker", "available_from"])

if shares.empty:
    raise ValueError("No verified share counts found. Fill historical_shares.csv first.")

merged = []
for ticker in TICKERS:
    p = prices[prices["ticker"] == ticker].sort_values("Date")
    s = shares[shares["ticker"] == ticker][["available_from", "shares_outstanding"]]
    if s.empty:
        raise ValueError(f"Missing historical share-count records for {ticker}")
    m = pd.merge_asof(
        p, s, left_on="Date", right_on="available_from",
        direction="backward"
    )
    if m["shares_outstanding"].isna().any():
        first = m.loc[m["shares_outstanding"].isna(), "Date"].min()
        raise ValueError(f"{ticker} has no share count publicly available by {first.date()}")
    m["market_cap"] = m["price"] * m["shares_outstanding"]
    merged.append(m[["Date", "ticker", "price", "shares_outstanding", "market_cap"]])

long = pd.concat(merged, ignore_index=True)
wide = long.pivot(index="Date", columns="ticker", values="market_cap")
inv = 1.0 / wide
weights = inv.div(inv.sum(axis=1), axis=0)
weights = weights.reset_index().melt(id_vars="Date", var_name="ticker", value_name="weight")
weights["weight_pct"] = weights["weight"] * 100

OUT_DIR.mkdir(exist_ok=True)
long.to_csv(OUT_DIR / "historical_market_caps.csv", index=False)
weights.to_csv(OUT_DIR / "inverse_market_cap_weights.csv", index=False)
print("Created:")
print(OUT_DIR / "historical_market_caps.csv")
print(OUT_DIR / "inverse_market_cap_weights.csv")
print("Weight totals (should be 1.0):")
print(weights.groupby("Date")["weight"].sum().describe())
