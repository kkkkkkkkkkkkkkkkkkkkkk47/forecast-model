"""
FX Price Fetcher (via yfinance)
Pairs: GBPUSD, EURJPY, USDCAD, EURUSD, USDJPY
Timeframe: Daily OHLCV from 2010-01-01 to today
Output: ./data/fx_prices/<PAIR>.csv + ./data/fx_prices_combined.csv

Note: duka library is broken (Dukascopy datafeed endpoint returns errors for all
requests). Switched to yfinance which provides the same daily OHLCV data reliably.
yfinance tickers for FX pairs use the format XXXYYY=X (e.g. EURUSD=X).
"""

import yfinance as yf
import pandas as pd
import os
from datetime import date

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
PAIRS = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
START  = '2010-01-01'
END    = date.today().isoformat()
OUTPUT_DIR = './data/fx_prices'

# yfinance ticker mapping: append =X for FX pairs
YF_TICKER = {pair: f'{pair}=X' for pair in PAIRS}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------------------------
# Download each pair
# -------------------------------------------------------------------
print(f"Downloading daily OHLCV via yfinance")
print(f"Pairs : {PAIRS}")
print(f"Range : {START} to {END}")
print(f"Output: {OUTPUT_DIR}\n")

failed = []
dfs = {}

for pair in PAIRS:
    ticker = YF_TICKER[pair]
    print(f"  Downloading {pair} ({ticker})...", end=' ', flush=True)
    try:
        raw = yf.download(
            ticker,
            start=START,
            end=END,
            interval='1d',
            auto_adjust=True,
            progress=False
        )

        if raw.empty:
            raise ValueError("Empty dataframe returned")

        # yfinance returns MultiIndex columns when downloading a single ticker
        # via download(); flatten them
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [col[0].lower() for col in raw.columns]
        else:
            raw.columns = [c.lower() for c in raw.columns]

        raw.index = pd.to_datetime(raw.index)
        raw.index.name = 'date'
        raw.sort_index(inplace=True)

        # Keep standard OHLCV columns only
        keep = [c for c in ('open', 'high', 'low', 'close', 'volume') if c in raw.columns]
        df = raw[keep].copy()

        # Save individual CSV
        out_path = os.path.join(OUTPUT_DIR, f"{pair}.csv")
        df.to_csv(out_path)

        dfs[pair] = df
        print(f"done  [{df.index.min().date()} to {df.index.max().date()}]  {len(df):,} rows")

    except Exception as e:
        print(f"FAILED: {e}")
        failed.append((pair, str(e)))

print()

# -------------------------------------------------------------------
# Build combined CSV with pair-prefixed columns
# -------------------------------------------------------------------
if dfs:
    combined_parts = []
    for pair, df in dfs.items():
        renamed = df.rename(columns={c: f"{pair.lower()}_{c}" for c in df.columns})
        combined_parts.append(renamed)

    combined = pd.concat(combined_parts, axis=1)
    combined.index.name = 'date'
    combined.sort_index(inplace=True)

    combined_path = './data/fx_prices_combined.csv'
    combined.to_csv(combined_path)

    print(f"Combined saved -> {combined_path}")
    print(f"Shape : {combined.shape[0]:,} rows x {combined.shape[1]} columns")
    print(f"Range : {combined.index.min().date()} to {combined.index.max().date()}")
    print("\nPreview (last 3 rows):")
    print(combined.tail(3).to_string())
else:
    print("No data downloaded.")

if failed:
    print("\nFailed pairs:")
    for pair, err in failed:
        print(f"  {pair}: {err}")
