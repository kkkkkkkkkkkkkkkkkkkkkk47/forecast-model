"""
EIA Weekly Petroleum Data Fetcher
===================================
Downloads three weekly series directly from EIA (no API key needed):
  1. US crude oil commercial stocks (thousand barrels)
  2. US crude oil production        (thousand barrels/day)
  3. US crude oil imports            (thousand barrels/day)

These are the key oil market variables that drive USDCAD and, to a lesser
extent, all USD pairs:
  - Inventory draw  → bullish oil → bearish USDCAD (CAD strengthens)
  - Inventory build → bearish oil → bullish USDCAD
  - Production/import changes shift the longer-term supply picture

Features derived (in feature_engineering_v2.py):
  - wti_inv_chg_1w      : week-over-week inventory change
  - wti_inv_chg_4w      : 4-week rolling inventory change
  - wti_inv_zscore_52w  : z-score vs 52-week average (surprise measure)
  - wti_prod_chg_4w     : production trend
  - wti_import_chg_4w   : import trend

Output: ./data/eia_oil_weekly.csv
"""

import requests
import pandas as pd
import io
import os

OUTPUT_DIR = './data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

EIA_SERIES = {
    'inv'    : 'https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls',   # commercial stocks
    'prod'   : 'https://www.eia.gov/dnav/pet/hist_xls/WCRFPUS2w.xls',   # production
    'imports': 'https://www.eia.gov/dnav/pet/hist_xls/WCEIMUS2w.xls',   # imports
}

print("Fetching EIA weekly petroleum data (no API key required)...")

frames = {}
for name, url in EIA_SERIES.items():
    print(f"  {name}...", end=' ', flush=True)
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        df = pd.read_excel(io.BytesIO(r.content), sheet_name='Data 1', skiprows=2)
        df.columns = ['date', name]
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date']).set_index('date')
        df = df[df.index >= '2010-01-01']
        frames[name] = df
        print(f"done  {len(df):,} rows  [{df.index.min().date()} – {df.index.max().date()}]")
    except Exception as e:
        print(f"FAILED: {e}")

# Merge all series
oil = pd.concat(frames.values(), axis=1)
oil.index.name = 'date'
oil.sort_index(inplace=True)

# Derived features
oil['inv_chg_1w']     = oil['inv'].diff(1)                         # weekly draw/build
oil['inv_chg_4w']     = oil['inv'].diff(4)                         # monthly trend
oil['inv_zscore_52w'] = ((oil['inv'] - oil['inv'].rolling(52).mean())
                         / oil['inv'].rolling(52).std())           # surprise vs seasonal avg
oil['prod_chg_4w']    = oil['prod'].diff(4)
oil['import_chg_4w']  = oil['imports'].diff(4)

out_path = f'{OUTPUT_DIR}/eia_oil_weekly.csv'
oil.to_csv(out_path)

print(f"\nSaved → {out_path}")
print(f"Shape : {oil.shape[0]:,} rows × {oil.shape[1]} columns")
print(f"Range : {oil.index.min().date()} to {oil.index.max().date()}")
print("\nLatest readings:")
print(oil.tail(3).to_string())
