"""
Alpha Vantage Data Fetcher — Commodity Prices
===============================================
Free tier (25 req/day) accessible endpoints for our model:

  FREE:
    Brent crude oil    (daily, 1987–present)   → global oil benchmark
    Natural gas        (daily, 1997–present)   → energy/CAD signal
    Copper             (monthly, 1992–present) → global growth proxy
    Durables orders    (monthly, 1992–present) → US manufacturing demand

  PREMIUM (not available on free tier):
    News sentiment with date filters  → requires paid plan
    FX intraday (60min)               → requires paid plan
    Treasury yields                   → requires paid plan
    Retail sales                      → requires paid plan

Why these commodities add value:
  - Brent (not WTI) is the global benchmark that drives EUR and GBP flows
    from energy-importing economies. We have WTI from FRED/EIA but not Brent.
  - Natural gas: Canada is a major exporter → CAD signal beyond WTI
  - Copper: strongest single commodity indicator of global growth expectations,
    especially China. Drives risk-on pairs (EURUSD, EURJPY) via risk appetite.
  - Durables orders: leading indicator of US capex/investment cycle, not in FRED.

Output: ./data/av_commodities.csv
        ./data/av_features.csv
"""

import requests
import pandas as pd
import numpy as np
import os
import json

AV_KEY     = '7OQGEZ3WJYOCBB0I'
OUTPUT_DIR = './data'
CACHE_DIR  = './data/av_cache'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR,  exist_ok=True)

BASE_URL = 'https://www.alphavantage.co/query'

# -----------------------------------------------------------------------
# Fetch commodities (4 calls — well within 25/day limit)
# -----------------------------------------------------------------------
COMMODITY_CALLS = [
    ('brent_oil',   {'function': 'BRENT',       'interval': 'daily'}),
    ('natural_gas', {'function': 'NATURAL_GAS', 'interval': 'daily'}),
    ('copper',      {'function': 'COPPER',      'interval': 'monthly'}),
    ('durables',    {'function': 'DURABLES'}),
]

print("=" * 55)
print(" ALPHA VANTAGE — Commodity Prices")
print("=" * 55)
print(f"Fetching {len(COMMODITY_CALLS)} free commodity series...")

frames = {}
for name, params in COMMODITY_CALLS:
    cache_f = f'{CACHE_DIR}/commodity_{name}.json'

    if os.path.exists(cache_f):
        with open(cache_f) as f:
            d = json.load(f)
        # Validate cache — reject if it contains an error response
        if 'Information' in d or 'Note' in d or 'Error Message' in d:
            os.remove(cache_f)
            d = None
        else:
            print(f"  {name:15s}: loaded from cache")
    else:
        d = None

    if d is None:
        r = requests.get(BASE_URL, params={**params, 'apikey': AV_KEY}, timeout=20)
        d = r.json()
        if 'Information' in d or 'Note' in d:
            msg = d.get('Information', d.get('Note', ''))
            print(f"  {name:15s}: RATE LIMITED — run again tomorrow. ({msg[:50]})")
            continue
        # Only cache valid responses
        with open(cache_f, 'w') as f:
            json.dump(d, f)

    if isinstance(d.get('data'), list) and d['data']:
        df = pd.DataFrame(d['data'])
        df['date']  = pd.to_datetime(df['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df.dropna(subset=['value'])
        df = df.set_index('date')[['value']].rename(columns={'value': name})
        df = df[df.index >= '2010-01-01'].sort_index()
        frames[name] = df
        print(f"  {name:15s}: {len(df):,} obs  "
              f"[{df.index.min().date()} – {df.index.max().date()}]  "
              f"latest={df[name].iloc[-1]:.2f}")
    else:
        print(f"  {name:15s}: unexpected response keys={list(d.keys())}")

if not frames:
    print("No data fetched.")
    exit(1)

# Save raw
comm = pd.concat(frames.values(), axis=1).sort_index()
comm.to_csv(f'{OUTPUT_DIR}/av_commodities.csv')
print(f"\nRaw saved → {OUTPUT_DIR}/av_commodities.csv  {comm.shape}")

# -----------------------------------------------------------------------
# Build daily features
# -----------------------------------------------------------------------
print("\nBuilding daily features...")

cal_idx = pd.date_range(start='2010-01-01', end=pd.Timestamp.today(), freq='D')
feat    = pd.DataFrame(index=cal_idx)
feat.index.name = 'date'

cm = comm.reindex(cal_idx).ffill()

# Brent crude
if 'brent_oil' in cm.columns:
    feat['av_brent']        = cm['brent_oil']
    feat['av_brent_ret5']   = np.log(cm['brent_oil'] / cm['brent_oil'].shift(5))
    feat['av_brent_ret21']  = np.log(cm['brent_oil'] / cm['brent_oil'].shift(21))
    feat['av_brent_z63']    = ((cm['brent_oil'] - cm['brent_oil'].rolling(63).mean())
                               / (cm['brent_oil'].rolling(63).std() + 1e-10))
    # Brent-WTI spread proxy (Brent vs itself lagged — directional signal)
    # Actual spread needs WTI from FRED; we provide Brent level features here
    feat['av_brent_chg5']   = cm['brent_oil'].diff(5)
    feat['av_brent_chg21']  = cm['brent_oil'].diff(21)

# Natural gas
if 'natural_gas' in cm.columns:
    feat['av_natgas']       = cm['natural_gas']
    feat['av_natgas_ret5']  = np.log(cm['natural_gas'] / cm['natural_gas'].shift(5))
    feat['av_natgas_ret21'] = np.log(cm['natural_gas'] / cm['natural_gas'].shift(21))
    feat['av_natgas_z63']   = ((cm['natural_gas'] - cm['natural_gas'].rolling(63).mean())
                               / (cm['natural_gas'].rolling(63).std() + 1e-10))

# Copper — global growth proxy
if 'copper' in cm.columns:
    feat['av_copper']       = cm['copper']
    feat['av_copper_ret21'] = np.log(cm['copper'] / cm['copper'].shift(21))
    feat['av_copper_ret63'] = np.log(cm['copper'] / cm['copper'].shift(63))
    feat['av_copper_z63']   = ((cm['copper'] - cm['copper'].rolling(63).mean())
                               / (cm['copper'].rolling(63).std() + 1e-10))

# Durables orders — US manufacturing demand
if 'durables' in cm.columns:
    feat['av_durables_chg1m']  = cm['durables'].diff(30)
    feat['av_durables_chg3m']  = cm['durables'].diff(90)
    feat['av_durables_ret3m']  = np.log(cm['durables'] / cm['durables'].shift(90))

# Restrict to study period
feat = feat[feat.index >= '2015-01-01']

feat.to_csv(f'{OUTPUT_DIR}/av_features.csv')

print(f"Features saved → {OUTPUT_DIR}/av_features.csv")
print(f"Shape  : {feat.shape[0]:,} rows × {feat.shape[1]} columns")
print(f"Range  : {feat.index.min().date()} to {feat.index.max().date()}")
print(f"NaN%%  : {feat.isna().mean().mean():.1%}")

print(f"\nAll features:")
for col in feat.columns:
    v = feat[col].dropna()
    print(f"  {col:30s}: {len(v):,} obs  latest={v.iloc[-1]:+.4f}  ({v.index[-1].date()})")
