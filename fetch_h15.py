"""
Federal Reserve H.15 — Selected Interest Rates
================================================
The H.15 release is the Fed's official daily interest rate publication.
It covers the full US yield curve from overnight to 30 years, plus
the effective fed funds rate, prime rate, and SOFR.

Why this improves on what we already have:
  - Our existing FRED data has DFF (daily fed funds) and DGS10 (daily 10y)
    but only monthly series for 2y and other tenors.
  - H.15 gives us the FULL daily yield curve: 1m, 3m, 6m, 1y, 2y, 3y,
    5y, 7y, 10y, 20y, 30y — all at daily frequency.
  - This allows computing PRECISE daily yield curve shape features:
    * 2y-10y spread (most watched recession/policy indicator)
    * 3m-10y spread (Fed's preferred inversion metric)
    * Curve butterfly (5y vs 2y+10y)
    * SOFR-FF spread (banking stress indicator)
    * Daily rate CHANGES (market repricing of Fed path)

These are among the strongest FX predictors — rate differentials and
curve shape drive USD pairs more than almost any other factor.

Sources: All series sourced from FRED (which carries H.15 data daily).
  DFF      — Effective Federal Funds Rate
  DGS1MO   — 1-Month Treasury
  DGS3MO   — 3-Month Treasury  
  DGS6MO   — 6-Month Treasury
  DGS1      — 1-Year Treasury
  DGS2      — 2-Year Treasury
  DGS3      — 3-Year Treasury
  DGS5      — 5-Year Treasury
  DGS7      — 7-Year Treasury
  DGS10     — 10-Year Treasury
  DGS20     — 20-Year Treasury
  DGS30     — 30-Year Treasury
  SOFR      — Secured Overnight Financing Rate
  DPRIME    — Prime Rate

Output: ./data/h15_rates.csv  (daily, 2010–present)
        ./data/h15_features.csv  (derived yield curve features, daily)
"""

import pandas as pd
import numpy as np
import os
from fredapi import Fred

FRED_API_KEY = 'df030e4f191238c75fd7e29a3eedf693'
OUTPUT_DIR   = './data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

fred = Fred(api_key=FRED_API_KEY)

# -----------------------------------------------------------------------
# H.15 series definitions
# -----------------------------------------------------------------------
H15_SERIES = {
    'ff_daily'  : 'DFF',       # Effective Fed Funds Rate (daily)
    'us_1m'     : 'DGS1MO',    # 1-month T-bill
    'us_3m'     : 'DGS3MO',    # 3-month T-bill
    'us_6m'     : 'DGS6MO',    # 6-month T-bill
    'us_1y'     : 'DGS1',      # 1-year Treasury
    'us_2y'     : 'DGS2',      # 2-year Treasury
    'us_3y'     : 'DGS3',      # 3-year Treasury
    'us_5y'     : 'DGS5',      # 5-year Treasury
    'us_7y'     : 'DGS7',      # 7-year Treasury
    'us_10y'    : 'DGS10',     # 10-year Treasury
    'us_20y'    : 'DGS20',     # 20-year Treasury
    'us_30y'    : 'DGS30',     # 30-year Treasury
    'sofr'      : 'SOFR',      # SOFR (post-2018)
    'prime_rate': 'DPRIME',    # Prime Rate
}

# -----------------------------------------------------------------------
# Download
# -----------------------------------------------------------------------
print("Fetching Federal Reserve H.15 daily rates via FRED...")
print(f"Series: {len(H15_SERIES)}\n")

frames = {}
failed = []

for name, sid in H15_SERIES.items():
    try:
        s = fred.get_series(sid, observation_start='2010-01-01')
        s.name = name
        frames[name] = s
        print(f"  ok  {name:12s} ({sid:8s})  {len(s):,} obs  "
              f"[{s.index.min().date()} – {s.index.max().date()}]")
    except Exception as e:
        failed.append((name, sid, str(e)))
        print(f"  ERR {name:12s} ({sid:8s})  {e}")

# -----------------------------------------------------------------------
# Build raw rates DataFrame
# -----------------------------------------------------------------------
raw = pd.DataFrame(frames)
raw.index = pd.to_datetime(raw.index)
raw.index.name = 'date'
raw.sort_index(inplace=True)

# Forward-fill weekends/holidays (rates don't change on non-business days)
raw = raw.resample('B').last().ffill()

raw_path = f'{OUTPUT_DIR}/h15_rates.csv'
raw.to_csv(raw_path)
print(f"\nRaw rates saved → {raw_path}")
print(f"Shape : {raw.shape[0]:,} rows × {raw.shape[1]} columns")
print(f"Range : {raw.index.min().date()} to {raw.index.max().date()}")

# -----------------------------------------------------------------------
# Derive yield curve features
# -----------------------------------------------------------------------
print("\nBuilding yield curve features...")

feat = pd.DataFrame(index=raw.index)

# ── Level features ──────────────────────────────────────────────────
feat['ff_rate']     = raw['ff_daily']
feat['us_2y']       = raw['us_2y']
feat['us_5y']       = raw['us_5y']
feat['us_10y']      = raw['us_10y']
feat['us_30y']      = raw['us_30y']
feat['prime_rate']  = raw['prime_rate']
feat['sofr']        = raw['sofr']

# ── Curve spreads (shape of the yield curve) ──────────────────────
# 2s10s — most watched curve inversion indicator
feat['spread_2s10s']  = raw['us_10y'] - raw['us_2y']
# 3m10y — Fed's preferred inversion metric
feat['spread_3m10y']  = raw['us_10y'] - raw['us_3m']
# 2s5s
feat['spread_2s5s']   = raw['us_5y']  - raw['us_2y']
# 5s30s — long-end steepness
feat['spread_5s30s']  = raw['us_30y'] - raw['us_5y']
# Front-end: ff vs 2y (market pricing of near-term Fed path)
feat['spread_ff_2y']  = raw['us_2y']  - raw['ff_daily']
# SOFR-FF spread (liquidity/banking stress — post 2018)
feat['sofr_ff_spread']= raw['sofr']   - raw['ff_daily']

# ── Curve butterfly (belly cheap/rich vs wings) ──────────────────
# 5y butterfly = 2*5y - 2y - 10y
feat['butterfly_5y']  = 2*raw['us_5y'] - raw['us_2y'] - raw['us_10y']

# ── Daily changes (repricing of Fed expectations) ────────────────
for col in ['us_2y', 'us_5y', 'us_10y', 'ff_daily', 'spread_2s10s',
            'spread_3m10y', 'spread_ff_2y']:
    src = feat[col] if col in feat.columns else raw.get(col)
    if src is not None:
        feat[f'{col}_chg1d'] = src.diff(1)
        feat[f'{col}_chg5d'] = src.diff(5)

# ── Rolling z-scores (normalised positioning relative to recent range)
for col in ['spread_2s10s', 'spread_3m10y', 'spread_ff_2y']:
    mu  = feat[col].rolling(63).mean()
    sig = feat[col].rolling(63).std()
    feat[f'{col}_z63'] = (feat[col] - mu) / (sig + 1e-10)

# ── Inversion flags (binary — is curve inverted?)
feat['curve_inverted_2s10s'] = (feat['spread_2s10s'] < 0).astype(float)
feat['curve_inverted_3m10y'] = (feat['spread_3m10y'] < 0).astype(float)

feat_path = f'{OUTPUT_DIR}/h15_features.csv'
feat.to_csv(feat_path)

print(f"Features saved → {feat_path}")
print(f"Shape : {feat.shape[0]:,} rows × {feat.shape[1]} columns")
print(f"Range : {feat.index.min().date()} to {feat.index.max().date()}")

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
print(f"\nFeature groups:")
level_cols  = [c for c in feat.columns if not any(x in c for x in
               ['spread','chg','butterfly','z63','inverted','sofr_ff'])]
spread_cols = [c for c in feat.columns if 'spread' in c and 'chg' not in c and 'z63' not in c]
change_cols = [c for c in feat.columns if 'chg' in c]
zscore_cols = [c for c in feat.columns if 'z63' in c]
other_cols  = [c for c in feat.columns if c not in level_cols+spread_cols+change_cols+zscore_cols]

print(f"  Level    ({len(level_cols):2d}): {level_cols}")
print(f"  Spreads  ({len(spread_cols):2d}): {spread_cols}")
print(f"  Changes  ({len(change_cols):2d}): {change_cols}")
print(f"  Z-scores ({len(zscore_cols):2d}): {zscore_cols}")
print(f"  Other    ({len(other_cols):2d}): {other_cols}")

print(f"\nLatest values ({feat.index.max().date()}):")
for col in ['ff_rate','us_2y','us_10y','spread_2s10s','spread_3m10y',
            'spread_ff_2y','butterfly_5y','curve_inverted_2s10s']:
    val = feat[col].iloc[-1]
    print(f"  {col:28s}: {val:+.4f}")

if failed:
    print(f"\nFailed series: {failed}")
