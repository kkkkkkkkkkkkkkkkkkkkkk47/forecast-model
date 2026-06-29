"""
Forex Factory Calendar Feature Builder
========================================
Downloads the pre-scraped Forex Factory calendar from Hugging Face
(Ehsanrs2/Forex_Factory_Calendar) and engineers event-based features.

Why this matters:
  FX moves cluster heavily around macro data releases and central bank
  decisions. A model that doesn't know "this week is NFP week" will
  consistently misfire on those bars. Adding event dummies and surprise
  direction gives the model awareness of the fundamental news cycle.

Features built (daily frequency, forward-filled between events):
  ── Binary event-week flags (1 in the week of the event) ──
  ev_nfp            : US Non-Farm Payrolls
  ev_us_cpi         : US CPI
  ev_us_ppi         : US PPI
  ev_fomc           : FOMC Statement / Rate Decision
  ev_ism_mfg        : ISM Manufacturing PMI
  ev_ism_svc        : ISM Services PMI
  ev_retail_sales   : US Retail Sales
  ev_uk_cpi         : UK CPI
  ev_boe            : Bank of England rate decision
  ev_ecb            : ECB rate decision
  ev_boj            : Bank of Japan rate decision
  ev_cad_jobs       : Canada Employment Change
  ev_cad_cpi        : Canada CPI
  ev_us_gdp         : US GDP (advance/prelim)

  ── Surprise direction (where Actual & Forecast available) ──
  surp_nfp          : +1 beat, -1 miss, 0 in-line / no data
  surp_us_cpi       : same
  surp_us_ppi       : same
  surp_retail_sales : same
  surp_uk_cpi       : same
  surp_cad_jobs     : same

  ── Risk-off / high-volatility week ──
  high_impact_week  : count of HIGH impact events this week (all currencies)
  usd_high_count    : count of HIGH impact USD events this week

Output: ./data/forexfactory_features.csv
"""

import pandas as pd
import numpy as np
import os
from datasets import load_dataset

OUTPUT_DIR = './data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading Forex Factory calendar from Hugging Face...")
ds = load_dataset('Ehsanrs2/Forex_Factory_Calendar', split='train')
raw = ds.to_pandas()
print(f"  Loaded {len(raw):,} rows")

# -----------------------------------------------------------------------
# Parse and clean
# -----------------------------------------------------------------------
raw['dt'] = pd.to_datetime(raw['DateTime'], utc=True, errors='coerce')
raw['date'] = raw['dt'].dt.tz_localize(None).dt.normalize()
raw = raw.dropna(subset=['date'])
raw = raw[raw['date'] >= '2010-01-01'].copy()

raw['Currency'] = raw['Currency'].str.strip().str.upper()
raw['Impact']   = raw['Impact'].str.strip()
raw['Event']    = raw['Event'].str.strip()

print(f"  After 2010 filter: {len(raw):,} rows")

# -----------------------------------------------------------------------
# Helper: parse numeric value from strings like "12.3%", "-0.4K", "215K"
# -----------------------------------------------------------------------
def parse_num(s):
    if pd.isna(s) or str(s).strip() in ('', 'None', 'nan'):
        return np.nan
    s = str(s).replace('%','').replace('K','000').replace('M','000000').strip()
    try:
        return float(s)
    except:
        return np.nan

raw['actual_n']   = raw['Actual'].apply(parse_num)
raw['forecast_n'] = raw['Forecast'].apply(parse_num)

# -----------------------------------------------------------------------
# Define event → (currency, keyword, flag_name, surprise_name)
# -----------------------------------------------------------------------
EVENTS = [
    # flag_name            currency  keywords (any match)                  surp_name
    ('ev_nfp',            'USD', ['Non-Farm Employment Change'],          'surp_nfp'),
    ('ev_us_cpi',         'USD', ['CPI y/y', 'CPI m/m', 'Core CPI'],     'surp_us_cpi'),
    ('ev_us_ppi',         'USD', ['PPI m/m', 'Core PPI'],                 'surp_us_ppi'),
    ('ev_fomc',           'USD', ['FOMC Statement','Federal Funds Rate',
                                   'FOMC Meeting Minutes'],               None),
    ('ev_ism_mfg',        'USD', ['ISM Manufacturing PMI'],               None),
    ('ev_ism_svc',        'USD', ['ISM Services PMI'],                    None),
    ('ev_retail_sales',   'USD', ['Retail Sales m/m','Core Retail Sales'],'surp_retail_sales'),
    ('ev_us_gdp',         'USD', ['Prelim GDP', 'Advance GDP', 'GDP q/q'],None),
    ('ev_uk_cpi',         'GBP', ['CPI y/y', 'CPI m/m'],                 'surp_uk_cpi'),
    ('ev_boe',            'GBP', ['Official Bank Rate','MPC Rate Vote'],  None),
    ('ev_ecb',            'EUR', ['Main Refinancing Rate',
                                   'Minimum Bid Rate',
                                   'Deposit Facility Rate',
                                   'ECB Press Conference'],               None),
    ('ev_boj',            'JPY', ['BOJ Policy Rate',
                                   'Overnight Call Rate',
                                   'Monetary Policy Statement'],          None),
    ('ev_cad_jobs',       'CAD', ['Employment Change'],                   'surp_cad_jobs'),
    ('ev_cad_cpi',        'CAD', ['CPI m/m', 'CPI y/y',
                                   'Common CPI', 'Median CPI'],           None),
]

# Build calendar index — one row per trading day
cal_idx = pd.date_range(start='2010-01-01', end=raw['date'].max(), freq='B')
cal = pd.DataFrame(0.0, index=cal_idx, columns=
      [e[0] for e in EVENTS] +
      [e[3] for e in EVENTS if e[3]] +
      ['high_impact_week', 'usd_high_count'])
cal.index.name = 'date'

# -----------------------------------------------------------------------
# Fill flags and surprises
# -----------------------------------------------------------------------
hi_impact = raw[raw['Impact'] == 'High Impact Expected'].copy()

for flag, ccy, keywords, surp in EVENTS:
    mask = (raw['Currency'] == ccy) & raw['Event'].str.contains(
        '|'.join(keywords), case=False, regex=True)
    events = raw[mask][['date','actual_n','forecast_n']].copy()

    for _, row in events.iterrows():
        d = row['date']
        # Find the trading-day window for this week (Mon–Fri)
        week_start = d - pd.Timedelta(days=d.weekday())
        week_end   = week_start + pd.Timedelta(days=4)
        week_dates = cal_idx[(cal_idx >= week_start) & (cal_idx <= week_end)]

        cal.loc[week_dates, flag] = 1.0

        # Surprise: actual vs forecast
        if surp and not np.isnan(row['actual_n']) and not np.isnan(row['forecast_n']):
            diff = row['actual_n'] - row['forecast_n']
            surp_val = np.sign(diff) if abs(diff) > 1e-6 else 0.0
            # Only set on the exact release day (if it's a trading day)
            rel_day = cal_idx[cal_idx >= d]
            if len(rel_day):
                cal.loc[rel_day[0], surp] = surp_val

# -----------------------------------------------------------------------
# High-impact event count per week
# -----------------------------------------------------------------------
print("  Computing weekly high-impact counts...")
for d in cal_idx:
    week_start = d - pd.Timedelta(days=d.weekday())
    week_end   = week_start + pd.Timedelta(days=6)
    week_events = hi_impact[(hi_impact['date'] >= week_start) &
                             (hi_impact['date'] <= week_end)]
    cal.loc[d, 'high_impact_week'] = len(week_events)
    cal.loc[d, 'usd_high_count']   = (week_events['Currency'] == 'USD').sum()

# -----------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------
out_path = f'{OUTPUT_DIR}/forexfactory_features.csv'
cal.to_csv(out_path)

print(f"\nSaved → {out_path}")
print(f"Shape : {cal.shape[0]:,} rows × {cal.shape[1]} columns")
print(f"Range : {cal.index.min().date()} to {cal.index.max().date()}")
print(f"\nFeature summary:")
flag_cols  = [e[0] for e in EVENTS]
surp_cols  = [e[3] for e in EVENTS if e[3]]
count_cols = ['high_impact_week', 'usd_high_count']
print(f"  Event flags    : {len(flag_cols)}  {flag_cols}")
print(f"  Surprise dirs  : {len(surp_cols)}  {surp_cols}")
print(f"  Count features : {count_cols}")

print(f"\nEvent frequency (% of weeks with flag=1):")
for c in flag_cols:
    pct = cal[c].mean() * 100
    print(f"  {c:25s}: {pct:.1f}%")

print(f"\nSurprise distribution:")
for c in surp_cols:
    vc = cal[c].value_counts().to_dict()
    print(f"  {c:25s}: beat={vc.get(1.0,0)}  miss={vc.get(-1.0,0)}  "
          f"inline={vc.get(0.0,0)}")
