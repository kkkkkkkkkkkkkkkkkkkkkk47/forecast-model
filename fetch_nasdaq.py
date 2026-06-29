"""
Nasdaq Data Link — IMF WEO + JODI Oil Data
============================================
Uses the QDL/ODA and QDL/JODI free datatables available with a
Nasdaq Data Link API key.

QDL/ODA — IMF World Economic Outlook database
  Annual forecasts AND actuals for GDP growth, inflation, current account
  for all 5 currency economies (USA, GBR, DEU/EUR, JPN, CAN).

  Why this adds value over FRED:
    - IMF WEO includes FORWARD-LOOKING forecasts (1-3 years ahead).
      These represent market consensus expectations which FX embeds.
    - Current account balance (% GDP) is a fundamental FX valuation metric
      not in our FRED dataset at all.
    - GDP growth differential from IMF is cleaner than FRED's patchy series.

QDL/JODI — Joint Organisations Data Initiative (oil supply/demand)
  Monthly US oil demand and stock change data.
  Complements our weekly EIA inventory data with a demand-side view.

Derived features:
  gdp_growth_diff_<pair>      : IMF GDP growth differential (base - quote)
  inflation_diff_<pair>       : IMF inflation differential
  ca_balance_diff_<pair>      : Current account % GDP differential
  imf_gdp_revision_<ccy>      : Year-over-year IMF forecast revision
  jodi_us_oil_demand_chg      : Monthly US oil demand change
  jodi_us_stock_chg           : Monthly US oil stock change

Output:
  ./data/nasdaq_oda.csv      — raw IMF WEO data (annual)
  ./data/nasdaq_jodi.csv     — raw JODI oil data (monthly)
  ./data/nasdaq_features.csv — derived features (daily, forward-filled)
"""

import requests
import pandas as pd
import numpy as np
import os

NASDAQ_API_KEY = 'z36-G2xzsLWJxjkB1phL'
OUTPUT_DIR     = './data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE_URL = 'https://data.nasdaq.com/api/v3/datatables'

# -----------------------------------------------------------------------
# ODA indicators to pull
# -----------------------------------------------------------------------
ODA_INDICATORS = {
    # Real GDP growth (annual %)
    'usa_gdp_growth' : 'USA_NGDP_RPCH',
    'gbr_gdp_growth' : 'GBR_NGDP_RPCH',
    'deu_gdp_growth' : 'DEU_NGDP_RPCH',  # EUR proxy
    'jpn_gdp_growth' : 'JPN_NGDP_RPCH',
    'can_gdp_growth' : 'CAN_NGDP_RPCH',
    # CPI inflation (annual %)
    'usa_inflation'  : 'USA_PCPIEPCH',
    'gbr_inflation'  : 'GBR_PCPIEPCH',
    'deu_inflation'  : 'DEU_PCPIEPCH',
    'jpn_inflation'  : 'JPN_PCPIEPCH',
    'can_inflation'  : 'CAN_PCPIEPCH',
    # Current account balance (USD bn) — fundamental FX valuation
    'usa_ca_usd'     : 'USA_BCA',
    'gbr_ca_usd'     : 'GBR_BCA',
    'deu_ca_usd'     : 'DEU_BCA',
    'jpn_ca_usd'     : 'JPN_BCA',
    'can_ca_usd'     : 'CAN_BCA',
    # Unemployment rate
    'usa_unemployment': 'USA_LUR',
    'gbr_unemployment': 'GBR_LUR',
    'deu_unemployment': 'DEU_LUR',
    'jpn_unemployment': 'JPN_LUR',
    'can_unemployment': 'CAN_LUR',
    # General government net lending/borrowing (% GDP) — fiscal balance
    'usa_fiscal_gdp' : 'USA_GGXCNL_NGDP',
    'gbr_fiscal_gdp' : 'GBR_GGXCNL_NGDP',
    'deu_fiscal_gdp' : 'DEU_GGXCNL_NGDP',
    'jpn_fiscal_gdp' : 'JPN_GGXCNL_NGDP',
    'can_fiscal_gdp' : 'CAN_GGXCNL_NGDP',
}

def fetch_oda_bulk():
    """Fetch all ODA indicators in one call per indicator."""
    frames = []
    print(f"Fetching {len(ODA_INDICATORS)} IMF WEO series from QDL/ODA...")

    for name, indicator in ODA_INDICATORS.items():
        rows = []
        params = {
            'api_key'         : NASDAQ_API_KEY,
            'indicator'       : indicator,
            'qopts.per_page'  : 200,
            'qopts.columns'   : 'indicator,date,value',
        }
        while True:
            r = requests.get(f'{BASE_URL}/QDL/ODA.json', params=params, timeout=15)
            if r.status_code != 200:
                print(f"  ERR {name} ({indicator}): {r.status_code}")
                break
            d = r.json()['datatable']
            rows.extend(d['data'])
            cursor = r.json().get('meta', {}).get('next_cursor_id')
            if not cursor:
                break
            params['qopts.cursor_id'] = cursor

        if rows:
            df = pd.DataFrame(rows, columns=['indicator', 'date', name])
            df['date'] = pd.to_datetime(df['date'])
            df = df[['date', name]].set_index('date').sort_index()
            frames.append(df)
            print(f"  ok  {name:20s} ({indicator}): {len(df):3d} obs  "
                  f"[{df.index.min().year} – {df.index.max().year}]  "
                  f"latest={df.iloc[-1,0]:.3f}")

    if not frames:
        return pd.DataFrame()

    oda = pd.concat(frames, axis=1)
    oda.index.name = 'date'
    return oda.sort_index()


def fetch_jodi():
    """Fetch monthly US oil demand/supply from QDL/JODI."""
    print(f"\nFetching JODI monthly oil data (USA)...")

    # JODI code for USA oil: TPSDKT = total demand
    # Codes: TPSDKT=demand, TPRDKT=production, TINSDKT=net imports, TCSSTKT=closing stocks
    jodi_codes = {
        'jodi_us_demand'      : 'TPSDKT',
        'jodi_us_production'  : 'TPRDKT',
        'jodi_us_net_imports' : 'TINSDKT',
        'jodi_us_stocks'      : 'TCSSTKT',
    }

    frames = []
    for name, code in jodi_codes.items():
        rows = []
        params = {
            'api_key'        : NASDAQ_API_KEY,
            'country'        : 'USA',
            'energy'         : 'OIL',
            'code'           : code,
            'qopts.per_page' : 500,
            'qopts.columns'  : 'code,country,date,value',
        }
        r = requests.get(f'{BASE_URL}/QDL/JODI.json', params=params, timeout=15)
        if r.status_code != 200:
            print(f"  ERR {name}: {r.status_code}")
            continue
        d = r.json()['datatable']
        if not d['data']:
            print(f"  EMPTY {name}")
            continue
        df = pd.DataFrame(d['data'], columns=['code','country','date','value'])
        df['date'] = pd.to_datetime(df['date'])
        df = df[['date','value']].rename(columns={'value': name}).set_index('date')
        df[name] = pd.to_numeric(df[name], errors='coerce')
        df = df.sort_index()
        frames.append(df)
        print(f"  ok  {name:25s}: {len(df):3d} obs  "
              f"[{df.index.min().date()} – {df.index.max().date()}]  "
              f"latest={df.iloc[-1,0]:.0f}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


# -----------------------------------------------------------------------
# Run downloads
# -----------------------------------------------------------------------
print("=" * 58)
print(" NASDAQ DATA LINK — IMF WEO + JODI")
print("=" * 58)

oda  = fetch_oda_bulk()
jodi = fetch_jodi()

if not oda.empty:
    oda.to_csv(f'{OUTPUT_DIR}/nasdaq_oda.csv')
    print(f"\nODA saved  → {OUTPUT_DIR}/nasdaq_oda.csv  {oda.shape}")

if not jodi.empty:
    jodi.to_csv(f'{OUTPUT_DIR}/nasdaq_jodi.csv')
    print(f"JODI saved → {OUTPUT_DIR}/nasdaq_jodi.csv  {jodi.shape}")

# -----------------------------------------------------------------------
# Build daily features
# -----------------------------------------------------------------------
print("\nBuilding daily features...")

cal_idx = pd.date_range(start='2010-01-01', end=pd.Timestamp.today(), freq='D')
feat    = pd.DataFrame(index=cal_idx)
feat.index.name = 'date'

# ── ODA features (annual → daily forward-fill) ───────────────────────
if not oda.empty:
    oda_daily = oda.reindex(cal_idx).ffill()

    # Per-pair GDP growth differentials (IMF forecast)
    PAIR_GDP = {
        'gbpusd': ('gbr_gdp_growth', 'usa_gdp_growth'),
        'eurusd': ('deu_gdp_growth', 'usa_gdp_growth'),
        'usdjpy': ('usa_gdp_growth', 'jpn_gdp_growth'),
        'usdcad': ('usa_gdp_growth', 'can_gdp_growth'),
        'eurjpy': ('deu_gdp_growth', 'jpn_gdp_growth'),
    }
    for pair, (base, quote) in PAIR_GDP.items():
        base_infl  = base.replace('gdp_growth', 'inflation')
        quote_infl = quote.replace('gdp_growth', 'inflation')
        base_ca    = base.replace('gdp_growth', 'ca_usd')
        quote_ca   = quote.replace('gdp_growth', 'ca_usd')

        if base in oda_daily.columns and quote in oda_daily.columns:
            feat[f'imf_gdp_diff_{pair}']  = oda_daily[base]  - oda_daily[quote]
        if base_infl in oda_daily.columns and quote_infl in oda_daily.columns:
            feat[f'imf_infl_diff_{pair}'] = oda_daily[base_infl]  - oda_daily[quote_infl]
        if base_ca in oda_daily.columns and quote_ca in oda_daily.columns:
            feat[f'imf_ca_diff_{pair}']   = oda_daily[base_ca] - oda_daily[quote_ca]

    # Year-over-year IMF GDP revision (signal: IMF upgrading/downgrading outlook)
    for ccy in ['usa','gbr','deu','jpn','can']:
        col = f'{ccy}_gdp_growth'
        if col in oda_daily.columns:
            feat[f'imf_{ccy}_gdp']     = oda_daily[col]
        ca_col = f'{ccy}_ca_usd'
        if ca_col in oda_daily.columns:
            feat[f'imf_{ccy}_ca']      = oda_daily[ca_col]
        fi_col = f'{ccy}_fiscal_gdp'
        if fi_col in oda_daily.columns:
            feat[f'imf_{ccy}_fiscal']  = oda_daily[fi_col]

# ── JODI features (monthly → daily forward-fill) ─────────────────────
if not jodi.empty:
    jodi_daily = jodi.reindex(cal_idx).ffill()

    # Month-over-month changes (supply/demand shocks)
    if 'jodi_us_demand' in jodi_daily:
        feat['jodi_us_demand']         = jodi_daily['jodi_us_demand']
        feat['jodi_us_demand_chg1m']   = jodi_daily['jodi_us_demand'].diff(30)
        feat['jodi_us_demand_chg3m']   = jodi_daily['jodi_us_demand'].diff(90)
    if 'jodi_us_stocks' in jodi_daily:
        feat['jodi_us_stocks']         = jodi_daily['jodi_us_stocks']
        feat['jodi_us_stocks_chg1m']   = jodi_daily['jodi_us_stocks'].diff(30)
        feat['jodi_us_stocks_zscore']  = ((jodi_daily['jodi_us_stocks']
                                          - jodi_daily['jodi_us_stocks'].rolling(365).mean())
                                         / jodi_daily['jodi_us_stocks'].rolling(365).std())
    if 'jodi_us_net_imports' in jodi_daily:
        feat['jodi_us_net_imports']    = jodi_daily['jodi_us_net_imports']
        feat['jodi_us_imports_chg3m']  = jodi_daily['jodi_us_net_imports'].diff(90)

# Filter to study period
feat = feat[feat.index >= '2015-01-01']

out_path = f'{OUTPUT_DIR}/nasdaq_features.csv'
feat.to_csv(out_path)

print(f"\nFeatures saved → {out_path}")
print(f"Shape  : {feat.shape[0]:,} rows × {feat.shape[1]} columns")
print(f"Range  : {feat.index.min().date()} to {feat.index.max().date()}")
print(f"NaN%%  : {feat.isna().mean().mean():.1%}")

print(f"\nFeature breakdown:")
gdp_diff  = [c for c in feat.columns if 'imf_gdp_diff' in c]
infl_diff = [c for c in feat.columns if 'imf_infl_diff' in c]
ca_diff   = [c for c in feat.columns if 'imf_ca_diff' in c]
ccy_level = [c for c in feat.columns if c.startswith('imf_') and not any(x in c for x in ['diff'])]
jodi_cols = [c for c in feat.columns if 'jodi_' in c]

print(f"  IMF GDP growth diffs   : {len(gdp_diff)}  {gdp_diff}")
print(f"  IMF inflation diffs    : {len(infl_diff)}  {infl_diff}")
print(f"  IMF current acct diffs : {len(ca_diff)}  {ca_diff}")
print(f"  IMF country levels     : {len(ccy_level)}")
print(f"  JODI oil supply/demand : {len(jodi_cols)}  {jodi_cols}")
print(f"  Total                  : {feat.shape[1]}")

print(f"\nSample latest values:")
for col in gdp_diff + ca_diff[:3] + jodi_cols[:3]:
    if col in feat.columns:
        v = feat[col].dropna()
        if len(v):
            print(f"  {col:35s}: {v.iloc[-1]:+.3f}  (as of {v.index[-1].date()})")
