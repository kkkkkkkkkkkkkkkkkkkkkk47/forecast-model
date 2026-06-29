"""
FRED Data Fetcher for FX Forecast Model
Pairs: GBPUSD, EURJPY, USDCAD, EURUSD, USDJPY
"""

from fredapi import Fred
import pandas as pd

FRED_API_KEY = 'df030e4f191238c75fd7e29a3eedf693'
fred = Fred(api_key=FRED_API_KEY)

# -------------------------------------------------------------------
# Series definitions
# All series relevant to the 5 currency legs: USD, EUR, GBP, JPY, CAD
# -------------------------------------------------------------------
series_map = {
    # --- Central Bank Policy Rates ---
    'us_fed_funds_rate':    'DFF',                  # Fed Funds Rate (daily)
    'ecb_deposit_rate':     'ECBDFR',               # ECB Deposit Facility Rate
    'uk_boe_rate':          'BOERUKM',              # Bank of England Base Rate
    'jp_policy_rate':       'IRSTCI01JPM156N',      # Japan short-term rate (monthly)
    'ca_policy_rate':       'IRSTCI01CAM156N',      # Canada short-term rate (monthly)

    # --- 10-Year Government Bond Yields ---
    'us_10y_yield':         'DGS10',                # US 10yr Treasury (daily)
    'uk_10y_yield':         'IRLTLT01GBM156N',      # UK 10yr Gilt
    'de_10y_yield':         'IRLTLT01DEM156N',      # Germany 10yr Bund (EUR proxy)
    'jp_10y_yield':         'IRLTLT01JPM156N',      # Japan 10yr JGB
    'ca_10y_yield':         'IRLTLT01CAM156N',      # Canada 10yr

    # --- 2-Year Government Bond Yields (rate expectations) ---
    'us_2y_yield':          'DGS2',                 # US 2yr Treasury (daily)
    'uk_2y_yield':          'IRLTST01GBM156N',      # UK 2yr
    'de_2y_yield':          'IRLTST01DEM156N',      # Germany 2yr

    # --- CPI Inflation ---
    'us_cpi':               'CPIAUCSL',             # US CPI All Items
    'uk_cpi':               'GBRCPIALLMINMEI',      # UK CPI
    'eu_cpi':               'CP0000EZ19M086NEST',   # Eurozone CPI
    'jp_cpi':               'JPNCPIALLMINMEI',      # Japan CPI
    'ca_cpi':               'CANCPIALLMINMEI',      # Canada CPI

    # --- GDP Growth ---
    'us_gdp':               'GDP',                  # US GDP (quarterly)
    'uk_gdp':               'CLVMNACSCAB1GQUK',    # UK GDP
    'eu_gdp':               'CLVMNACSCAB1GQEA19',  # Eurozone GDP
    'jp_gdp':               'JPNRGDPEXP',           # Japan GDP
    'ca_gdp':               'CLVMNACSCAB1GQCA',    # Canada GDP

    # --- Unemployment ---
    'us_unemployment':      'UNRATE',               # US Unemployment Rate
    'uk_unemployment':      'LRHUTTTTGBM156S',      # UK Unemployment
    'eu_unemployment':      'LRHUTTTTEZM156S',      # Eurozone Unemployment
    'jp_unemployment':      'LRHUTTTTJPM156S',      # Japan Unemployment
    'ca_unemployment':      'LRHUTTTTCAM156S',      # Canada Unemployment

    # --- Trade Balance ---
    'us_trade_balance':     'BOPGSTB',              # US Trade Balance
    'ca_trade_balance':     'XTEXVA01CAM667S',      # Canada Trade Balance (exports proxy)

    # --- Oil (key driver for USD/CAD) ---
    'wti_crude_oil':        'DCOILWTICO',           # WTI Crude Oil Price Daily

    # --- USD Broad Index ---
    'usd_broad_index':      'DTWEXBGS',             # USD Broad Real Effective Exchange Rate
    'usd_nominal_index':    'DTWEXAFEGS',           # USD Nominal Broad Exchange Rate

    # --- VIX (risk sentiment proxy — important for EUR/JPY) ---
    'vix':                  'VIXCLS',               # CBOE VIX (daily)

    # --- US Economic Surprise / PMI proxy ---
    'us_ism_mfg':           'MANEMP',               # Manufacturing Employment proxy
    'us_retail_sales':      'RSAFS',                # US Retail Sales
}

# -------------------------------------------------------------------
# Download
# -------------------------------------------------------------------
print(f"Fetching {len(series_map)} series from FRED...\n")

results = {}
failed = []

for name, series_id in series_map.items():
    try:
        s = fred.get_series(series_id)
        results[name] = s
        print(f"  ok  {name:30s}  ({series_id})  — {len(s):,} obs  [{s.index.min().date()} to {s.index.max().date()}]")
    except Exception as e:
        failed.append((name, series_id, str(e)))
        print(f"  FAILED  {name:30s}  ({series_id})  — {e}")

print(f"\n--- Summary: {len(results)} downloaded, {len(failed)} failed ---\n")

# -------------------------------------------------------------------
# Build DataFrame and save
# -------------------------------------------------------------------
df = pd.DataFrame(results)
df.index = pd.to_datetime(df.index)
df.index.name = 'date'
df.sort_index(inplace=True)

import os
os.makedirs('./data', exist_ok=True)
output_path = './data/fred_macro_data.csv'
df.to_csv(output_path)
print(f"Saved -> {output_path}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Date range: {df.index.min().date()} to {df.index.max().date()}")
print("\nPreview (last 5 rows, first 8 columns):")
print(df.iloc[-5:, :8].to_string())

if failed:
    print("\nFailed series:")
    for name, sid, err in failed:
        print(f"  {name} ({sid}): {err}")
