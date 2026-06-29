"""
CFTC Commitments of Traders (COT) Fetcher
------------------------------------------
Uses the CFTC "Traders in Financial Futures" (TFF) Futures-Only report.
This report breaks FX positioning into:
  - Dealer/Intermediary      (banks, swap dealers)
  - Asset Manager/Inst.      (pension funds, mutual funds)
  - Leveraged Money          (hedge funds — most useful for FX forecasting)
  - Other Reportable
  - Non-Reportable (small traders)

Downloads annual zip files from CFTC for 2010–present.
Filters for 4 CME FX contracts that cover all 5 pairs:
  EURO FX, BRITISH POUND, JAPANESE YEN, CANADIAN DOLLAR

Output:
  ./data/cot_raw.csv       — stacked, all rows for the 4 contracts
  ./data/cot_fx_clean.csv  — wide format, one row per week, prefixed columns

Note on EURJPY: no direct CME contract.
  Use EUR net positioning + JPY net positioning as a proxy.
  A long EUR / short JPY position → bullish EURJPY signal.
"""

import requests
import zipfile
import io
import pandas as pd
import os
from datetime import date

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
OUTPUT_DIR  = './data'
START_YEAR  = 2010
END_YEAR    = date.today().year

# CFTC Financial Futures (TFF) annual zip
BASE_URL = 'https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip'
TXT_FILE = 'FinFutYY.txt'

# Contracts to keep (as they appear in Market_and_Exchange_Names)
TARGET_CONTRACTS = {
    'EURO FX - CHICAGO MERCANTILE EXCHANGE'                  : 'eurusd',
    'BRITISH POUND - CHICAGO MERCANTILE EXCHANGE'            : 'gbpusd',
    'BRITISH POUND STERLING - CHICAGO MERCANTILE EXCHANGE'   : 'gbpusd',  # pre-2022 name
    'JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE'             : 'usdjpy',
    'CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE'          : 'usdcad',
}

# Columns to extract and their clean names
COLS_KEEP = {
    'Market_and_Exchange_Names'        : 'contract_name',
    'Report_Date_as_YYYY-MM-DD'        : 'date',
    'Open_Interest_All'                : 'open_interest',
    # Leveraged Money (hedge funds) — primary signal
    'Lev_Money_Positions_Long_All'     : 'lev_long',
    'Lev_Money_Positions_Short_All'    : 'lev_short',
    'Change_in_Lev_Money_Long_All'     : 'chg_lev_long',
    'Change_in_Lev_Money_Short_All'    : 'chg_lev_short',
    'Pct_of_OI_Lev_Money_Long_All'     : 'pct_lev_long',
    'Pct_of_OI_Lev_Money_Short_All'    : 'pct_lev_short',
    # Asset Managers (institutional flow)
    'Asset_Mgr_Positions_Long_All'     : 'am_long',
    'Asset_Mgr_Positions_Short_All'    : 'am_short',
    'Change_in_Asset_Mgr_Long_All'     : 'chg_am_long',
    'Change_in_Asset_Mgr_Short_All'    : 'chg_am_short',
    'Pct_of_OI_Asset_Mgr_Long_All'     : 'pct_am_long',
    'Pct_of_OI_Asset_Mgr_Short_All'    : 'pct_am_short',
    # Dealers (banks/intermediaries)
    'Dealer_Positions_Long_All'        : 'dealer_long',
    'Dealer_Positions_Short_All'       : 'dealer_short',
    # Non-reportable (small traders)
    'NonRept_Positions_Long_All'       : 'nonrept_long',
    'NonRept_Positions_Short_All'      : 'nonrept_short',
    # Week-over-week OI change
    'Change_in_Open_Interest_All'      : 'chg_oi',
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------------------------
# Download and parse each year
# -------------------------------------------------------------------
print(f"Fetching CFTC TFF Futures-Only COT ({START_YEAR}–{END_YEAR})")
print(f"Contracts: {list(TARGET_CONTRACTS.values())}\n")

all_frames = []

for year in range(START_YEAR, END_YEAR + 1):
    url = BASE_URL.format(year=year)
    print(f"  {year}...", end=' ', flush=True)

    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 404:
            print("not yet available")
            continue
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            with z.open(TXT_FILE) as f:
                df_year = pd.read_csv(f, low_memory=False)

        # Filter to our 4 FX contracts
        df_fx = df_year[
            df_year['Market_and_Exchange_Names'].isin(TARGET_CONTRACTS.keys())
        ].copy()

        if df_fx.empty:
            print("0 rows")
            continue

        # Select and rename columns
        available = {k: v for k, v in COLS_KEEP.items() if k in df_fx.columns}
        df_fx = df_fx[list(available.keys())].rename(columns=available)

        all_frames.append(df_fx)
        print(f"{len(df_fx):,} rows")

    except Exception as e:
        print(f"ERROR: {e}")

# -------------------------------------------------------------------
# Combine and clean
# -------------------------------------------------------------------
if not all_frames:
    print("\nNo data downloaded.")
    exit(1)

print(f"\nCombining {len(all_frames)} yearly files...")
df = pd.concat(all_frames, ignore_index=True)

df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['pair'] = df['contract_name'].map(TARGET_CONTRACTS)

# Compute net positions
df['lev_net']    = df['lev_long']    - df['lev_short']
df['am_net']     = df['am_long']     - df['am_short']
df['dealer_net'] = df['dealer_long'] - df['dealer_short']

df.sort_values(['pair', 'date'], inplace=True)
df.reset_index(drop=True, inplace=True)

# -------------------------------------------------------------------
# Save raw stacked CSV
# -------------------------------------------------------------------
raw_path = os.path.join(OUTPUT_DIR, 'cot_raw.csv')
df.to_csv(raw_path, index=False)
print(f"\nRaw saved   -> {raw_path}")
print(f"Shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Pairs : {df['pair'].unique().tolist()}")
print(f"Range : {df['date'].min().date()} to {df['date'].max().date()}")

# -------------------------------------------------------------------
# Pivot to wide format
# -------------------------------------------------------------------
print("\nBuilding wide format...")

numeric_cols = [c for c in df.columns if c not in ('date', 'contract_name', 'pair')]

wide_parts = []
for pair in ['eurusd', 'gbpusd', 'usdjpy', 'usdcad']:
    sub = df[df['pair'] == pair][['date'] + numeric_cols].set_index('date').copy()
    sub.columns = [f"{pair}_cot_{c}" for c in sub.columns]
    wide_parts.append(sub)

wide = pd.concat(wide_parts, axis=1).sort_index()
wide.index.name = 'date'

# Remove duplicate dates (keep last)
wide = wide[~wide.index.duplicated(keep='last')]

clean_path = os.path.join(OUTPUT_DIR, 'cot_fx_clean.csv')
wide.to_csv(clean_path)

print(f"Wide saved  -> {clean_path}")
print(f"Shape : {wide.shape[0]:,} rows x {wide.shape[1]} columns")
print(f"Range : {wide.index.min().date()} to {wide.index.max().date()}")
print("\nPreview (last 3 rows, first 8 columns):")
print(wide.iloc[-3:, :8].to_string())

# -------------------------------------------------------------------
# Quick sanity check — latest EURUSD positioning
# -------------------------------------------------------------------
latest = df[df['pair'] == 'eurusd'].sort_values('date').tail(1)
print("\nLatest EURUSD positioning (hedge funds):")
print(f"  Date        : {latest['date'].values[0]}")
print(f"  Lev Long    : {int(latest['lev_long'].values[0]):,}")
print(f"  Lev Short   : {int(latest['lev_short'].values[0]):,}")
print(f"  Lev Net     : {int(latest['lev_net'].values[0]):,}")

print("\nDone.")
