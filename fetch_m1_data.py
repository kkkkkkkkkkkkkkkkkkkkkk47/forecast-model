"""
Download M1 (1-minute) FX data from Histdata.com
Pairs: GBPUSD, EURJPY, USDCAD, EURUSD, USDJPY
Years: 2014 – 2025 (full years) + 2026 months 1–6
Output: ./data/m1_raw/<PAIR>_M1_<YEAR>.zip  (raw ZIPs)
        ./data/m1_hourly/<PAIR>_1H.csv       (resampled to 1H OHLCV)
        ./data/m1_15min/<PAIR>_15M.csv       (resampled to 15M OHLCV)
"""

import os, zipfile, io, time
import pandas as pd
from datetime import date
from histdata import download_hist_data as dl
from histdata.api import Platform as P, TimeFrame as TF

PAIRS     = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCAD', 'EURJPY']
START_YR  = 2014
END_YR    = 2026
END_MONTH = 6   # June 2026 (up to June 24)
RAW_DIR   = './data/m1_raw'
H1_DIR    = './data/m1_hourly'
M15_DIR   = './data/m1_15min'

for d in [RAW_DIR, H1_DIR, M15_DIR]:
    os.makedirs(d, exist_ok=True)

COLS = ['datetime', 'open', 'high', 'low', 'close', 'volume']

def parse_zip(zip_path: str) -> pd.DataFrame:
    """Read a Histdata ZIP and return a clean DataFrame."""
    with zipfile.ZipFile(zip_path) as z:
        csv_name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, sep=';', header=None, names=COLS)
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y%m%d %H%M%S')
    df.set_index('datetime', inplace=True)
    df = df[['open','high','low','close','volume']].astype(float)
    df.sort_index(inplace=True)
    return df


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    return df.resample(rule).agg({
        'open' : 'first',
        'high' : 'max',
        'low'  : 'min',
        'close': 'last',
        'volume': 'sum',
    }).dropna(subset=['open'])


# -----------------------------------------------------------------------
# Download loop
# -----------------------------------------------------------------------
print("=" * 60)
print(" Downloading M1 FX data from Histdata.com")
print(f" Pairs: {PAIRS}")
print(f" Years: {START_YR}–{END_YR}")
print("=" * 60)

for pair in PAIRS:
    print(f"\n  {pair}")
    pair_frames = []

    for year in range(START_YR, END_YR + 1):
        is_current_year = (year == END_YR)

        if is_current_year:
            # Current year: download month by month
            for month in range(1, END_MONTH + 1):
                zip_name = f'{pair}_M1_{year}_{month:02d}.zip'
                zip_path = os.path.join(RAW_DIR, zip_name)

                if os.path.exists(zip_path):
                    print(f"    {year}-{month:02d}: cached", end=' ')
                else:
                    print(f"    {year}-{month:02d}: downloading...", end=' ')
                    try:
                        result = dl(year=str(year), month=str(month),
                                    pair=pair.lower(),
                                    platform=P.GENERIC_ASCII,
                                    time_frame=TF.ONE_MINUTE,
                                    output_directory=RAW_DIR)
                        # Rename to our convention
                        default_name = os.path.join(RAW_DIR,
                            f'DAT_ASCII_{pair}_M1_{year}{month:02d}.zip')
                        if os.path.exists(default_name):
                            os.rename(default_name, zip_path)
                        time.sleep(1.5)
                    except Exception as e:
                        print(f"FAILED: {e}")
                        continue

                try:
                    df = parse_zip(zip_path)
                    # Clip to June 24, 2026
                    if year == 2026 and month == 6:
                        df = df[df.index.date <= date(2026, 6, 24)]
                    pair_frames.append(df)
                    print(f"{len(df):,} rows")
                except Exception as e:
                    print(f"parse error: {e}")
        else:
            # Past year: single annual ZIP
            zip_name = f'{pair}_M1_{year}.zip'
            zip_path = os.path.join(RAW_DIR, zip_name)

            if os.path.exists(zip_path):
                print(f"    {year}: cached", end=' ')
            else:
                print(f"    {year}: downloading...", end=' ')
                try:
                    result = dl(year=str(year), month=None,
                                pair=pair.lower(),
                                platform=P.GENERIC_ASCII,
                                time_frame=TF.ONE_MINUTE,
                                output_directory=RAW_DIR)
                    default_name = os.path.join(RAW_DIR,
                        f'DAT_ASCII_{pair}_M1_{year}.zip')
                    if os.path.exists(default_name):
                        os.rename(default_name, zip_path)
                    time.sleep(1.5)
                except Exception as e:
                    print(f"FAILED: {e}")
                    continue

            try:
                df = parse_zip(zip_path)
                pair_frames.append(df)
                print(f"{len(df):,} rows")
            except Exception as e:
                print(f"parse error: {e}")

    if not pair_frames:
        print(f"  No data for {pair}")
        continue

    # Combine all years
    full = pd.concat(pair_frames).sort_index()
    full = full[~full.index.duplicated(keep='last')]
    print(f"  Total M1 rows: {len(full):,}  [{full.index.min()} to {full.index.max()}]")

    # Resample to 1H and 15M
    h1  = resample_ohlcv(full, '1H')
    m15 = resample_ohlcv(full, '15T')

    h1_path  = os.path.join(H1_DIR,  f'{pair}_1H.csv')
    m15_path = os.path.join(M15_DIR, f'{pair}_15M.csv')

    h1.to_csv(h1_path)
    m15.to_csv(m15_path)

    print(f"  1H  saved: {h1_path}  ({len(h1):,} rows)")
    print(f"  15M saved: {m15_path}  ({len(m15):,} rows)")

print("\n\nAll downloads complete.")
print(f"1H  data: {H1_DIR}/")
print(f"15M data: {M15_DIR}/")
