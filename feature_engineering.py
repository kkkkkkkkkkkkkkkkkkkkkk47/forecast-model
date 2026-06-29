"""
Feature Engineering Pipeline
==============================
Merges FRED macro data, FX daily OHLCV, and CFTC COT positioning into a
single feature matrix per pair. All rolling windows run on trading days only
to avoid NaN gaps from weekends breaking indicators.

Output: ./data/features/features_<PAIR>.csv (one file per pair)

Feature groups:
  1. Price / Technical  — returns, vol, ATR, RSI, MACD, Bollinger, rolling range
  2. Macro fundamentals — rate diffs, yield diffs, curve slope, CPI/GDP/unemp diffs,
                          VIX, USD index, WTI oil
  3. COT positioning    — leveraged money net, asset manager net, z-scores,
                          week-over-week changes
  4. Target             — forward 5-day log return + direction label (1=up, 0=down)

No lookahead: all features use only data available at close of day T.
"""

import pandas as pd
import numpy as np
import os

OUTPUT_DIR = './data/features'
os.makedirs(OUTPUT_DIR, exist_ok=True)

PAIRS    = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
HORIZON  = 5    # forecast horizon in trading days (~1 week)
SHORT_WIN = 5
MED_WIN   = 21
LONG_WIN  = 63
COT_Z_WIN = 52  # COT z-score window in trading days

# -----------------------------------------------------------------------
# Load raw data
# -----------------------------------------------------------------------
print("Loading raw data...")

fred = pd.read_csv('./data/fred_macro_data.csv',    index_col='date', parse_dates=True)
fx   = pd.read_csv('./data/fx_prices_combined.csv', index_col='date', parse_dates=True)
cot  = pd.read_csv('./data/cot_fx_clean.csv',       index_col='date', parse_dates=True)

# Build a daily calendar from 2015 onwards; forward-fill sparse series
STUDY_START = '2015-01-01'
cal_idx     = pd.date_range(start=STUDY_START, end=fx.index.max(), freq='D')
fred_daily  = fred.reindex(cal_idx).ffill()
cot_daily   = cot.reindex(cal_idx).ffill()

print(f"  Calendar days : {len(cal_idx):,}")
print(f"  FRED cols     : {fred.shape[1]}")
print(f"  COT cols      : {cot.shape[1]}")
print(f"  FX pairs      : {len(PAIRS)}")


# -----------------------------------------------------------------------
# Helper functions (all operate on trading-day series)
# -----------------------------------------------------------------------

def rsi(s, window=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(window).mean()
    l = (-d.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def atr(hi, lo, cl, window=14):
    tr = pd.concat([(hi - lo),
                    (hi - cl.shift()).abs(),
                    (lo - cl.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def macd_features(s, fast=12, slow=26, sig=9):
    ef = s.ewm(span=fast,  adjust=False).mean()
    es = s.ewm(span=slow,  adjust=False).mean()
    ml = ef - es
    sl = ml.ewm(span=sig,  adjust=False).mean()
    return ml, sl, ml - sl


def bollinger(s, window=20):
    m = s.rolling(window).mean()
    sd = s.rolling(window).std()
    width = (4 * sd) / m.replace(0, np.nan)        # (upper-lower)/mid
    pct_b = (s - (m - 2*sd)) / (4*sd + 1e-10)
    return width, pct_b


def rolling_zscore(s, window):
    return (s - s.rolling(window).mean()) / (s.rolling(window).std() + 1e-10)


# -----------------------------------------------------------------------
# Pair-level macro configuration
# -----------------------------------------------------------------------
PAIR_MACRO = {
    'GBPUSD': dict(
        base_rate='uk_boe_rate',       quote_rate='us_fed_funds_rate',
        base_10y='uk_10y_yield',       quote_10y='us_10y_yield',
        base_2y='uk_2y_yield',         quote_2y='us_2y_yield',
        base_cpi='uk_cpi',             quote_cpi='us_cpi',
        base_gdp='uk_gdp',             quote_gdp='us_gdp',
        base_unemp='uk_unemployment',  quote_unemp='us_unemployment',
    ),
    'EURUSD': dict(
        base_rate='ecb_deposit_rate',  quote_rate='us_fed_funds_rate',
        base_10y='de_10y_yield',       quote_10y='us_10y_yield',
        base_2y='de_2y_yield',         quote_2y='us_2y_yield',
        base_cpi='eu_cpi',             quote_cpi='us_cpi',
        base_gdp='eu_gdp',             quote_gdp='us_gdp',
        base_unemp='eu_unemployment',  quote_unemp='us_unemployment',
    ),
    'USDJPY': dict(
        base_rate='us_fed_funds_rate', quote_rate='jp_policy_rate',
        base_10y='us_10y_yield',       quote_10y='jp_10y_yield',
        base_2y='us_2y_yield',         quote_2y=None,
        base_cpi='us_cpi',             quote_cpi='jp_cpi',
        base_gdp='us_gdp',             quote_gdp='jp_gdp',
        base_unemp='us_unemployment',  quote_unemp='jp_unemployment',
    ),
    'USDCAD': dict(
        base_rate='us_fed_funds_rate', quote_rate='ca_policy_rate',
        base_10y='us_10y_yield',       quote_10y='ca_10y_yield',
        base_2y='us_2y_yield',         quote_2y=None,
        base_cpi='us_cpi',             quote_cpi='ca_cpi',
        base_gdp='us_gdp',             quote_gdp='ca_gdp',
        base_unemp='us_unemployment',  quote_unemp='ca_unemployment',
    ),
    'EURJPY': dict(
        base_rate='ecb_deposit_rate',  quote_rate='jp_policy_rate',
        base_10y='de_10y_yield',       quote_10y='jp_10y_yield',
        base_2y='de_2y_yield',         quote_2y=None,
        base_cpi='eu_cpi',             quote_cpi='jp_cpi',
        base_gdp='eu_gdp',             quote_gdp='jp_gdp',
        base_unemp='eu_unemployment',  quote_unemp='jp_unemployment',
    ),
}

# COT label per pair (EURJPY handled separately)
COT_LABEL = {
    'GBPUSD': 'gbpusd',
    'EURUSD': 'eurusd',
    'USDJPY': 'usdjpy',
    'USDCAD': 'usdcad',
    'EURJPY': None,
}


# -----------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------
for pair in PAIRS:
    print(f"\n{'='*60}")
    print(f"Building features: {pair}")
    p   = pair.lower()
    mm  = PAIR_MACRO[pair]

    # --- Extract trading-day close/high/low -------------------------
    cl = fx[f'{p}_close'].dropna()
    hi = fx[f'{p}_high'].reindex(cl.index)
    lo = fx[f'{p}_low'].reindex(cl.index)

    # Restrict to study window
    cl = cl[cl.index >= STUDY_START]
    hi = hi[hi.index >= STUDY_START]
    lo = lo[lo.index >= STUDY_START]

    td = cl.index   # trading-day index for this pair

    # Helper: pull a daily series reindexed to trading days
    def fd(col):
        return fred_daily[col].reindex(td, method='ffill')

    def cd(col):
        return cot_daily[col].reindex(td, method='ffill')

    F = pd.DataFrame(index=td)

    # ================================================================
    # 1. PRICE / TECHNICAL FEATURES
    # ================================================================
    lr = np.log(cl / cl.shift(1))

    F['ret_1d']  = lr
    F['ret_5d']  = np.log(cl / cl.shift(SHORT_WIN))
    F['ret_21d'] = np.log(cl / cl.shift(MED_WIN))
    F['ret_63d'] = np.log(cl / cl.shift(LONG_WIN))

    F['vol_5d']    = lr.rolling(SHORT_WIN).std()
    F['vol_21d']   = lr.rolling(MED_WIN).std()
    F['vol_63d']   = lr.rolling(LONG_WIN).std()
    F['vol_of_vol']= F['vol_21d'].rolling(MED_WIN).std()

    F['price_z21'] = rolling_zscore(cl, MED_WIN)
    F['price_z63'] = rolling_zscore(cl, LONG_WIN)

    F['atr_14']  = atr(hi, lo, cl, 14)
    F['atr_pct'] = F['atr_14'] / cl

    F['rsi_14'] = rsi(cl, 14)
    F['rsi_21'] = rsi(cl, 21)

    ml, sl, mh = macd_features(cl)
    F['macd']       = ml
    F['macd_sig']   = sl
    F['macd_hist']  = mh
    F['macd_accel'] = mh.diff()

    F['bb_width'], F['bb_pct_b'] = bollinger(cl, 20)

    F['hi_dist_21'] = cl / hi.rolling(MED_WIN).max() - 1
    F['lo_dist_21'] = cl / lo.rolling(MED_WIN).min() - 1
    F['hi_dist_63'] = cl / hi.rolling(LONG_WIN).max() - 1
    F['lo_dist_63'] = cl / lo.rolling(LONG_WIN).min() - 1

    F['dow_sin']   = np.sin(2 * np.pi * td.dayofweek / 5)
    F['dow_cos']   = np.cos(2 * np.pi * td.dayofweek / 5)
    F['month_sin'] = np.sin(2 * np.pi * td.month / 12)
    F['month_cos'] = np.cos(2 * np.pi * td.month / 12)

    # ================================================================
    # 2. MACRO / FUNDAMENTAL FEATURES
    # ================================================================
    base_r  = fd(mm['base_rate'])
    quote_r = fd(mm['quote_rate'])
    rd = base_r - quote_r
    F['rate_diff']      = rd
    F['rate_diff_chg1'] = rd.diff(1)
    F['rate_diff_chg5'] = rd.diff(SHORT_WIN)

    b10 = fd(mm['base_10y'])
    q10 = fd(mm['quote_10y'])
    yd10 = b10 - q10
    F['yield_diff_10y']      = yd10
    F['yield_diff_10y_chg5'] = yd10.diff(SHORT_WIN)

    b2k = mm.get('base_2y')
    q2k = mm.get('quote_2y')

    if b2k:
        F['base_curve'] = b10 - fd(b2k)
    if q2k:
        F['quote_curve'] = q10 - fd(q2k)
    if b2k and q2k:
        yd2 = fd(b2k) - fd(q2k)
        F['yield_diff_2y']      = yd2
        F['yield_diff_2y_chg5'] = yd2.diff(SHORT_WIN)

    # YoY change on monthly macro series (~252 trading days ≈ 1 year)
    F['cpi_diff']  = fd(mm['base_cpi']).pct_change(252) - fd(mm['quote_cpi']).pct_change(252)
    F['gdp_diff']  = fd(mm['base_gdp']).pct_change(252) - fd(mm['quote_gdp']).pct_change(252)
    F['unemp_diff']= fd(mm['base_unemp']) - fd(mm['quote_unemp'])

    vix = fd('vix')
    usd = fd('usd_broad_index')
    wti = fd('wti_crude_oil')

    F['vix']         = vix
    F['vix_chg5']    = vix.diff(SHORT_WIN)
    F['vix_z63']     = rolling_zscore(vix, LONG_WIN)
    F['usd_idx']     = usd
    F['usd_ret5']    = np.log(usd / usd.shift(SHORT_WIN))
    F['wti']         = wti
    F['wti_ret5']    = np.log(wti / wti.shift(SHORT_WIN))

    # ================================================================
    # 3. COT FEATURES
    # ================================================================
    cot_lbl = COT_LABEL[pair]

    if cot_lbl:
        lev_net = cd(f'{cot_lbl}_cot_lev_net')
        am_net  = cd(f'{cot_lbl}_cot_am_net')
        oi      = cd(f'{cot_lbl}_cot_open_interest')

        F['cot_lev_net']     = lev_net
        F['cot_lev_pct']     = lev_net / oi.replace(0, np.nan)
        F['cot_lev_z']       = rolling_zscore(lev_net, COT_Z_WIN)
        F['cot_lev_chg']     = (cd(f'{cot_lbl}_cot_chg_lev_long')
                               - cd(f'{cot_lbl}_cot_chg_lev_short'))
        F['cot_am_net']      = am_net
        F['cot_am_z']        = rolling_zscore(am_net, COT_Z_WIN)
        F['cot_oi']          = oi
        F['cot_oi_chg']      = cd(f'{cot_lbl}_cot_chg_oi')
        F['cot_pct_long']    = cd(f'{cot_lbl}_cot_pct_lev_long')
        F['cot_pct_short']   = cd(f'{cot_lbl}_cot_pct_lev_short')
        F['cot_dealer_net']  = (cd(f'{cot_lbl}_cot_dealer_long')
                               - cd(f'{cot_lbl}_cot_dealer_short'))
    else:
        # EURJPY: combine EUR and JPY COT
        # Long EURJPY = long EUR (vs USD) + short JPY (= long USDJPY)
        eur_net = cd('eurusd_cot_lev_net')
        jpy_net = cd('usdjpy_cot_lev_net')   # positive = long USD / short JPY
        combo   = eur_net + jpy_net

        F['cot_lev_net']  = combo
        F['cot_lev_z']    = rolling_zscore(combo, COT_Z_WIN)
        F['cot_eur_net']  = eur_net
        F['cot_eur_z']    = rolling_zscore(eur_net, COT_Z_WIN)
        F['cot_jpy_net']  = jpy_net
        F['cot_jpy_z']    = rolling_zscore(jpy_net, COT_Z_WIN)
        F['cot_lev_chg']  = (cd('eurusd_cot_chg_lev_long') - cd('eurusd_cot_chg_lev_short')
                            + cd('usdjpy_cot_chg_lev_long') - cd('usdjpy_cot_chg_lev_short'))

    # ================================================================
    # 4. TARGET
    # ================================================================
    F['target_ret'] = np.log(cl.shift(-HORIZON) / cl)
    F['target_dir'] = (F['target_ret'] > 0).astype(float)

    # Reference close (not a feature)
    F['close'] = cl

    # ================================================================
    # 5. CLEAN UP
    # ================================================================
    # Drop last HORIZON rows (no target available)
    F = F.dropna(subset=['target_ret'])

    # Drop warmup rows — require core indicators to be non-NaN
    core = ['ret_1d', 'ret_5d', 'vol_21d', 'rsi_14',
            'macd', 'rate_diff', 'yield_diff_10y', 'vix']
    core_avail = [c for c in core if c in F.columns]
    F = F.dropna(subset=core_avail)

    # Final column order
    tgt_cols = ['target_ret', 'target_dir']
    ref_cols = ['close']
    feat_cols = [c for c in F.columns if c not in tgt_cols + ref_cols]
    F = F[feat_cols + tgt_cols + ref_cols]

    # Save
    out = os.path.join(OUTPUT_DIR, f'features_{pair}.csv')
    F.to_csv(out)

    n_feat = len(feat_cols)
    nan_pct = F[feat_cols].isna().mean().mean()
    print(f"  Saved  -> {out}")
    print(f"  Shape  : {F.shape[0]:,} rows x {F.shape[1]} cols  ({n_feat} features)")
    print(f"  Range  : {F.index.min().date()} to {F.index.max().date()}")
    print(f"  Target : {F['target_dir'].mean():.1%} up days")
    print(f"  NaN%%  : {nan_pct:.1%} avg across feature cols")


# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
print(f"\n{'='*60}")
print("Feature engineering complete.\n")

sample = pd.read_csv(f'{OUTPUT_DIR}/features_EURUSD.csv', index_col=0, parse_dates=True)

groups = {
    'Price / Technical'  : [c for c in sample.columns if any(x in c for x in
        ['ret_', 'vol_', 'rsi', 'macd', 'atr', 'bb_', 'dist', 'price_z',
         'hi_dist', 'lo_dist', 'dow', 'month'])],
    'Macro / Fundamental': [c for c in sample.columns if any(x in c for x in
        ['rate_', 'yield_', 'cpi_', 'gdp_', 'unemp', 'vix', 'usd_', 'wti',
         'curve', 'base_c', 'quote_c'])],
    'COT Positioning'    : [c for c in sample.columns if 'cot_' in c],
    'Targets'            : ['target_ret', 'target_dir'],
}
total_feat = 0
for grp, cols in groups.items():
    print(f"  {grp:25s}: {len(cols):2d} features")
    total_feat += len(cols)
print(f"  {'─'*40}")
print(f"  {'Total':25s}: {total_feat} features + 1 target")
print(f"\nFiles saved to: {OUTPUT_DIR}/")
