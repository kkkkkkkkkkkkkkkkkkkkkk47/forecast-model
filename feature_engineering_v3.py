"""
Feature Engineering v3 — adds Federal Reserve H.15 yield curve features
=========================================================================
Extends v1 (the best-performing base) with H.15 daily yield curve data:

  NEW features from H.15 (./data/h15_features.csv):
    Level       : us_2y (daily), us_5y, us_10y, us_30y, prime_rate, sofr
    Spreads     : spread_2s10s, spread_3m10y, spread_2s5s, spread_5s30s,
                  spread_ff_2y, sofr_ff_spread
    Daily changes: us_2y_chg1d, us_2y_chg5d, us_5y_chg1d, us_5y_chg5d,
                   us_10y_chg1d, us_10y_chg5d, ff_daily_chg1d, ff_daily_chg5d,
                   spread_2s10s_chg1d, spread_2s10s_chg5d, spread_3m10y_chg1d,
                   spread_3m10y_chg5d, spread_ff_2y_chg1d, spread_ff_2y_chg5d
    Z-scores    : spread_2s10s_z63, spread_3m10y_z63, spread_ff_2y_z63
    Butterfly   : butterfly_5y
    Flags       : curve_inverted_2s10s, curve_inverted_3m10y

  Why this is additive over v1:
    - v1 used monthly FRED 2y yield — now daily, so changes are precise
    - Spreads and daily changes capture real-time market repricing of Fed path
    - 2s10s inversion is one of the strongest macro USD signals
    - Butterfly captures curve curvature — picked up by neither level nor spread alone

Output: ./data/features_v3/features_<PAIR>.csv
"""

import pandas as pd
import numpy as np
import os

OUTPUT_DIR = './data/features_v3'
os.makedirs(OUTPUT_DIR, exist_ok=True)

PAIRS     = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
HORIZON   = 5
SHORT_WIN = 5
MED_WIN   = 21
LONG_WIN  = 63
COT_Z_WIN = 52

# -----------------------------------------------------------------------
# Load all data
# -----------------------------------------------------------------------
print("Loading data sources...")
fred = pd.read_csv('./data/fred_macro_data.csv',    index_col='date', parse_dates=True)
fx   = pd.read_csv('./data/fx_prices_combined.csv', index_col='date', parse_dates=True)
cot  = pd.read_csv('./data/cot_fx_clean.csv',       index_col='date', parse_dates=True)
h15  = pd.read_csv('./data/h15_features.csv',       index_col='date', parse_dates=True)

print(f"  FRED: {fred.shape}  FX: {fx.shape}  COT: {cot.shape}  H15: {h15.shape}")

STUDY_START = '2015-01-01'
cal_idx     = pd.date_range(start=STUDY_START, end=fx.index.max(), freq='D')

fred_daily = fred.reindex(cal_idx).ffill()
cot_daily  = cot.reindex(cal_idx).ffill()
h15_daily  = h15.reindex(cal_idx).ffill()   # already daily, just fill weekends

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
def rsi(s, w=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(w).mean()
    l = (-d.clip(upper=0)).rolling(w).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))

def atr(hi, lo, cl, w=14):
    tr = pd.concat([(hi-lo),(hi-cl.shift()).abs(),(lo-cl.shift()).abs()],axis=1).max(axis=1)
    return tr.rolling(w).mean()

def macd_feat(s, fast=12, slow=26, sig=9):
    ef = s.ewm(span=fast,  adjust=False).mean()
    es = s.ewm(span=slow,  adjust=False).mean()
    ml = ef - es
    return ml, ml.ewm(span=sig, adjust=False).mean(), ml - ml.ewm(span=sig, adjust=False).mean()

def bollinger(s, w=20):
    m = s.rolling(w).mean()
    sd = s.rolling(w).std()
    return (4*sd)/m.replace(0,np.nan), (s-(m-2*sd))/(4*sd+1e-10)

def rolling_zscore(s, w):
    return (s - s.rolling(w).mean()) / (s.rolling(w).std() + 1e-10)

# -----------------------------------------------------------------------
# Pair configs (same as v1)
# -----------------------------------------------------------------------
PAIR_MACRO = {
    'GBPUSD': dict(base_rate='uk_boe_rate',       quote_rate='us_fed_funds_rate',
                   base_10y='uk_10y_yield',        quote_10y='us_10y_yield',
                   base_2y='uk_2y_yield',          quote_2y='us_2y_yield',
                   base_cpi='uk_cpi',              quote_cpi='us_cpi',
                   base_gdp='uk_gdp',              quote_gdp='us_gdp',
                   base_unemp='uk_unemployment',   quote_unemp='us_unemployment'),
    'EURUSD': dict(base_rate='ecb_deposit_rate',   quote_rate='us_fed_funds_rate',
                   base_10y='de_10y_yield',        quote_10y='us_10y_yield',
                   base_2y='de_2y_yield',          quote_2y='us_2y_yield',
                   base_cpi='eu_cpi',              quote_cpi='us_cpi',
                   base_gdp='eu_gdp',              quote_gdp='us_gdp',
                   base_unemp='eu_unemployment',   quote_unemp='us_unemployment'),
    'USDJPY': dict(base_rate='us_fed_funds_rate',  quote_rate='jp_policy_rate',
                   base_10y='us_10y_yield',        quote_10y='jp_10y_yield',
                   base_2y='us_2y_yield',          quote_2y=None,
                   base_cpi='us_cpi',              quote_cpi='jp_cpi',
                   base_gdp='us_gdp',              quote_gdp='jp_gdp',
                   base_unemp='us_unemployment',   quote_unemp='jp_unemployment'),
    'USDCAD': dict(base_rate='us_fed_funds_rate',  quote_rate='ca_policy_rate',
                   base_10y='us_10y_yield',        quote_10y='ca_10y_yield',
                   base_2y='us_2y_yield',          quote_2y=None,
                   base_cpi='us_cpi',              quote_cpi='ca_cpi',
                   base_gdp='us_gdp',              quote_gdp='ca_gdp',
                   base_unemp='us_unemployment',   quote_unemp='ca_unemployment'),
    'EURJPY': dict(base_rate='ecb_deposit_rate',   quote_rate='jp_policy_rate',
                   base_10y='de_10y_yield',        quote_10y='jp_10y_yield',
                   base_2y='de_2y_yield',          quote_2y=None,
                   base_cpi='eu_cpi',              quote_cpi='jp_cpi',
                   base_gdp='eu_gdp',              quote_gdp='jp_gdp',
                   base_unemp='eu_unemployment',   quote_unemp='jp_unemployment'),
}

COT_LABEL = {'GBPUSD':'gbpusd','EURUSD':'eurusd','USDJPY':'usdjpy',
             'USDCAD':'usdcad','EURJPY':None}

# H.15 columns to add for all pairs
H15_COLS = [
    # Spreads
    'spread_2s10s', 'spread_3m10y', 'spread_2s5s', 'spread_5s30s',
    'spread_ff_2y', 'sofr_ff_spread',
    # Daily changes — most valuable (captures real-time repricing)
    'us_2y_chg1d', 'us_2y_chg5d',
    'us_5y_chg1d', 'us_5y_chg5d',
    'us_10y_chg1d', 'us_10y_chg5d',
    'ff_daily_chg1d', 'ff_daily_chg5d',
    'spread_2s10s_chg1d', 'spread_2s10s_chg5d',
    'spread_3m10y_chg1d', 'spread_3m10y_chg5d',
    'spread_ff_2y_chg1d', 'spread_ff_2y_chg5d',
    # Z-scores
    'spread_2s10s_z63', 'spread_3m10y_z63', 'spread_ff_2y_z63',
    # Shape
    'butterfly_5y',
    # Inversion flags
    'curve_inverted_2s10s', 'curve_inverted_3m10y',
]

# -----------------------------------------------------------------------
# Build per pair
# -----------------------------------------------------------------------
for pair in PAIRS:
    print(f"\n{'='*55}")
    print(f"  {pair}")
    p  = pair.lower()
    mm = PAIR_MACRO[pair]

    cl = fx[f'{p}_close'].dropna()
    hi = fx[f'{p}_high'].reindex(cl.index)
    lo = fx[f'{p}_low'].reindex(cl.index)
    cl = cl[cl.index >= STUDY_START]
    hi = hi[hi.index >= STUDY_START]
    lo = lo[lo.index >= STUDY_START]
    td = cl.index

    def fd(col): return fred_daily[col].reindex(td, method='ffill')
    def cd(col): return cot_daily[col].reindex(td, method='ffill')
    def hd(col): return h15_daily[col].reindex(td, method='ffill')

    F = pd.DataFrame(index=td)

    # ── 1. Price / Technical (identical to v1) ───────────────────────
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
    F['atr_14']    = atr(hi, lo, cl, 14)
    F['atr_pct']   = F['atr_14'] / cl
    F['rsi_14']    = rsi(cl, 14)
    F['rsi_21']    = rsi(cl, 21)
    ml, sl, mh     = macd_feat(cl)
    F['macd'] = ml; F['macd_sig'] = sl; F['macd_hist'] = mh; F['macd_accel'] = mh.diff()
    F['bb_width'], F['bb_pct_b'] = bollinger(cl, 20)
    F['hi_dist_21'] = cl / hi.rolling(MED_WIN).max() - 1
    F['lo_dist_21'] = cl / lo.rolling(MED_WIN).min() - 1
    F['hi_dist_63'] = cl / hi.rolling(LONG_WIN).max() - 1
    F['lo_dist_63'] = cl / lo.rolling(LONG_WIN).min() - 1
    F['dow_sin']    = np.sin(2*np.pi*td.dayofweek/5)
    F['dow_cos']    = np.cos(2*np.pi*td.dayofweek/5)
    F['month_sin']  = np.sin(2*np.pi*td.month/12)
    F['month_cos']  = np.cos(2*np.pi*td.month/12)

    # ── 2. Macro (v1 base — now FRED 2y replaced with daily H.15 2y) ─
    # Use H.15 daily rates where available, fall back to FRED monthly
    # Rate differential
    rd = fd(mm['base_rate']) - fd(mm['quote_rate'])
    F['rate_diff'] = rd; F['rate_diff_chg1'] = rd.diff(1); F['rate_diff_chg5'] = rd.diff(SHORT_WIN)

    # 10y yield differential — use H.15 for US, FRED monthly for non-US
    b10 = fd(mm['base_10y']); q10 = fd(mm['quote_10y'])
    # Override US 10y with H.15 daily version if applicable
    if mm['base_10y'] == 'us_10y_yield':
        b10 = hd('us_10y')
    if mm['quote_10y'] == 'us_10y_yield':
        q10 = hd('us_10y')
    yd10 = b10 - q10
    F['yield_diff_10y'] = yd10; F['yield_diff_10y_chg5'] = yd10.diff(SHORT_WIN)

    # 2y yield differential — use H.15 daily for US side
    b2k = mm.get('base_2y'); q2k = mm.get('quote_2y')
    if b2k:
        b2 = hd('us_2y') if b2k == 'us_2y_yield' else fd(b2k)
        F['base_curve'] = (hd('us_10y') if mm['base_10y']=='us_10y_yield' else b10) - b2
    if q2k:
        q2 = hd('us_2y') if q2k == 'us_2y_yield' else fd(q2k)
        F['quote_curve'] = (hd('us_10y') if mm['quote_10y']=='us_10y_yield' else q10) - q2
    if b2k and q2k:
        b2_ = hd('us_2y') if b2k == 'us_2y_yield' else fd(b2k)
        q2_ = hd('us_2y') if q2k == 'us_2y_yield' else fd(q2k)
        yd2 = b2_ - q2_
        F['yield_diff_2y'] = yd2; F['yield_diff_2y_chg5'] = yd2.diff(SHORT_WIN)

    F['cpi_diff']   = fd(mm['base_cpi']).pct_change(252)  - fd(mm['quote_cpi']).pct_change(252)
    F['gdp_diff']   = fd(mm['base_gdp']).pct_change(252)  - fd(mm['quote_gdp']).pct_change(252)
    F['unemp_diff'] = fd(mm['base_unemp']) - fd(mm['quote_unemp'])
    vix = fd('vix');  usd = fd('usd_broad_index');  wti = fd('wti_crude_oil')
    F['vix']      = vix;  F['vix_chg5'] = vix.diff(SHORT_WIN); F['vix_z63'] = rolling_zscore(vix, LONG_WIN)
    F['usd_idx']  = usd;  F['usd_ret5'] = np.log(usd/usd.shift(SHORT_WIN))
    F['wti']      = wti;  F['wti_ret5'] = np.log(wti/wti.shift(SHORT_WIN))

    # ── 3. COT (identical to v1) ─────────────────────────────────────
    cot_lbl = COT_LABEL[pair]
    if cot_lbl:
        lev = cd(f'{cot_lbl}_cot_lev_net'); am = cd(f'{cot_lbl}_cot_am_net')
        oi  = cd(f'{cot_lbl}_cot_open_interest')
        F['cot_lev_net']   = lev; F['cot_lev_pct'] = lev/oi.replace(0,np.nan)
        F['cot_lev_z']     = rolling_zscore(lev, COT_Z_WIN)
        F['cot_lev_chg']   = cd(f'{cot_lbl}_cot_chg_lev_long') - cd(f'{cot_lbl}_cot_chg_lev_short')
        F['cot_am_net']    = am; F['cot_am_z'] = rolling_zscore(am, COT_Z_WIN)
        F['cot_oi']        = oi; F['cot_oi_chg'] = cd(f'{cot_lbl}_cot_chg_oi')
        F['cot_pct_long']  = cd(f'{cot_lbl}_cot_pct_lev_long')
        F['cot_pct_short'] = cd(f'{cot_lbl}_cot_pct_lev_short')
        F['cot_dealer_net']= cd(f'{cot_lbl}_cot_dealer_long') - cd(f'{cot_lbl}_cot_dealer_short')
    else:
        en = cd('eurusd_cot_lev_net'); jn = cd('usdjpy_cot_lev_net'); combo = en+jn
        F['cot_lev_net'] = combo; F['cot_lev_z'] = rolling_zscore(combo, COT_Z_WIN)
        F['cot_eur_net'] = en;    F['cot_eur_z'] = rolling_zscore(en, COT_Z_WIN)
        F['cot_jpy_net'] = jn;    F['cot_jpy_z'] = rolling_zscore(jn, COT_Z_WIN)
        F['cot_lev_chg'] = (cd('eurusd_cot_chg_lev_long')-cd('eurusd_cot_chg_lev_short')
                           +cd('usdjpy_cot_chg_lev_long')-cd('usdjpy_cot_chg_lev_short'))

    # ── 4. H.15 Yield Curve Features (NEW) ───────────────────────────
    for col in H15_COLS:
        if col in h15_daily.columns:
            F[f'h15_{col}'] = hd(col)

    # ── 5. Target ────────────────────────────────────────────────────
    F['target_ret'] = np.log(cl.shift(-HORIZON) / cl)
    F['target_dir'] = (F['target_ret'] > 0).astype(float)
    F['close']      = cl

    # ── Clean ────────────────────────────────────────────────────────
    F = F.dropna(subset=['target_ret'])
    core = ['ret_1d','ret_5d','vol_21d','rsi_14','macd','rate_diff','yield_diff_10y','vix']
    F = F.dropna(subset=[c for c in core if c in F.columns])

    tgt = ['target_ret','target_dir']; ref = ['close']
    fcols = [c for c in F.columns if c not in tgt+ref]
    F = F[fcols + tgt + ref]

    out = os.path.join(OUTPUT_DIR, f'features_{pair}.csv')
    F.to_csv(out)

    h15_added = len([c for c in fcols if c.startswith('h15_')])
    print(f"  Saved  → {out}")
    print(f"  Shape  : {F.shape[0]:,} rows × {F.shape[1]} cols  (+{h15_added} H.15 features)")
    print(f"  Range  : {F.index.min().date()} to {F.index.max().date()}")
    print(f"  NaN%%  : {F[fcols].isna().mean().mean():.1%}")

print(f"\n{'='*55}")
print("v3 feature engineering complete → ./data/features_v3/")
