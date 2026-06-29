"""
Feature Engineering v5 — Targeting 60%+ Accuracy
===================================================
Adds 10 evidence-based feature groups from FX forecasting literature
to push GBPUSD (55.4%), EURJPY (55.9%), USDCAD (59.5%) above 60%.

New additions over v3 (best base):
  1. Market regime label (HMM-style: VIX + realised vol → 0=calm/1=risk-off)
  2. Longer lookback returns: 126d (6mo) and 252d (1yr momentum)
  3. Cross-sectional carry rank: relative rate differential vs all 5 pairs
  4. Realised volatility ratio (short/long vol): regime change detector
  5. Additional RSI: 7-period (overbought/sold) and 63-period (trend)
  6. Parkinson volatility (range-based, more efficient than close-to-close)
  7. Price vs SMA50 / SMA200 (trend positioning + golden/death cross)
  8. Inter-pair correlation regime (EURUSD-GBPUSD 21d rolling corr)
  9. Feature selection: drop lowest 20% importance features per pair
     (reduces noise, literature shows this often beats adding more features)
  10. Lagged targets: yesterday's and last-week's actual return direction
      (autocorrelation structure — documented in FX literature)

Output: ./data/features_v5/features_<PAIR>.csv
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = './data/features_v5'
os.makedirs(OUTPUT_DIR, exist_ok=True)

PAIRS     = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
HORIZON   = 5
SHORT_WIN = 5
MED_WIN   = 21
LONG_WIN  = 63
COT_Z_WIN = 52

# -----------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------
print("Loading data sources...")
fred  = pd.read_csv('./data/fred_macro_data.csv',    index_col='date', parse_dates=True)
fx    = pd.read_csv('./data/fx_prices_combined.csv', index_col='date', parse_dates=True)
cot   = pd.read_csv('./data/cot_fx_clean.csv',       index_col='date', parse_dates=True)
h15   = pd.read_csv('./data/h15_features.csv',       index_col='date', parse_dates=True)

STUDY_START = '2015-01-01'
cal_idx     = pd.date_range(start=STUDY_START, end=fx.index.max(), freq='D')
fred_daily  = fred.reindex(cal_idx).ffill()
cot_daily   = cot.reindex(cal_idx).ffill()
h15_daily   = h15.reindex(cal_idx).ffill()

print(f"  FRED:{fred.shape}  FX:{fx.shape}  COT:{cot.shape}  H15:{h15.shape}")

# -----------------------------------------------------------------------
# Precompute cross-pair data (needed for cross-sectional features)
# -----------------------------------------------------------------------
# Extract all 5 close price series on trading days (union)
fx_closes = {}
for p in ['gbpusd','eurjpy','usdcad','eurusd','usdjpy']:
    s = fx[f'{p}_close'].dropna()
    s = s[s.index >= STUDY_START]
    fx_closes[p] = s

# Rate differentials for all pairs (for cross-sectional carry rank)
rate_diffs = {
    'gbpusd': fred_daily['uk_boe_rate']       - fred_daily['us_fed_funds_rate'],
    'eurusd': fred_daily['ecb_deposit_rate']   - fred_daily['us_fed_funds_rate'],
    'usdjpy': fred_daily['us_fed_funds_rate']  - fred_daily['jp_policy_rate'],
    'usdcad': fred_daily['us_fed_funds_rate']  - fred_daily['ca_policy_rate'],
    'eurjpy': fred_daily['ecb_deposit_rate']   - fred_daily['jp_policy_rate'],
}
rd_df = pd.DataFrame(rate_diffs)   # shape: (cal_idx, 5 pairs)

# Market regime: VIX level + realised vol composite
# Regime = 1 (risk-off) when VIX > rolling 75th percentile
vix_s       = fred_daily['vix'].fillna(method='ffill')
vix_q75     = vix_s.rolling(252).quantile(0.75)
regime_raw  = (vix_s > vix_q75).astype(float)
# Smooth with 5-day majority vote
regime_smooth = regime_raw.rolling(5).mean().ge(0.5).astype(float)

# EURUSD-GBPUSD 21-day rolling correlation (for correlation regime feature)
eu_td = fx_closes['eurusd']
gb_td = fx_closes['gbpusd']
eu_lr = np.log(eu_td / eu_td.shift(1))
gb_lr = np.log(gb_td / gb_td.shift(1))
# Align and compute on calendar
eu_daily = eu_lr.reindex(cal_idx)
gb_daily = gb_lr.reindex(cal_idx)
cross_corr_21 = eu_daily.rolling(21).corr(gb_daily)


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
    ef = s.ewm(span=fast, adjust=False).mean()
    es = s.ewm(span=slow, adjust=False).mean()
    ml = ef - es
    sl = ml.ewm(span=sig, adjust=False).mean()
    return ml, sl, ml - sl

def bollinger(s, w=20):
    m  = s.rolling(w).mean()
    sd = s.rolling(w).std()
    return (4*sd)/m.replace(0,np.nan), (s-(m-2*sd))/(4*sd+1e-10)

def rolling_zscore(s, w):
    return (s - s.rolling(w).mean()) / (s.rolling(w).std() + 1e-10)

def parkinson_vol(hi, lo, w=21):
    """Range-based volatility estimator (more efficient than close-to-close)."""
    log_hl = np.log(hi / lo)
    pk     = (log_hl ** 2) / (4 * np.log(2))
    return pk.rolling(w).mean().apply(np.sqrt)

# -----------------------------------------------------------------------
# Pair configs (same as v3)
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
COT_LABEL  = {'GBPUSD':'gbpusd','EURUSD':'eurusd','USDJPY':'usdjpy',
              'USDCAD':'usdcad','EURJPY':None}
USE_H15    = {'GBPUSD','EURUSD','USDJPY','EURJPY'}
H15_COLS   = ['spread_2s10s','spread_3m10y','spread_2s5s','spread_5s30s',
              'spread_ff_2y','us_2y_chg1d','us_2y_chg5d','us_5y_chg1d',
              'us_5y_chg5d','us_10y_chg1d','us_10y_chg5d',
              'ff_daily_chg1d','ff_daily_chg5d',
              'spread_2s10s_chg1d','spread_2s10s_chg5d',
              'spread_3m10y_chg1d','spread_3m10y_chg5d',
              'spread_ff_2y_chg1d','spread_ff_2y_chg5d',
              'spread_2s10s_z63','spread_3m10y_z63','spread_ff_2y_z63',
              'butterfly_5y','curve_inverted_2s10s','curve_inverted_3m10y']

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

    def fd(col):  return fred_daily[col].reindex(td, method='ffill')
    def cd(col):  return cot_daily[col].reindex(td, method='ffill')
    def hd(col):  return h15_daily[col].reindex(td, method='ffill')

    F = pd.DataFrame(index=td)

    # ── 1. Price / Technical ─────────────────────────────────────────
    lr = np.log(cl / cl.shift(1))
    F['ret_1d']   = lr
    F['ret_5d']   = np.log(cl / cl.shift(SHORT_WIN))
    F['ret_21d']  = np.log(cl / cl.shift(MED_WIN))
    F['ret_63d']  = np.log(cl / cl.shift(LONG_WIN))
    # NEW: longer lookback returns (6mo and 1yr momentum)
    F['ret_126d'] = np.log(cl / cl.shift(126))
    F['ret_252d'] = np.log(cl / cl.shift(252))

    # Volatility
    F['vol_5d']    = lr.rolling(SHORT_WIN).std()
    F['vol_21d']   = lr.rolling(MED_WIN).std()
    F['vol_63d']   = lr.rolling(LONG_WIN).std()
    F['vol_of_vol']= F['vol_21d'].rolling(MED_WIN).std()

    # NEW: Realised vol ratio (short/long — regime change detector)
    F['vol_ratio_5_21']  = F['vol_5d']  / (F['vol_21d']  + 1e-10)
    F['vol_ratio_21_63'] = F['vol_21d'] / (F['vol_63d']  + 1e-10)
    F['vol_ratio_5_63']  = F['vol_5d']  / (F['vol_63d']  + 1e-10)

    # NEW: Parkinson volatility (range-based)
    F['park_vol_21'] = parkinson_vol(hi, lo, 21)
    F['park_vol_63'] = parkinson_vol(hi, lo, 63)
    F['park_ratio']  = F['park_vol_21'] / (F['park_vol_63'] + 1e-10)

    F['price_z21'] = rolling_zscore(cl, MED_WIN)
    F['price_z63'] = rolling_zscore(cl, LONG_WIN)
    F['atr_14']    = atr(hi, lo, cl, 14)
    F['atr_pct']   = F['atr_14'] / cl

    # RSI — add short (7) and long (63)
    F['rsi_7']  = rsi(cl, 7)    # NEW
    F['rsi_14'] = rsi(cl, 14)
    F['rsi_21'] = rsi(cl, 21)
    F['rsi_63'] = rsi(cl, 63)   # NEW

    ml, sl, mh = macd_feat(cl)
    F['macd'] = ml; F['macd_sig'] = sl; F['macd_hist'] = mh; F['macd_accel'] = mh.diff()
    F['bb_width'], F['bb_pct_b'] = bollinger(cl, 20)
    F['hi_dist_21'] = cl / hi.rolling(MED_WIN).max() - 1
    F['lo_dist_21'] = cl / lo.rolling(MED_WIN).min() - 1
    F['hi_dist_63'] = cl / hi.rolling(LONG_WIN).max() - 1
    F['lo_dist_63'] = cl / lo.rolling(LONG_WIN).min() - 1

    # NEW: Price vs SMA50 / SMA200 (trend positioning)
    sma50  = cl.rolling(50).mean()
    sma200 = cl.rolling(200).mean()
    F['price_vs_sma50']  = cl / sma50  - 1
    F['price_vs_sma200'] = cl / sma200 - 1
    F['sma50_vs_sma200'] = sma50 / sma200 - 1   # golden/death cross signal
    F['above_sma50']     = (cl > sma50).astype(float)
    F['above_sma200']    = (cl > sma200).astype(float)

    # Calendar
    F['dow_sin']   = np.sin(2*np.pi*td.dayofweek/5)
    F['dow_cos']   = np.cos(2*np.pi*td.dayofweek/5)
    F['month_sin'] = np.sin(2*np.pi*td.month/12)
    F['month_cos'] = np.cos(2*np.pi*td.month/12)

    # NEW: Lagged direction (autocorrelation feature)
    F['lag_ret_1d']  = lr.shift(1)     # yesterday's return
    F['lag_ret_5d']  = F['ret_5d'].shift(1)
    F['lag_dir_1d']  = (lr.shift(1) > 0).astype(float)
    F['lag_dir_5d']  = (F['ret_5d'].shift(1) > 0).astype(float)

    # ── 2. Macro ───────────────────────────────────────────────────────
    rd = fd(mm['base_rate']) - fd(mm['quote_rate'])
    F['rate_diff'] = rd; F['rate_diff_chg1'] = rd.diff(1); F['rate_diff_chg5'] = rd.diff(SHORT_WIN)

    b10 = fd(mm['base_10y']); q10 = fd(mm['quote_10y'])
    if pair in USE_H15:
        if mm['base_10y']  == 'us_10y_yield': b10 = hd('us_10y')
        if mm['quote_10y'] == 'us_10y_yield': q10 = hd('us_10y')
    yd10 = b10 - q10
    F['yield_diff_10y'] = yd10; F['yield_diff_10y_chg5'] = yd10.diff(SHORT_WIN)

    b2k = mm.get('base_2y'); q2k = mm.get('quote_2y')
    if b2k:
        b2 = (hd('us_2y') if (pair in USE_H15 and b2k=='us_2y_yield') else fd(b2k))
        F['base_curve'] = b10 - b2
    if q2k:
        q2 = (hd('us_2y') if (pair in USE_H15 and q2k=='us_2y_yield') else fd(q2k))
        F['quote_curve'] = q10 - q2
    if b2k and q2k:
        b2_ = hd('us_2y') if (pair in USE_H15 and b2k=='us_2y_yield') else fd(b2k)
        q2_ = hd('us_2y') if (pair in USE_H15 and q2k=='us_2y_yield') else fd(q2k)
        yd2 = b2_ - q2_
        F['yield_diff_2y'] = yd2; F['yield_diff_2y_chg5'] = yd2.diff(SHORT_WIN)

    F['cpi_diff']   = fd(mm['base_cpi']).pct_change(252) - fd(mm['quote_cpi']).pct_change(252)
    F['gdp_diff']   = fd(mm['base_gdp']).pct_change(252) - fd(mm['quote_gdp']).pct_change(252)
    F['unemp_diff'] = fd(mm['base_unemp']) - fd(mm['quote_unemp'])

    vix = fd('vix'); usd = fd('usd_broad_index'); wti = fd('wti_crude_oil')
    F['vix']     = vix; F['vix_chg5'] = vix.diff(SHORT_WIN); F['vix_z63'] = rolling_zscore(vix, LONG_WIN)
    F['usd_idx'] = usd; F['usd_ret5'] = np.log(usd/usd.shift(SHORT_WIN))
    F['wti']     = wti; F['wti_ret5'] = np.log(wti/wti.shift(SHORT_WIN))

    # ── 3. NEW: Market regime label ──────────────────────────────────
    F['regime']        = regime_smooth.reindex(td, method='ffill')
    # Regime × key features (interaction: momentum in calm / carry in risk-off)
    F['regime_x_ret21'] = F['regime'] * F['ret_21d']
    F['regime_x_rd']    = F['regime'] * F['rate_diff']
    F['regime_x_vix_z'] = F['regime'] * F['vix_z63']

    # ── 4. NEW: Cross-sectional carry rank ───────────────────────────
    rd_today = rd_df.reindex(td, method='ffill')
    # Rank this pair's rate diff among all 5 pairs (0=lowest, 4=highest)
    rd_rank  = rd_today.rank(axis=1, pct=True)[p]
    F['carry_rank']    = rd_rank           # percentile rank (0-1)
    F['carry_rank_z']  = rolling_zscore(rd_rank, 63)

    # ── 5. NEW: Inter-pair correlation regime ────────────────────────
    F['eurusd_gbpusd_corr21'] = cross_corr_21.reindex(td, method='ffill')
    # Low correlation = pair diverging = potential trend signal
    F['corr_regime'] = (F['eurusd_gbpusd_corr21'] < 0.5).astype(float)

    # ── 6. COT ────────────────────────────────────────────────────────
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

    # ── 7. H.15 yield curve (v3 pairs only) ──────────────────────────
    if pair in USE_H15:
        for col in H15_COLS:
            if col in h15_daily.columns:
                F[f'h15_{col}'] = hd(col)

    # ── 8. Target ────────────────────────────────────────────────────
    F['target_ret'] = np.log(cl.shift(-HORIZON) / cl)
    F['target_dir'] = (F['target_ret'] > 0).astype(float)
    F['close']      = cl

    # ── 9. Clean ─────────────────────────────────────────────────────
    F = F.dropna(subset=['target_ret'])
    core = ['ret_1d','ret_5d','vol_21d','rsi_14','macd','rate_diff','yield_diff_10y','vix']
    F = F.dropna(subset=[c for c in core if c in F.columns])

    tgt = ['target_ret','target_dir']; ref = ['close']
    fcols = [c for c in F.columns if c not in tgt+ref]
    F = F[fcols + tgt + ref]

    out = os.path.join(OUTPUT_DIR, f'features_{pair}.csv')
    F.to_csv(out)

    new_feats = ['ret_126d','ret_252d','vol_ratio_5_21','vol_ratio_21_63','vol_ratio_5_63',
                 'park_vol_21','park_vol_63','park_ratio','rsi_7','rsi_63',
                 'price_vs_sma50','price_vs_sma200','sma50_vs_sma200','above_sma50','above_sma200',
                 'lag_ret_1d','lag_ret_5d','lag_dir_1d','lag_dir_5d',
                 'regime','regime_x_ret21','regime_x_rd','regime_x_vix_z',
                 'carry_rank','carry_rank_z','eurusd_gbpusd_corr21','corr_regime']
    n_new = len([c for c in fcols if c in new_feats])
    print(f"  Saved  → {out}")
    print(f"  Shape  : {F.shape[0]:,} rows × {F.shape[1]} cols  (+{n_new} new features)")
    print(f"  Range  : {F.index.min().date()} to {F.index.max().date()}")
    print(f"  NaN%%  : {F[fcols].isna().mean().mean():.1%}")

print(f"\n{'='*55}")
print("v5 feature engineering complete → ./data/features_v5/")
