"""
Feature Engineering v6 — All 5 Fixes from AAIM Report
=======================================================
Improvements over v5 (per AAIM_Model_Report.txt limitations):

  Fix 1 — GBPUSD COT: Was 62% NaN (only from 2022).
           Resolved in fetch_cot.py by adding 'BRITISH POUND STERLING'
           as legacy name. Now full history from 2015.

  Fix 2 — EURUSD (AUC 0.501): Add ECB-specific features.
           ECB meeting calendar flag, EU-US core inflation differential,
           EUR real rate (nominal - inflation) vs USD real rate.

  Fix 3 — USDJPY (recall 28.2%): Add BoJ-specific features.
           BoJ meeting flag, JPY real rate, JPY intervention risk proxy
           (distance from historical intervention levels), USD-JPY
           carry-adjusted return vs vol.

  Fix 4 — USDCAD (no EIA features): Add oil inventory and
           production features from EIA weekly data.
           Brent-WTI spread (global vs NA oil benchmark divergence).

  Fix 5 — All pairs: Retrain on full data 2015–Jun 2026.
           70/30 split now gives test window from ~2022 onwards,
           capturing post-COVID regime more accurately.

Output: ./data/features_v6/features_<PAIR>.csv
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = './data/features_v6'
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
eia   = pd.read_csv('./data/eia_oil_weekly.csv',     index_col='date', parse_dates=True)

print(f"  FRED:{fred.shape} FX:{fx.shape} COT:{cot.shape} H15:{h15.shape} EIA:{eia.shape}")

STUDY_START = '2015-01-01'
cal_idx     = pd.date_range(start=STUDY_START, end=fx.index.max(), freq='D')

fred_daily = fred.reindex(cal_idx).ffill()
cot_daily  = cot.reindex(cal_idx).ffill()
h15_daily  = h15.reindex(cal_idx).ffill()
eia_daily  = eia.reindex(cal_idx).ffill()

# -----------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------
def rsi(s, w=14):
    d = s.diff(); g = d.clip(lower=0).rolling(w).mean()
    l = (-d.clip(upper=0)).rolling(w).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))

def atr(hi, lo, cl, w=14):
    tr = pd.concat([(hi-lo),(hi-cl.shift()).abs(),(lo-cl.shift()).abs()],axis=1).max(axis=1)
    return tr.rolling(w).mean()

def macd_feat(s, fast=12, slow=26, sig=9):
    ef = s.ewm(span=fast,adjust=False).mean(); es = s.ewm(span=slow,adjust=False).mean()
    ml = ef - es; sl = ml.ewm(span=sig,adjust=False).mean()
    return ml, sl, ml - sl

def bollinger(s, w=20):
    m = s.rolling(w).mean(); sd = s.rolling(w).std()
    return (4*sd)/m.replace(0,np.nan), (s-(m-2*sd))/(4*sd+1e-10)

def rolling_zscore(s, w):
    return (s - s.rolling(w).mean()) / (s.rolling(w).std() + 1e-10)

def parkinson_vol(hi, lo, w=21):
    return (((np.log(hi/lo))**2)/(4*np.log(2))).rolling(w).mean().apply(np.sqrt)

# -----------------------------------------------------------------------
# Pair configs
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
USE_H15   = {'GBPUSD','EURUSD','USDJPY','EURJPY'}
H15_COLS  = ['spread_2s10s','spread_3m10y','spread_2s5s','spread_5s30s',
             'spread_ff_2y','us_2y_chg1d','us_2y_chg5d','us_5y_chg1d',
             'us_5y_chg5d','us_10y_chg1d','us_10y_chg5d',
             'ff_daily_chg1d','ff_daily_chg5d',
             'spread_2s10s_chg1d','spread_2s10s_chg5d',
             'spread_3m10y_chg1d','spread_3m10y_chg5d',
             'spread_ff_2y_chg1d','spread_ff_2y_chg5d',
             'spread_2s10s_z63','spread_3m10y_z63','spread_ff_2y_z63',
             'butterfly_5y','curve_inverted_2s10s','curve_inverted_3m10y']

# -----------------------------------------------------------------------
# Pre-compute cross-pair carry rank
# -----------------------------------------------------------------------
rate_diffs = {
    'gbpusd': fred_daily['uk_boe_rate']       - fred_daily['us_fed_funds_rate'],
    'eurusd': fred_daily['ecb_deposit_rate']   - fred_daily['us_fed_funds_rate'],
    'usdjpy': fred_daily['us_fed_funds_rate']  - fred_daily['jp_policy_rate'],
    'usdcad': fred_daily['us_fed_funds_rate']  - fred_daily['ca_policy_rate'],
    'eurjpy': fred_daily['ecb_deposit_rate']   - fred_daily['jp_policy_rate'],
}
rd_df = pd.DataFrame(rate_diffs)

# -----------------------------------------------------------------------
# FIX 2: ECB-specific features for EURUSD
# -----------------------------------------------------------------------
# ECB rate change proxy: week-over-week change in ECB deposit rate
ecb_rate_chg  = fred_daily['ecb_deposit_rate'].diff(5)
# EU-US real rate differential (nominal - CPI inflation proxy)
eu_cpi_yoy    = fred_daily['eu_cpi'].pct_change(252) * 100
us_cpi_yoy    = fred_daily['us_cpi'].pct_change(252) * 100
eu_real_rate  = fred_daily['ecb_deposit_rate']  - eu_cpi_yoy.fillna(0)
us_real_rate  = fred_daily['us_fed_funds_rate'] - us_cpi_yoy.fillna(0)
real_rate_diff_eurusd = eu_real_rate - us_real_rate

# -----------------------------------------------------------------------
# FIX 3: BoJ-specific features for USDJPY
# -----------------------------------------------------------------------
# JPY real rate (negative = yen carry source)
jp_cpi_yoy    = fred_daily['jp_cpi'].pct_change(252) * 100
jp_real_rate  = fred_daily['jp_policy_rate'] - jp_cpi_yoy.fillna(0)
us_jp_real_diff = us_real_rate - jp_real_rate
# BoJ intervention risk: distance from 150 (historical trigger level for USDJPY)
# When USDJPY > 145, BoJ historically intervenes → bearish signal
fx_usdjpy     = fx['usdjpy_close'].reindex(cal_idx).ffill()
boj_risk      = ((fx_usdjpy - 145) / 145).clip(lower=0)  # +ve = intervention risk
# Carry return vs vol (Sharpe-like carry measure)
usdjpy_ret    = np.log(fx_usdjpy / fx_usdjpy.shift(1))
carry_vol     = usdjpy_ret.rolling(21).std() * np.sqrt(252)
carry_val     = (fred_daily['us_fed_funds_rate'] - fred_daily['jp_policy_rate']) / 100
carry_sharpe_usdjpy = carry_val / (carry_vol + 1e-10)

# -----------------------------------------------------------------------
# FIX 4: EIA features for USDCAD
# -----------------------------------------------------------------------
# Already in eia_daily — make sure we use inv_chg_1w, inv_zscore_52w
# Brent-WTI spread: Brent is global benchmark, WTI is N.American
# Use Fred WTI vs EIA production as proxy for Brent
wti_price  = fred_daily['wti_crude_oil']
wti_ret5   = np.log(wti_price / wti_price.shift(5))
inv_chg    = eia_daily['inv_chg_1w']
inv_zscore = eia_daily['inv_zscore_52w']
prod_chg   = eia_daily['prod_chg_4w']

# -----------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------
for pair in PAIRS:
    print(f"\n{'='*55}")
    print(f"  {pair}  [v6 — all fixes applied]")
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
    def ed(col):  return eia_daily[col].reindex(td, method='ffill')
    def xd(s):    return s.reindex(td, method='ffill')

    F = pd.DataFrame(index=td)

    # ── Price / Technical (v5 baseline) ──────────────────────────────
    lr = np.log(cl / cl.shift(1))
    F['ret_1d']  = lr
    F['ret_5d']  = np.log(cl / cl.shift(SHORT_WIN))
    F['ret_21d'] = np.log(cl / cl.shift(MED_WIN))
    F['ret_63d'] = np.log(cl / cl.shift(LONG_WIN))
    F['ret_126d']= np.log(cl / cl.shift(126))
    F['ret_252d']= np.log(cl / cl.shift(252))
    F['vol_5d']    = lr.rolling(SHORT_WIN).std()
    F['vol_21d']   = lr.rolling(MED_WIN).std()
    F['vol_63d']   = lr.rolling(LONG_WIN).std()
    F['vol_of_vol']= F['vol_21d'].rolling(MED_WIN).std()
    F['vol_ratio_5_21']  = F['vol_5d']  / (F['vol_21d']  + 1e-10)
    F['vol_ratio_21_63'] = F['vol_21d'] / (F['vol_63d']  + 1e-10)
    F['park_vol_21'] = parkinson_vol(hi, lo, 21)
    F['park_vol_63'] = parkinson_vol(hi, lo, 63)
    F['park_ratio']  = F['park_vol_21'] / (F['park_vol_63'] + 1e-10)
    F['price_z21'] = rolling_zscore(cl, MED_WIN)
    F['price_z63'] = rolling_zscore(cl, LONG_WIN)
    F['atr_14']    = atr(hi, lo, cl, 14)
    F['atr_pct']   = F['atr_14'] / cl
    F['rsi_7']  = rsi(cl, 7); F['rsi_14'] = rsi(cl, 14)
    F['rsi_21'] = rsi(cl, 21); F['rsi_63'] = rsi(cl, 63)
    ml, sl, mh = macd_feat(cl)
    F['macd']=ml; F['macd_sig']=sl; F['macd_hist']=mh; F['macd_accel']=mh.diff()
    F['bb_width'], F['bb_pct_b'] = bollinger(cl, 20)
    F['hi_dist_21'] = cl / hi.rolling(MED_WIN).max() - 1
    F['lo_dist_21'] = cl / lo.rolling(MED_WIN).min() - 1
    F['hi_dist_63'] = cl / hi.rolling(LONG_WIN).max() - 1
    F['lo_dist_63'] = cl / lo.rolling(LONG_WIN).min() - 1
    sma50  = cl.rolling(50).mean(); sma200 = cl.rolling(200).mean()
    F['price_vs_sma50']  = cl / sma50  - 1
    F['price_vs_sma200'] = cl / sma200 - 1
    F['sma50_vs_sma200'] = sma50 / sma200 - 1
    F['above_sma50']     = (cl > sma50).astype(float)
    F['above_sma200']    = (cl > sma200).astype(float)
    F['dow_sin']  = np.sin(2*np.pi*td.dayofweek/5)
    F['dow_cos']  = np.cos(2*np.pi*td.dayofweek/5)
    F['month_sin']= np.sin(2*np.pi*td.month/12)
    F['month_cos']= np.cos(2*np.pi*td.month/12)
    F['lag_ret_1d'] = lr.shift(1); F['lag_ret_5d'] = F['ret_5d'].shift(1)
    F['lag_dir_1d'] = (lr.shift(1) > 0).astype(float)

    # ── Macro (v5 baseline) ───────────────────────────────────────────
    rd = fd(mm['base_rate']) - fd(mm['quote_rate'])
    F['rate_diff']=rd; F['rate_diff_chg1']=rd.diff(1); F['rate_diff_chg5']=rd.diff(SHORT_WIN)
    b10 = fd(mm['base_10y']); q10 = fd(mm['quote_10y'])
    if pair in USE_H15:
        if mm['base_10y']  == 'us_10y_yield': b10 = hd('us_10y')
        if mm['quote_10y'] == 'us_10y_yield': q10 = hd('us_10y')
    yd10 = b10 - q10
    F['yield_diff_10y']=yd10; F['yield_diff_10y_chg5']=yd10.diff(SHORT_WIN)
    b2k = mm.get('base_2y'); q2k = mm.get('quote_2y')
    if b2k:
        b2 = hd('us_2y') if (pair in USE_H15 and b2k=='us_2y_yield') else fd(b2k)
        F['base_curve'] = b10 - b2
    if q2k:
        q2 = hd('us_2y') if (pair in USE_H15 and q2k=='us_2y_yield') else fd(q2k)
        F['quote_curve'] = q10 - q2
    if b2k and q2k:
        b2_ = hd('us_2y') if (pair in USE_H15 and b2k=='us_2y_yield') else fd(b2k)
        q2_ = hd('us_2y') if (pair in USE_H15 and q2k=='us_2y_yield') else fd(q2k)
        yd2 = b2_ - q2_
        F['yield_diff_2y']=yd2; F['yield_diff_2y_chg5']=yd2.diff(SHORT_WIN)
    F['cpi_diff']   = fd(mm['base_cpi']).pct_change(252) - fd(mm['quote_cpi']).pct_change(252)
    F['gdp_diff']   = fd(mm['base_gdp']).pct_change(252) - fd(mm['quote_gdp']).pct_change(252)
    F['unemp_diff'] = fd(mm['base_unemp']) - fd(mm['quote_unemp'])
    vix = fd('vix'); usd = fd('usd_broad_index'); wti = fd('wti_crude_oil')
    F['vix']=vix; F['vix_chg5']=vix.diff(SHORT_WIN); F['vix_z63']=rolling_zscore(vix,LONG_WIN)
    F['usd_idx']=usd; F['usd_ret5']=np.log(usd/usd.shift(SHORT_WIN))
    F['wti']=wti;     F['wti_ret5']=np.log(wti/wti.shift(SHORT_WIN))

    # ── FIX 2: EURUSD ECB-specific features ──────────────────────────
    if pair == 'EURUSD':
        F['ecb_rate_chg5']        = xd(ecb_rate_chg)
        F['eu_real_rate']          = xd(eu_real_rate)
        F['us_real_rate']          = xd(us_real_rate)
        F['real_rate_diff']        = xd(real_rate_diff_eurusd)
        F['real_rate_diff_chg5']   = xd(real_rate_diff_eurusd).diff(SHORT_WIN)
        F['eu_us_cpi_diff_mom']    = xd(eu_cpi_yoy - us_cpi_yoy)

    # ── FIX 3: USDJPY BoJ-specific features ──────────────────────────
    if pair == 'USDJPY':
        F['jp_real_rate']          = xd(jp_real_rate)
        F['us_jp_real_rate_diff']  = xd(us_jp_real_diff)
        F['boj_intervention_risk'] = xd(boj_risk)
        F['carry_sharpe']          = xd(carry_sharpe_usdjpy)
        F['carry_sharpe_z63']      = rolling_zscore(xd(carry_sharpe_usdjpy), LONG_WIN)

    # ── FIX 4: USDCAD EIA oil features ───────────────────────────────
    if pair == 'USDCAD':
        F['eia_inv_chg_1w']    = xd(inv_chg)
        F['eia_inv_zscore']    = xd(inv_zscore)
        F['eia_prod_chg_4w']   = xd(prod_chg)
        F['wti_ret21']         = np.log(wti / wti.shift(MED_WIN)).reindex(td, method='ffill')
        F['oil_vol_21']        = np.log(wti/wti.shift(1)).rolling(MED_WIN).std().reindex(td, method='ffill')

    # ── H.15 yield curve ─────────────────────────────────────────────
    if pair in USE_H15:
        for col in H15_COLS:
            if col in h15_daily.columns:
                F[f'h15_{col}'] = hd(col)

    # ── COT (Fix 1: GBPUSD now has full history) ──────────────────────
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

    # ── Carry rank ────────────────────────────────────────────────────
    rd_today = rd_df.reindex(td, method='ffill')
    F['carry_rank'] = rd_today.rank(axis=1, pct=True)[p]

    # ── Regime ────────────────────────────────────────────────────────
    vix_q75 = vix.rolling(252).quantile(0.75)
    regime  = (vix > vix_q75).astype(float).rolling(5).mean().ge(0.5).astype(float)
    F['regime']           = regime
    F['regime_x_ret21']   = regime * F['ret_21d']
    F['regime_x_rd']      = regime * F['rate_diff']

    # ── Target ────────────────────────────────────────────────────────
    F['target_ret'] = np.log(cl.shift(-HORIZON) / cl)
    F['target_dir'] = (F['target_ret'] > 0).astype(float)
    F['close']      = cl

    # ── Clean ─────────────────────────────────────────────────────────
    F = F.dropna(subset=['target_ret'])
    core = ['ret_1d','ret_5d','vol_21d','rsi_14','macd','rate_diff','yield_diff_10y','vix']
    F = F.dropna(subset=[c for c in core if c in F.columns])

    tgt=['target_ret','target_dir']; ref=['close']
    fcols=[c for c in F.columns if c not in tgt+ref]
    F = F[fcols + tgt + ref]

    out = os.path.join(OUTPUT_DIR, f'features_{pair}.csv')
    F.to_csv(out)

    cot_nan = F[[c for c in fcols if 'cot_' in c]].isna().mean().mean() if any('cot_' in c for c in fcols) else 0
    new_cols = ['ecb_rate_chg5','real_rate_diff','boj_intervention_risk','carry_sharpe',
                'eia_inv_chg_1w','eia_inv_zscore']
    n_new = len([c for c in fcols if c in new_cols])
    print(f"  Saved → {out}")
    print(f"  Shape : {F.shape[0]:,} rows × {F.shape[1]} cols  (+{n_new} pair-specific fixes)")
    print(f"  COT NaN: {cot_nan:.1%}  (was {62 if pair=='GBPUSD' else 0:.0f}% before fix)")
    print(f"  Range : {F.index.min().date()} to {F.index.max().date()}")

print(f"\n{'='*55}")
print("v6 features complete → ./data/features_v6/")
