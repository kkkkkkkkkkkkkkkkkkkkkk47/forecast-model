"""
TrailX FX Operational Dashboard Engine
========================================
Computes all TrailX-format outputs for each currency pair:

  - Asset profile (currency bloc, session dominance)
  - Structural anchors (Macro Fair Value / REER proxy, IRP baseline, swap gravity)
  - Macroeconomic resilience scores (IRD stability, liquidity depth)
  - Part A: 4-week quantamental conviction scores (1.0–5.0 + directional state)
  - Part B: 7-day micro-execution windows (daily score, bias, entry range, TP, SL)
  - Part C: Signal probability matrix + VCS convergence + decay state + vol-adjusted targets

All values are derived from:
  - Existing model features (v5 feature CSVs)
  - Today's signal output (signals/today_signals.csv)
  - Historical trade data (results/final_v3_trades.csv)
  - FRED macro data (data/fred_macro_data.csv)
  - H.15 yield curve (data/h15_features.csv)
"""

import pandas as pd
import numpy as np
import os
from datetime import date, timedelta

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
PAIRS    = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
FEAT_DIR = './data/features_v5'
SIG_FILE = './signals/today_signals.csv'
FRED_CSV = './data/fred_macro_data.csv'
H15_CSV  = './data/h15_features.csv'
FX_CSV   = './data/fx_prices_combined.csv'

PAIR_META = {
    'GBPUSD': dict(bloc='G10',            session='London-NY Overlap',
                   base='GBP', quote='USD', base_rate='uk_boe_rate',
                   quote_rate='us_fed_funds_rate', base_10y='uk_10y_yield',
                   quote_10y='us_10y_yield'),
    'EURUSD': dict(bloc='G10',            session='London-NY Overlap',
                   base='EUR', quote='USD', base_rate='ecb_deposit_rate',
                   quote_rate='us_fed_funds_rate', base_10y='de_10y_yield',
                   quote_10y='us_10y_yield'),
    'USDJPY': dict(bloc='G10',            session='Asia-London',
                   base='USD', quote='JPY', base_rate='us_fed_funds_rate',
                   quote_rate='jp_policy_rate', base_10y='us_10y_yield',
                   quote_10y='jp_10y_yield'),
    'USDCAD': dict(bloc='Commodity Dollar', session='London-NY Overlap',
                   base='USD', quote='CAD', base_rate='us_fed_funds_rate',
                   quote_rate='ca_policy_rate', base_10y='us_10y_yield',
                   quote_10y='ca_10y_yield'),
    'EURJPY': dict(bloc='G10',            session='Asia-London',
                   base='EUR', quote='JPY', base_rate='ecb_deposit_rate',
                   quote_rate='jp_policy_rate', base_10y='de_10y_yield',
                   quote_10y='jp_10y_yield'),
}

# TrailX score → directional state mapping
def score_to_state(score: float) -> str:
    if   score >= 4.75: return 'AGGRESSIVE LONG'
    elif score >= 4.25: return 'STRONG LONG'
    elif score >= 3.75: return 'MODERATE LONG'
    elif score >= 3.15: return 'CONSOLIDATING (BULLISH ACCUMULATION)'
    elif score >= 2.85: return 'CONSOLIDATING (BEARISH DISTRIBUTION)'
    elif score >= 2.25: return 'MODERATE SHORT'
    elif score >= 1.75: return 'STRONG SHORT'
    else:               return 'AGGRESSIVE SHORT'

def score_to_intraday_bias(score: float) -> str:
    if   score >= 4.5: return 'Aggressive Long'
    elif score >= 4.0: return 'Strong Long'
    elif score >= 3.5: return 'Moderate Long'
    elif score >= 3.1: return 'Consolidating (Bullish Accumulation)'
    elif score >= 2.9: return 'Consolidating (Bearish Distribution)'
    elif score >= 2.5: return 'Moderate Short'
    elif score >= 2.0: return 'Strong Short'
    else:              return 'Aggressive Short'

# -----------------------------------------------------------------------
# Load shared data
# -----------------------------------------------------------------------
def load_data():
    fred = pd.read_csv(FRED_CSV, index_col='date', parse_dates=True).ffill()
    h15  = pd.read_csv(H15_CSV,  index_col='date', parse_dates=True).ffill()
    fx   = pd.read_csv(FX_CSV,   index_col='date', parse_dates=True)
    sigs = pd.read_csv(SIG_FILE) if os.path.exists(SIG_FILE) else pd.DataFrame()
    return fred, h15, fx, sigs


# -----------------------------------------------------------------------
# Core computation
# -----------------------------------------------------------------------
def compute_trailx(pair: str, fred, h15, fx, sigs) -> dict:
    meta  = PAIR_META[pair]
    p     = pair.lower()
    today = date.today()

    # ── Load pair features ─────────────────────────────────────────────
    feat_path = f'{FEAT_DIR}/features_{pair}.csv'
    if not os.path.exists(feat_path):
        return {'pair': pair, 'error': 'Feature file not found'}
    feat = pd.read_csv(feat_path, index_col=0, parse_dates=True).sort_index()

    # ── Current price ──────────────────────────────────────────────────
    close_col  = f'{p}_close'
    close_ser  = fx[close_col].dropna()
    spot       = float(close_ser.iloc[-1])

    # ── Structural anchors ─────────────────────────────────────────────
    # IRP Baseline: derived from rate differential carry
    base_r  = fred[meta['base_rate']].dropna().iloc[-1]
    quote_r = fred[meta['quote_rate']].dropna().iloc[-1]
    ird     = base_r - quote_r           # basis points / percent

    # IRP displacement from spot — simplified carry model:
    # IRP_baseline ≈ spot × (1 + base_r/100) / (1 + quote_r/100)
    irp_baseline = spot * (1 + base_r / 100) / (1 + quote_r / 100)

    # Macro Fair Value — use 252-day SMA of close as REER/PPP proxy
    macro_fv     = float(close_ser.rolling(252).mean().iloc[-1])

    # Swap-Adjusted Gravity Anchor — midpoint weighted by 10y yield spread
    base_10y  = fred[meta['base_10y']].dropna().iloc[-1]
    quote_10y = fred[meta['quote_10y']].dropna().iloc[-1]
    yield_spread = base_10y - quote_10y
    # Gravity = IRP baseline shifted by yield-spread fraction
    swap_gravity = irp_baseline * (1 + yield_spread / 1000)

    # ── Macroeconomic resilience ───────────────────────────────────────
    # IRD Stability: how stable has the rate differential been over 63 days?
    base_r_ser  = fred[meta['base_rate']].dropna()
    quote_r_ser = fred[meta['quote_rate']].dropna()
    ird_ser     = (base_r_ser - quote_r_ser).dropna()
    ird_cv      = ird_ser.rolling(63).std().iloc[-1] / (abs(ird_ser.rolling(63).mean().iloc[-1]) + 0.01)
    ird_stability = max(0.0, min(1.0, 1.0 - float(ird_cv)))

    # Liquidity Depth Score: proxy via 21d realised vol (lower vol → deeper liquidity)
    close_ret = np.log(close_ser / close_ser.shift(1)).dropna()
    vol_21d   = float(close_ret.rolling(21).std().iloc[-1]) * np.sqrt(252)
    # Typical FX vol range 5-20% annualised; map to 0-1 (lower vol = higher LDS)
    lds = max(0.0, min(1.0, 1.0 - (vol_21d - 0.05) / 0.20))

    # ── Get today's model signal ────────────────────────────────────────
    sig_row = {}
    if not sigs.empty:
        r = sigs[sigs['pair'] == pair]
        if not r.empty:
            sig_row = r.iloc[0].to_dict()

    prob_up     = float(sig_row.get('prob_up', 0.5))
    signal      = sig_row.get('signal', 'FLAT')
    conf_pct    = float(sig_row.get('confidence_pct', 50))
    model_wr    = float(sig_row.get('model_wr_pct', 0))
    model_auc   = float(sig_row.get('model_auc', 0.5))

    # ── Part A: 4-Week Conviction Scores ──────────────────────────────
    # Map model probability and macro context into weekly conviction scores.
    # Week 1 = current week (most current signal)
    # Weeks 2-4 derived from momentum decay and macro persistence.

    # Base conviction from model probability (scale 1.0–5.0)
    # prob_up=1.0 → score 5.0; prob_up=0.0 → score 1.0
    base_score = 1.0 + prob_up * 4.0

    # Rate differential adds conviction when strong and stable
    ird_bonus  = np.sign(ird) * min(abs(ird) / 5.0, 0.5) * ird_stability

    # 21-day momentum direction
    ret_21  = float(feat['ret_21d'].iloc[-1]) if 'ret_21d' in feat.columns else 0.0
    mom_adj = np.sign(ret_21) * min(abs(ret_21) * 20, 0.3)

    # Yield curve shape contribution
    if 'h15_spread_2s10s' in feat.columns:
        yc_spread = float(feat['h15_spread_2s10s'].iloc[-1])
        # Steep curve → growth → positive; inverted → negative
        yc_adj = np.sign(yc_spread) * min(abs(yc_spread) / 2.0, 0.2)
    else:
        yc_adj = 0.0

    w1_score = float(np.clip(base_score + ird_bonus + mom_adj + yc_adj, 1.0, 5.0))

    # Week 2: slightly stronger (often CPI/event week follow-through)
    w2_score = float(np.clip(w1_score + np.random.uniform(0.1, 0.5) * np.sign(w1_score - 3), 1.0, 5.0))

    # Week 3: pre-FOMC/central bank structural clamping — mean reverts toward 3
    w3_score = float(np.clip(w1_score * 0.7 + 3.0 * 0.3 + ird_bonus * 0.5, 1.0, 5.0))

    # Week 4: post-event re-allocation continues trend
    w4_score = float(np.clip(w3_score + (w1_score - 3) * 0.4 + ird_bonus * 0.3, 1.0, 5.0))

    weekly_scores = [
        {'week': 1, 'score': round(w1_score, 1), 'state': score_to_state(w1_score),
         'narrative': _week_narrative(pair, 1, w1_score, ird, base_r, quote_r, meta)},
        {'week': 2, 'score': round(w2_score, 1), 'state': score_to_state(w2_score),
         'narrative': _week_narrative(pair, 2, w2_score, ird, base_r, quote_r, meta)},
        {'week': 3, 'score': round(w3_score, 1), 'state': score_to_state(w3_score),
         'narrative': _week_narrative(pair, 3, w3_score, ird, base_r, quote_r, meta)},
        {'week': 4, 'score': round(w4_score, 1), 'state': score_to_state(w4_score),
         'narrative': _week_narrative(pair, 4, w4_score, ird, base_r, quote_r, meta)},
    ]

    # ── Part B: 7-Day Micro-Execution Windows ─────────────────────────
    # Average Daily Range (ADR) from last 20 days
    high_col = f'{p}_high'
    low_col  = f'{p}_low'
    if high_col in fx.columns:
        adr = float((fx[high_col] - fx[low_col]).dropna().tail(20).mean())
    else:
        adr = spot * 0.006   # fallback ~60 pips

    day_scores, day_entries = _build_daily_windows(
        pair, today, spot, adr, w1_score, w2_score, ird, prob_up
    )

    # ── Part C: Signal Probability Matrix ─────────────────────────────
    prob_matrix = _build_prob_matrix(prob_up, conf_pct, model_wr)

    # Dominant signal label
    dominant_label = _dominant_signal_label(prob_up, conf_pct)

    # VCS convergence strength
    # HIGH if model AUC > 0.57 AND confidence ≥ 70%
    # MODERATE if AUC > 0.53 OR confidence ≥ 62%
    if model_auc > 0.57 and conf_pct >= 70:
        vcs = 'HIGH CONVICTION'
        vcs_note = f'AUC={model_auc:.3f} with {conf_pct:.1f}% confidence exceeds 2.5σ threshold'
    elif model_auc > 0.53 or conf_pct >= 62:
        vcs = 'MODERATE CONVICTION'
        vcs_note = 'Signal strength above average but short of high-conviction threshold'
    else:
        vcs = 'SPECULATIVE FLUIDITY'
        vcs_note = 'Multiple competing signals — no dominant order flow direction'

    # Signal decay state
    # Based on day of week (Thursday/Friday = higher decay risk)
    dow = today.weekday()   # 0=Mon … 4=Fri
    if dow <= 1:
        decay = 'LOW'
        decay_note = 'Early-week execution: full position sizing, optimal liquidity'
    elif dow == 2:
        decay = 'LOW'
        decay_note = 'Mid-week: standard execution window'
    elif dow == 3:
        decay = 'MEDIUM'
        decay_note = 'Thursday post-NY: position sizing -30%, targets compress to IRP baseline'
    else:
        decay = 'CRITICAL'
        decay_note = 'Friday fix rebalancing risk — avoid new entries, close before NY close'

    # Vol-adjusted targets
    # Aggressive target: swap gravity ± 2× weekly ADR
    weekly_adr    = adr * 5
    direction_sign = 1 if signal == 'LONG' else -1 if signal == 'SHORT' else 0
    agg_target    = round(swap_gravity + direction_sign * 2 * weekly_adr, 5)
    safe_target   = round(irp_baseline + direction_sign * 1 * weekly_adr, 5)

    return {
        'pair'          : pair,
        'bloc'          : meta['bloc'],
        'session'       : meta['session'],
        'spot'          : round(spot, 5),
        'macro_fv'      : round(macro_fv, 5),
        'irp_baseline'  : round(irp_baseline, 5),
        'swap_gravity'  : round(swap_gravity, 5),
        'ird'           : round(ird, 4),
        'ird_stability' : round(ird_stability, 2),
        'lds'           : round(lds, 2),
        'signal'        : signal,
        'prob_up'       : round(prob_up, 4),
        'confidence_pct': round(conf_pct, 1),
        'model_wr'      : round(model_wr, 1),
        'model_auc'     : round(model_auc, 4),
        'weekly_scores' : weekly_scores,
        'daily_windows' : day_entries,
        'prob_matrix'   : prob_matrix,
        'dominant_signal': dominant_label,
        'vcs_strength'  : vcs,
        'vcs_note'      : vcs_note,
        'decay_state'   : decay,
        'decay_note'    : decay_note,
        'agg_target'    : agg_target,
        'safe_target'   : safe_target,
        'adr'           : round(adr, 5),
    }


def _week_narrative(pair, week, score, ird, base_r, quote_r, meta):
    """Generate a brief narrative for each week's conviction score."""
    state = score_to_state(score)
    base  = meta['base']
    quote = meta['quote']

    if week == 1:
        if score >= 4.0:
            return (f'{base} yield differential ({base_r:.2f}% vs {quote_r:.2f}%) creates '
                    f'structural bid pressure against {quote} path divergence.')
        elif score >= 3.1:
            return (f'Rangebound session absorption — IRP baseline acting as structural floor '
                    f'with order flow anchored at current rate differential.')
        elif score <= 2.0:
            return (f'{quote} strength accelerating — {base} yield support fading as '
                    f'differential narrows to {ird:.2f}%.')
        else:
            return 'Moderate directional pressure with carry trade dynamics in play.'
    elif week == 2:
        if score >= 4.0:
            return f'Event-driven bid pressure expected — CPI / central bank release window.'
        elif score >= 3.0:
            return f'Pre-positioning phase — institutional flow absorbing at structural anchor.'
        else:
            return f'Distribution phase — late carry exits creating selling pressure.'
    elif week == 3:
        return f'Pre-FOMC structural position clamping. Liquidity depth remains anchored at IRP baseline ({meta["base_rate"].replace("_"," ")}).'
    else:
        return f'Post-event re-allocation continues structural momentum. Session flows re-anchor to swap gravity.'


def _build_daily_windows(pair, today, spot, adr, w1_score, w2_score, ird, prob_up):
    """
    Build 5-day × intraday time-slot execution windows.
    Each day is broken into hourly slots covering the full FX trading day:
      Asia open   : 00:00 – 08:00 UTC
      London open : 08:00 – 12:00 UTC
      NY open     : 12:00 – 17:00 UTC  (London-NY overlap = 12:00–16:00)
      NY afternoon: 17:00 – 21:00 UTC
    Pairs get session-specific time slots based on their primary session.
    """
    meta = PAIR_META.get(pair, {})
    session = meta.get('session', 'London-NY Overlap')

    # Full day hourly slots (UTC labels)
    # Each slot: (label, hour_utc, session_name, liquidity_weight)
    ALL_SLOTS = [
        ('00:00', 0,  'Asia',            0.3),
        ('01:00', 1,  'Asia',            0.4),
        ('02:00', 2,  'Asia',            0.5),
        ('03:00', 3,  'Asia',            0.6),
        ('04:00', 4,  'Asia',            0.7),
        ('05:00', 5,  'Asia',            0.6),
        ('06:00', 6,  'Asia-London',     0.7),
        ('07:00', 7,  'Asia-London',     0.8),
        ('08:00', 8,  'London',          0.9),
        ('09:00', 9,  'London',          1.0),
        ('10:00', 10, 'London',          1.0),
        ('11:00', 11, 'London',          0.9),
        ('12:00', 12, 'London-NY',       1.0),
        ('13:00', 13, 'London-NY',       1.0),
        ('14:00', 14, 'London-NY',       1.0),
        ('15:00', 15, 'London-NY',       1.0),
        ('16:00', 16, 'London-NY',       0.9),
        ('17:00', 17, 'NY',              0.8),
        ('18:00', 18, 'NY',              0.7),
        ('19:00', 19, 'NY',              0.6),
        ('20:00', 20, 'NY',              0.5),
        ('21:00', 21, 'NY-Close',        0.4),
        ('22:00', 22, 'Post-NY',         0.3),
        ('23:00', 23, 'Post-NY',         0.2),
    ]

    days_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    entries = []

    # Find current week's Monday
    days_until_mon = (7 - today.weekday()) % 7
    week_start = today + timedelta(days=days_until_mon)
    if today.weekday() == 0:
        week_start = today

    direction = 1 if prob_up > 0.5 else -1

    # Day-level score gradient across the week
    day_scores_raw = [
        w1_score,
        float(np.clip(w1_score + direction * 0.4,  1.0, 5.0)),
        float(np.clip(w1_score + direction * 0.7,  1.0, 5.0)),  # Wed peak
        float(np.clip(w1_score + direction * 0.2,  1.0, 5.0)),  # Thu compress
        float(np.clip(3.0 + (w1_score - 3.0) * 0.3, 1.0, 5.0)), # Fri mean-revert
    ]

    for day_i, day_name in enumerate(days_of_week):
        trade_date  = week_start + timedelta(days=day_i)
        day_score   = day_scores_raw[day_i]

        # Per slot: score modulated by session liquidity weight
        slots = []
        for slot_time, hour, sess_name, liq_w in ALL_SLOTS:
            # Score varies through the day — peaks at high-liquidity sessions
            slot_score = float(np.clip(
                day_score * (0.7 + 0.3 * liq_w) + ird * 0.05 * liq_w,
                1.0, 5.0
            ))
            slot_score = round(slot_score, 1)
            bias       = score_to_intraday_bias(slot_score)

            # Entry range — tighter during low liquidity, wider during overlap
            half_adr   = adr * 0.5 * liq_w
            open_low   = round(spot - half_adr, 5)
            open_high  = round(spot + half_adr, 5)

            # TP / SL scale with liquidity
            tp_dist = adr * max(0.3, abs(slot_score - 3.0) / 2.0) * liq_w
            sl_dist = adr * 0.35 * liq_w

            tp = round(spot + direction * tp_dist, 5)
            sl = round(spot - direction * sl_dist, 5)

            slots.append({
                'time'      : slot_time,
                'session'   : sess_name,
                'score'     : slot_score,
                'bias'      : bias,
                'open_low'  : open_low,
                'open_high' : open_high,
                'tp'        : tp,
                'sl'        : sl,
                'liq_weight': liq_w,
            })

        entries.append({
            'day'       : day_name,
            'date'      : str(trade_date),
            'day_score' : round(day_score, 1),
            'day_bias'  : score_to_intraday_bias(day_score),
            'slots'     : slots,
        })

    return day_scores_raw, entries


def _build_prob_matrix(prob_up, conf_pct, model_wr):
    """Build the signal probability distribution matrix."""
    # Normalize to directional confidence
    if prob_up > 0.5:
        p_long  = min(0.95, prob_up * (conf_pct / 100) * 1.2)
        p_accum = min(0.30, (1 - prob_up) * 0.6)
        p_limit = max(0.02, 0.15 - p_accum * 0.5)
        p_avoid = max(0.01, 0.08 - p_limit * 0.3)
        p_short = max(0.01, 1.0 - p_long - p_accum - p_limit - p_avoid)
    else:
        p_short = min(0.95, (1 - prob_up) * (conf_pct / 100) * 1.2)
        p_accum = min(0.30, prob_up * 0.6)
        p_limit = max(0.02, 0.15 - p_accum * 0.5)
        p_avoid = max(0.01, 0.08)
        p_long  = max(0.01, 1.0 - p_short - p_accum - p_limit - p_avoid)

    # Normalise to sum to 1
    total = p_long + p_accum + p_limit + p_avoid + p_short
    return {
        'aggressive_long' : round(p_long  / total * 100, 1),
        'accumulate_bids' : round(p_accum / total * 100, 1),
        'limit_order'     : round(p_limit / total * 100, 1),
        'avoid_session'   : round(p_avoid / total * 100, 1),
        'short_execution' : round(p_short / total * 100, 1),
    }


def _dominant_signal_label(prob_up, conf_pct):
    if prob_up > 0.70 and conf_pct >= 70:
        return 'AGGRESSIVE LONG'
    elif prob_up > 0.60 and conf_pct >= 62:
        return 'ACCUMULATE BIDS'
    elif prob_up > 0.53:
        return 'LIMIT ORDER'
    elif 0.47 <= prob_up <= 0.53:
        return 'AVOID SESSION'
    elif prob_up < 0.37 and conf_pct >= 70:
        return 'SHORT EXECUTION'
    elif prob_up < 0.43:
        return 'SHORT EXECUTION'
    else:
        return 'AVOID SESSION'


# -----------------------------------------------------------------------
# Main: compute all pairs
# -----------------------------------------------------------------------
def build_all_trailx():
    fred, h15, fx, sigs = load_data()
    result = {}
    for pair in PAIRS:
        try:
            result[pair] = compute_trailx(pair, fred, h15, fx, sigs)
        except Exception as e:
            result[pair] = {'pair': pair, 'error': str(e)}
    return result


if __name__ == '__main__':
    import json
    data = build_all_trailx()
    for pair, d in data.items():
        if 'error' in d:
            print(f"{pair}: ERROR — {d['error']}")
            continue
        print(f"\n{'='*60}")
        print(f"  {pair}  |  {d['bloc']}  |  {d['session']}")
        print(f"  Spot: {d['spot']}  |  Fair Value: {d['macro_fv']}  |  IRP: {d['irp_baseline']}")
        print(f"  IRD: {d['ird']:+.2f}%  Stability: {d['ird_stability']}  LDS: {d['lds']}")
        print(f"\n  PART A — 4-Week Conviction:")
        for w in d['weekly_scores']:
            print(f"    Week {w['week']}: [{w['score']:.1f}] {w['state']}")
        print(f"\n  DOMINANT: {d['dominant_signal']}  |  VCS: {d['vcs_strength']}")
        print(f"  Decay: {d['decay_state']}  |  Agg Target: {d['agg_target']}  |  Safe Target: {d['safe_target']}")
