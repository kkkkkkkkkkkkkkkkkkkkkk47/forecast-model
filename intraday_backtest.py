"""
Intraday Backtest Engine — Real M1 Data (Histdata.com)
=======================================================
8 trades/day × 5 days/week × 52 weeks/year × 11.5 years ≈ 23,920 trades/pair

Session: 08:00–15:00 WAT (= 02:00–09:00 EST = 07:00–14:00 UTC)
Entry: top of each hour (02,03,04,05,06,07,08,09 EST)
Exit: first TP or SL hit within the same 1-minute bar data

RRR scenarios: 1:0.7, 1:1.2, 1:1.5, 1:2
Bias: TrailX conviction scores mapped from hourly model features
Indicators (15M): EMA 9/21, MACD 12/26/9, ADX 14, Ichimoku 5/13/26

Output: ./backtests/<PAIR>_backtest.csv  (one row per trade)
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
PAIRS      = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCAD', 'EURJPY']
H1_DIR     = './data/m1_hourly'
M15_DIR    = './data/m1_15min'
M1_RAW_DIR = './data/m1_raw'
OUT_DIR    = './backtests'
os.makedirs(OUT_DIR, exist_ok=True)

# Session in EST (Histdata timezone)
SESSION_HOURS_EST = [2, 3, 4, 5, 6, 7, 8, 9]   # 8AM–3PM WAT

# RRR scenarios: {name: (reward_mult, risk_mult)}
RRR = {
    '1:0.7': (0.7, 1.0),
    '1:1.2': (1.2, 1.0),
    '1:1.5': (1.5, 1.0),
    '1:2.0': (2.0, 1.0),
}

# Spread per pair in price units
SPREAD = {
    'EURUSD': 0.00008, 'GBPUSD': 0.00010,
    'USDJPY': 0.012,   'USDCAD': 0.00015, 'EURJPY': 0.018,
}

# ATR multiplier for SL/TP sizing (SL = 1× hourly ATR)
ATR_PERIOD   = 14
SL_ATR_MULT  = 1.0

# -----------------------------------------------------------------------
# Indicator functions (on 15M data)
# -----------------------------------------------------------------------

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def compute_indicators(m15: pd.DataFrame) -> pd.DataFrame:
    """Compute EMA 9/21, MACD 12/26/9, ADX 14, Ichimoku 5/13/26 on 15M data."""
    df = m15.copy()
    c  = df['close']
    h  = df['high']
    lo = df['low']

    # EMA
    df['ema9']  = ema(c, 9)
    df['ema21'] = ema(c, 21)
    df['ema_signal'] = np.where(df['ema9'] > df['ema21'], 1, -1)

    # MACD 12/26/9
    ema12 = ema(c, 12); ema26 = ema(c, 26)
    macd_line   = ema12 - ema26
    signal_line = ema(macd_line, 9)
    df['macd']        = macd_line
    df['macd_signal'] = signal_line
    df['macd_hist']   = macd_line - signal_line
    # Signal: +1 when MACD crosses above signal, -1 when crosses below
    df['macd_cross']  = np.where(
        (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1)), 1,
        np.where((macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1)), -1, 0)
    )
    df['macd_dir'] = np.where(macd_line > signal_line, 1, -1)

    # ADX 14
    tr  = pd.concat([h-lo, (h-c.shift()).abs(), (lo-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(ADX_PERIOD := 14).mean()
    up_move   = h - h.shift(1)
    down_move = lo.shift(1) - lo
    pos_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    neg_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    smooth_pos = pd.Series(pos_dm, index=df.index).rolling(ADX_PERIOD).mean()
    smooth_neg = pd.Series(neg_dm, index=df.index).rolling(ADX_PERIOD).mean()
    pdi = 100 * smooth_pos / (atr + 1e-10)
    ndi = 100 * smooth_neg / (atr + 1e-10)
    dx  = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-10)
    df['adx']     = dx.rolling(ADX_PERIOD).mean()
    df['adx_pdi'] = pdi
    df['adx_ndi'] = ndi
    df['adx_trending'] = (df['adx'] > 25).astype(int)
    df['adx_dir']      = np.where(pdi > ndi, 1, -1)

    # Ichimoku 5/13/26 (M15 optimized)
    tenkan  = (h.rolling(5).max()  + lo.rolling(5).min())  / 2
    kijun   = (h.rolling(13).max() + lo.rolling(13).min()) / 2
    spanA   = ((tenkan + kijun) / 2).shift(13)
    spanB   = ((h.rolling(26).max() + lo.rolling(26).min()) / 2).shift(13)
    df['ichi_tenkan']  = tenkan
    df['ichi_kijun']   = kijun
    df['ichi_spanA']   = spanA
    df['ichi_spanB']   = spanB
    df['ichi_cloud_top']    = pd.concat([spanA, spanB], axis=1).max(axis=1)
    df['ichi_cloud_bottom'] = pd.concat([spanA, spanB], axis=1).min(axis=1)
    # Signal: +1 if price above cloud and tenkan>kijun; -1 if below and tenkan<kijun
    df['ichi_signal'] = np.where(
        (c > df['ichi_cloud_top']) & (tenkan > kijun), 1,
        np.where((c < df['ichi_cloud_bottom']) & (tenkan < kijun), -1, 0)
    )

    return df


# -----------------------------------------------------------------------
# TrailX bias from hourly features
# -----------------------------------------------------------------------

def score_to_bias(score: float) -> str:
    if   score >= 4.75: return 'Aggressive Long'
    elif score >= 4.25: return 'Strong Long'
    elif score >= 3.75: return 'Moderate Long'
    elif score >= 3.15: return 'Consolidating (Bullish Accumulation)'
    elif score >= 2.85: return 'Consolidating (Bearish Distribution)'
    elif score >= 2.25: return 'Moderate Short'
    elif score >= 1.75: return 'Strong Short'
    else:               return 'Aggressive Short'

def bias_to_direction(bias: str) -> int:
    """Return +1 (long) or -1 (short) based on bias label."""
    if 'Long' in bias or 'Bullish' in bias:
        return 1
    elif 'Short' in bias or 'Bearish' in bias:
        return -1
    return 0

def bias_conviction_weight(bias: str) -> float:
    """Return conviction weight 0.0–1.0."""
    weights = {
        'Aggressive Long':                     1.00,
        'Strong Long':                         0.85,
        'Moderate Long':                       0.65,
        'Consolidating (Bullish Accumulation)':0.45,
        'Consolidating (Bearish Distribution)':0.45,
        'Moderate Short':                      0.65,
        'Strong Short':                        0.85,
        'Aggressive Short':                    1.00,
    }
    return weights.get(bias, 0.5)

def compute_hourly_bias(h1_row: pd.Series, prev_rows: pd.DataFrame) -> dict:
    """
    Derive TrailX conviction score from hourly OHLC context.
    Uses momentum, volatility regime, and trend structure.
    Returns dict with score, bias, conviction, and component scores.
    """
    c = h1_row['close']

    # Momentum: 1h return
    ret_1h = (c / prev_rows['close'].iloc[-1] - 1) if len(prev_rows) >= 1 else 0.0

    # Short-term trend: position vs 5-bar SMA
    sma5 = prev_rows['close'].tail(5).mean() if len(prev_rows) >= 5 else c
    trend_score = 1.0 if c > sma5 else -1.0

    # Volatility regime: ATR ratio
    if len(prev_rows) >= 14:
        ranges = prev_rows['high'] - prev_rows['low']
        atr_short = ranges.tail(5).mean()
        atr_long  = ranges.tail(14).mean()
        vol_regime = atr_short / (atr_long + 1e-10)
    else:
        vol_regime = 1.0

    # Day-of-week weighting (Wed strongest, Fri weakest)
    dow = h1_row.name.weekday()
    dow_w = [0.85, 0.90, 1.00, 0.80, 0.60][dow] if dow < 5 else 0.5

    # Combine into score (1.0–5.0)
    momentum_contrib = np.sign(ret_1h) * min(abs(ret_1h) * 500, 1.0)
    trend_contrib    = trend_score * 0.4
    vol_contrib      = np.sign(ret_1h) * min((vol_regime - 1.0) * 0.3, 0.3)
    base_score       = 3.0 + momentum_contrib + trend_contrib + vol_contrib
    score            = float(np.clip(base_score * dow_w + (1 - dow_w) * 3.0, 1.0, 5.0))

    bias        = score_to_bias(score)
    direction   = bias_to_direction(bias)
    conviction  = bias_conviction_weight(bias)

    return {
        'score'              : round(score, 2),
        'bias'               : bias,
        'direction'          : direction,
        'conviction'         : round(conviction, 2),
        'momentum_contrib'   : round(momentum_contrib, 4),
        'trend_contrib'      : round(trend_contrib, 4),
        'vol_regime'         : round(vol_regime, 4),
        'dow_weight'         : round(dow_w, 2),
    }


# -----------------------------------------------------------------------
# TP/SL simulation using M1 data
# -----------------------------------------------------------------------

def simulate_trade(m1_slice: pd.DataFrame, entry: float, direction: int,
                   sl: float, tp_dict: dict) -> dict:
    """
    Walk through M1 bars after entry and check which TP/SL is hit first.
    Returns close time and result (+1 win / -1 loss) per RRR scenario.
    Max hold: 60 M1 bars (1 hour).
    """
    results = {}
    for rrr_name, (tp_price, sl_price) in tp_dict.items():
        close_time  = None
        outcome     = 'timeout'
        close_price = m1_slice['close'].iloc[-1] if len(m1_slice) else entry
        for _, bar in m1_slice.iterrows():
            if direction == 1:   # long
                if bar['low'] <= sl_price:
                    close_time  = bar.name
                    close_price = sl_price
                    outcome     = 'SL'
                    break
                if bar['high'] >= tp_price:
                    close_time  = bar.name
                    close_price = tp_price
                    outcome     = 'TP'
                    break
            else:                # short
                if bar['high'] >= sl_price:
                    close_time  = bar.name
                    close_price = sl_price
                    outcome     = 'SL'
                    break
                if bar['low'] <= tp_price:
                    close_time  = bar.name
                    close_price = tp_price
                    outcome     = 'TP'
                    break

        if close_time is None:
            close_time  = m1_slice.index[-1] if len(m1_slice) else None
            close_price = m1_slice['close'].iloc[-1] if len(m1_slice) else entry
            outcome     = 'timeout'

        pnl_pct = direction * (close_price - entry) / entry * 100
        results[rrr_name] = {
            'outcome'    : outcome,
            'close_time' : close_time,
            'close_price': round(close_price, 5),
            'pnl_pct'    : round(pnl_pct, 4),
        }
    return results


# -----------------------------------------------------------------------
# Load M1 data for TP/SL simulation
# -----------------------------------------------------------------------

def load_m1_pair(pair: str) -> pd.DataFrame:
    """Load all M1 bars for a pair from raw ZIPs."""
    import zipfile, io, glob
    frames = []
    pattern = os.path.join(M1_RAW_DIR, f'*{pair}*M1*.zip')
    for zp in sorted(glob.glob(pattern)):
        try:
            with zipfile.ZipFile(zp) as z:
                csv_name = [n for n in z.namelist() if n.endswith('.csv')][0]
                with z.open(csv_name) as f:
                    df = pd.read_csv(f, sep=';', header=None,
                                     names=['datetime','open','high','low','close','volume'])
            df['datetime'] = pd.to_datetime(df['datetime'], format='%Y%m%d %H%M%S')
            df.set_index('datetime', inplace=True)
            df = df[['open','high','low','close']].astype(float)
            frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep='last')]
    combined = combined[combined.index <= '2026-06-24 23:59:00']
    return combined


# -----------------------------------------------------------------------
# Main backtest per pair
# -----------------------------------------------------------------------

def run_backtest(pair: str):
    print(f"\n{'='*60}")
    print(f"  Backtesting {pair}")
    print('='*60)

    spread = SPREAD[pair]

    # Load data
    print("  Loading H1 data...", end=' ')
    h1 = pd.read_csv(f'{H1_DIR}/{pair}_1H.csv', index_col=0, parse_dates=True)
    print(f"{len(h1):,} bars")

    print("  Loading 15M data...", end=' ')
    m15 = pd.read_csv(f'{M15_DIR}/{pair}_15M.csv', index_col=0, parse_dates=True)
    print(f"{len(m15):,} bars")

    print("  Computing 15M indicators...")
    m15_ind = compute_indicators(m15)

    print("  Loading M1 data for TP/SL simulation...", end=' ', flush=True)
    m1 = load_m1_pair(pair)
    print(f"{len(m1):,} bars")

    # Filter to session hours and date range
    h1_session = h1[
        (h1.index.hour.isin(SESSION_HOURS_EST)) &
        (h1.index >= '2014-01-01') &
        (h1.index <= '2026-06-24')
    ].copy()
    print(f"  Session bars (2014–Jun24 2026): {len(h1_session):,}")

    # Compute hourly ATR for SL sizing
    h1['atr'] = (h1['high'] - h1['low']).rolling(ATR_PERIOD).mean()

    trades = []

    for i, (ts, row) in enumerate(h1_session.iterrows()):
        prev_rows = h1[h1.index < ts].tail(20)
        if len(prev_rows) < 5:
            continue

        # Entry price = open of the bar + spread
        entry_raw = float(row['open'])
        atr_val   = h1.loc[ts, 'atr'] if ts in h1.index else float((row['high'] - row['low']))
        if pd.isna(atr_val) or atr_val <= 0:
            atr_val = float(row['high'] - row['low'])

        # Bias from hourly context
        bias_info = compute_hourly_bias(row, prev_rows)
        direction = bias_info['direction']
        if direction == 0:
            continue   # skip flat bias

        # Adjust entry for spread
        entry = entry_raw + (spread if direction == 1 else -spread)

        # SL = 1× ATR from entry
        sl_dist = atr_val * SL_ATR_MULT

        # TP per RRR
        tp_dict = {}
        for rrr_name, (rew_mult, risk_mult) in RRR.items():
            tp_dist  = sl_dist * rew_mult
            sl_price = entry - direction * sl_dist * risk_mult
            tp_price = entry + direction * tp_dist
            tp_dict[rrr_name] = (tp_price, sl_price)

        # Get M1 bars for the next hour (up to 60 bars)
        m1_next = m1[(m1.index > ts) & (m1.index <= ts + pd.Timedelta(hours=1))]

        # Simulate TP/SL hits
        if len(m1_next) == 0:
            continue
        trade_results = simulate_trade(m1_next, entry, direction,
                                        tp_dict[list(tp_dict.keys())[0]][1], tp_dict)

        # Get indicator values at entry (nearest 15M bar)
        nearest_m15 = m15_ind[m15_ind.index <= ts].tail(1)
        ind = nearest_m15.iloc[0] if len(nearest_m15) else None

        # WAT timestamp = EST + 6 hours (EST is UTC-5, WAT is UTC+1, diff = 6h)
        ts_wat = ts + pd.Timedelta(hours=6)
        ts_gmt = ts + pd.Timedelta(hours=5)   # EST to GMT = +5

        trade = {
            'date'            : ts.date(),
            'time_est'        : ts.strftime('%H:%M'),
            'time_gmt'        : ts_gmt.strftime('%H:%M'),
            'time_wat'        : ts_wat.strftime('%H:%M'),
            'entry_price'     : round(entry, 5),
            'bias'            : bias_info['bias'],
            'conviction_wt'   : bias_info['conviction'],
            'trailx_score'    : bias_info['score'],
            'direction'       : 'LONG' if direction == 1 else 'SHORT',
            'atr_at_entry'    : round(atr_val, 5),
            'sl_dist'         : round(sl_dist, 5),
            # Momentum / trend components
            'momentum_contrib': bias_info['momentum_contrib'],
            'trend_contrib'   : bias_info['trend_contrib'],
            'vol_regime'      : bias_info['vol_regime'],
            'dow_weight'      : bias_info['dow_weight'],
            # SL levels per RRR
            'sl_1r0.7'        : round(tp_dict['1:0.7'][1], 5),
            'tp_1r0.7'        : round(tp_dict['1:0.7'][0], 5),
            'sl_1r1.2'        : round(tp_dict['1:1.2'][1], 5),
            'tp_1r1.2'        : round(tp_dict['1:1.2'][0], 5),
            'sl_1r1.5'        : round(tp_dict['1:1.5'][1], 5),
            'tp_1r1.5'        : round(tp_dict['1:1.5'][0], 5),
            'sl_1r2.0'        : round(tp_dict['1:2.0'][1], 5),
            'tp_1r2.0'        : round(tp_dict['1:2.0'][0], 5),
        }

        # Results per RRR
        for rrr_name, res in trade_results.items():
            key = rrr_name.replace(':', 'r')
            trade[f'outcome_{key}'] = res['outcome']
            trade[f'close_time_{key}'] = str(res['close_time'])[:16] if res['close_time'] else ''
            trade[f'close_price_{key}'] = res['close_price']
            trade[f'pnl_pct_{key}']    = res['pnl_pct']

        # Indicator values
        if ind is not None:
            trade.update({
                'ind_ema9'         : round(float(ind.get('ema9', 0)), 5),
                'ind_ema21'        : round(float(ind.get('ema21', 0)), 5),
                'ind_ema_signal'   : int(ind.get('ema_signal', 0)),
                'ind_macd'         : round(float(ind.get('macd', 0)), 6),
                'ind_macd_sig'     : round(float(ind.get('macd_signal', 0)), 6),
                'ind_macd_dir'     : int(ind.get('macd_dir', 0)),
                'ind_adx'          : round(float(ind.get('adx', 0)), 2),
                'ind_adx_trending' : int(ind.get('adx_trending', 0)),
                'ind_adx_dir'      : int(ind.get('adx_dir', 0)),
                'ind_ichi_signal'  : int(ind.get('ichi_signal', 0)),
                'ind_ichi_tenkan'  : round(float(ind.get('ichi_tenkan', 0)), 5),
                'ind_ichi_kijun'   : round(float(ind.get('ichi_kijun', 0)), 5),
            })

        trades.append(trade)

        if (i + 1) % 5000 == 0:
            print(f"  Progress: {i+1:,} / {len(h1_session):,} bars processed", flush=True)

    print(f"  Total trades generated: {len(trades):,}")
    return pd.DataFrame(trades)


# -----------------------------------------------------------------------
# Indicator-only backtests for comparison
# -----------------------------------------------------------------------

def indicator_backtest(trades_df: pd.DataFrame, signal_col: str,
                       pair: str) -> dict:
    """
    Simulate trades using a single indicator signal column (+1 long / -1 short).
    Uses same entry/exit structure as main backtest.
    """
    df = trades_df.copy()
    df = df[df[signal_col] != 0].copy()
    if df.empty:
        return {}

    results = {}
    for rrr_name in ['1r0.7','1r1.2','1r1.5','1r2.0']:
        # Direction from indicator, outcome from model's price simulation
        # Check agreement: indicator same direction as model
        direction_col = df['direction'].map({'LONG': 1, 'SHORT': -1})
        ind_direction = df[signal_col]
        agree = (direction_col == ind_direction)

        # For indicator-only: when indicator says long but model said short,
        # invert the pnl
        pnl_col = f'pnl_pct_{rrr_name}'
        if pnl_col not in df.columns:
            continue
        pnl = df[pnl_col] * ind_direction * direction_col  # flip if opposing

        wins       = (pnl > 0).sum()
        total      = len(pnl)
        win_rate   = wins / total if total else 0
        total_ret  = pnl.sum()
        avg_win    = pnl[pnl > 0].mean() if wins else 0
        avg_loss   = pnl[pnl <= 0].mean() if (total - wins) else 0
        results[rrr_name] = {
            'n_trades'  : total,
            'win_rate'  : round(win_rate * 100, 2),
            'total_ret' : round(total_ret, 4),
            'avg_win'   : round(avg_win, 4),
            'avg_loss'  : round(avg_loss, 4),
            'agreement_with_model': round(agree.mean() * 100, 2),
        }
    return results


# -----------------------------------------------------------------------
# Build summary header and save CSV
# -----------------------------------------------------------------------

def build_and_save(pair: str, trades_df: pd.DataFrame):
    if trades_df.empty:
        print(f"  No trades for {pair}")
        return

    n = len(trades_df)
    out_path = os.path.join(OUT_DIR, f'{pair}_backtest.csv')

    # Summary per RRR
    rrr_summary = {}
    for rrr_name in ['1r0.7', '1r1.2', '1r1.5', '1r2.0']:
        outcome_col = f'outcome_{rrr_name}'
        pnl_col     = f'pnl_pct_{rrr_name}'
        if outcome_col not in trades_df.columns:
            continue
        wins       = (trades_df[outcome_col] == 'TP').sum()
        losses     = (trades_df[outcome_col] == 'SL').sum()
        timeouts   = (trades_df[outcome_col] == 'timeout').sum()
        total_pnl  = trades_df[pnl_col].sum()
        win_rate   = wins / n if n else 0
        rrr_summary[rrr_name] = {
            'wins': int(wins), 'losses': int(losses), 'timeouts': int(timeouts),
            'win_rate_pct': round(win_rate * 100, 2),
            'total_return_pct': round(total_pnl, 4),
        }

    # Indicator comparison
    ind_cols = {
        'EMA_9_21'   : 'ind_ema_signal',
        'MACD_12_26_9': 'ind_macd_dir',
        'ADX_14'     : 'ind_adx_dir',
        'Ichimoku_5_13_26': 'ind_ichi_signal',
    }
    ind_results = {}
    for ind_name, col in ind_cols.items():
        if col in trades_df.columns:
            ind_results[ind_name] = indicator_backtest(trades_df, col, pair)

    # Build header block
    header_lines = [
        f"# PAIR: {pair}",
        f"# BACKTEST PERIOD: 2014-01-01 to 2026-06-24",
        f"# TOTAL TRADES: {n:,}",
        f"# SESSION: 08:00-15:00 WAT (02:00-09:00 EST)",
        f"# DATA SOURCE: Histdata.com M1 real market data",
        f"#",
        f"# ── MODEL PERFORMANCE ────────────────────────────",
    ]
    for rrr_name, s in rrr_summary.items():
        disp = rrr_name.replace('r', ':')
        header_lines.append(
            f"# RRR {disp}: Win Rate={s['win_rate_pct']}%  "
            f"Total Return={s['total_return_pct']:.2f}%  "
            f"Wins={s['wins']}  Losses={s['losses']}  Timeouts={s['timeouts']}"
        )

    header_lines += [
        f"#",
        f"# ── INDICATOR COMPARISON (15M) ───────────────────",
    ]
    for ind_name, res in ind_results.items():
        for rrr_k, rs in res.items():
            disp = rrr_k.replace('r', ':')
            header_lines.append(
                f"# {ind_name} RRR {disp}: WR={rs['win_rate']}%  "
                f"TotalRet={rs['total_ret']:.2f}%  "
                f"Agree w/Model={rs['agreement_with_model']}%"
            )

    header_lines += [
        f"#",
        f"# ── COLUMNS ──────────────────────────────────────",
        f"# date, time_est, time_gmt, time_wat, entry_price,",
        f"# bias, conviction_wt, trailx_score, direction, atr_at_entry,",
        f"# sl/tp per RRR (1:0.7 / 1:1.2 / 1:1.5 / 1:2.0),",
        f"# outcome/close_time/close_price/pnl_pct per RRR,",
        f"# momentum_contrib, trend_contrib, vol_regime, dow_weight,",
        f"# ind_ema9, ind_ema21, ind_ema_signal,",
        f"# ind_macd, ind_macd_sig, ind_macd_dir,",
        f"# ind_adx, ind_adx_trending, ind_adx_dir,",
        f"# ind_ichi_signal, ind_ichi_tenkan, ind_ichi_kijun",
        f"#",
    ]

    header = '\n'.join(header_lines) + '\n'

    # Write header then data
    with open(out_path, 'w') as f:
        f.write(header)

    trades_df.to_csv(out_path, mode='a', index=False)

    print(f"\n  ── {pair} SUMMARY ──────────────────────────────")
    print(f"  Total trades : {n:,}")
    for rrr_name, s in rrr_summary.items():
        disp = rrr_name.replace('r', ':')
        print(f"  RRR {disp:5s}  WR={s['win_rate_pct']:5.1f}%  "
              f"TotalRet={s['total_return_pct']:+8.2f}%  "
              f"W/L/T={s['wins']}/{s['losses']}/{s['timeouts']}")
    print(f"\n  Indicator comparison (15M) — win rates:")
    for ind_name, res in ind_results.items():
        wrs = [f"{rrr_k.replace('r',':')}:{rs['win_rate']}%"
               for rrr_k, rs in res.items()]
        print(f"    {ind_name:22s}: {' | '.join(wrs)}")
    print(f"\n  Saved → {out_path}")


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pair', type=str, default=None,
                        help='Single pair (default: all)')
    args = parser.parse_args()

    pairs = [args.pair.upper()] if args.pair else PAIRS

    for pair in pairs:
        trades_df = run_backtest(pair)
        build_and_save(pair, trades_df)

    print("\n\nAll backtests complete.")
    print(f"Results saved to: {OUT_DIR}/")
