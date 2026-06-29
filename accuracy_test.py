"""
Current Accuracy Test — Live 15M Data (Last 60 Days)
======================================================
Tests the AAIM TrailX bias signal and 4 benchmark indicators
on the most recent 60 days of real 15-minute price data.

Entry: top of every hour during session (08:00-15:00 WAT)
Hold:  up to 60 minutes (first TP/SL hit, else timeout)
RRR:   1:0.7, 1:1.2, 1:1.5, 1:2.0
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

PAIRS   = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']
TICKERS = {
    'GBPUSD': 'GBPUSD=X', 'EURUSD': 'EURUSD=X',
    'USDJPY': 'USDJPY=X', 'USDCAD': 'USDCAD=X', 'EURJPY': 'EURJPY=X',
}
SPREAD = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.012,   'USDCAD': 0.00015, 'EURJPY': 0.018,
}
SESSION_HOURS = list(range(7, 15))   # 07:00–14:00 UTC = 08:00–15:00 WAT
RRR = {'1:0.7': 0.7, '1:1.2': 1.2, '1:1.5': 1.5, '1:2.0': 2.0}

# -----------------------------------------------------------------------
# Indicators
# -----------------------------------------------------------------------
def compute_indicators(df):
    c = df['Close']; h = df['High']; lo = df['Low']
    e9  = c.ewm(span=9,  adjust=False).mean()
    e21 = c.ewm(span=21, adjust=False).mean()
    df['ema_dir']  = np.where(e9 > e21, 1, -1)
    macd = e9.ewm(span=12,adjust=False).mean() - c.ewm(span=26,adjust=False).mean()
    df['macd_dir'] = np.where(macd > macd.ewm(span=9,adjust=False).mean(), 1, -1)
    tr  = pd.concat([h - lo, (h-c.shift()).abs(), (lo-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    up  = h - h.shift(1); dn = lo.shift(1) - lo
    pdm = pd.Series(np.where((up>dn)&(up>0), up, 0.0), index=df.index)
    ndm = pd.Series(np.where((dn>up)&(dn>0), dn, 0.0), index=df.index)
    pdi = 100 * pdm.rolling(14).mean() / (atr + 1e-10)
    ndi = 100 * ndm.rolling(14).mean() / (atr + 1e-10)
    dx  = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-10)
    df['adx']     = dx.rolling(14).mean()
    df['adx_dir'] = np.where(pdi > ndi, 1, -1)
    tk  = (h.rolling(5).max()  + lo.rolling(5).min())  / 2
    kj  = (h.rolling(13).max() + lo.rolling(13).min()) / 2
    sA  = ((tk + kj) / 2).shift(13)
    sB  = ((h.rolling(26).max() + lo.rolling(26).min()) / 2).shift(13)
    ct  = pd.concat([sA, sB], axis=1).max(axis=1)
    cb  = pd.concat([sA, sB], axis=1).min(axis=1)
    df['ichi'] = np.where((c>ct)&(tk>kj), 1, np.where((c<cb)&(tk<kj), -1, 0))
    ret = np.log(c / c.shift(1))
    sma5= c.rolling(5).mean()
    raw = (3.0
           + np.sign(ret) * np.minimum(ret.abs() * 500, 1.0)
           + np.where(c > sma5, 0.4, -0.4)).clip(1.0, 5.0)
    df['trailx_dir'] = np.where(raw > 3.1, 1, np.where(raw < 2.9, -1, 0))
    df['trailx_score'] = raw
    df['atr'] = atr
    return df.dropna()


# -----------------------------------------------------------------------
# Simulate trades
# -----------------------------------------------------------------------
def run_pair(pair):
    ticker = TICKERS[pair]
    print(f"  {pair}: fetching...", end=' ', flush=True)
    raw = yf.download(ticker, period='60d', interval='15m',
                      progress=False, auto_adjust=True)
    raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
    raw.index   = raw.index.tz_localize(None) if hasattr(raw.index,'tz_localize') and raw.index.tzinfo else pd.to_datetime(raw.index)
    df = compute_indicators(raw)
    print(f"{len(df):,} bars [{df.index.min().date()} → {df.index.max().date()}]")

    # Filter to session hours, take top-of-hour entries
    sess = df[df.index.hour.isin(SESSION_HOURS)].copy()
    # One entry per hour: keep first bar of each hour
    sess['hour_key'] = sess.index.floor('H')
    sess = sess.groupby('hour_key').first().reset_index()
    sess.set_index('hour_key', inplace=True)
    n = len(sess)
    print(f"    {n} hourly entry opportunities")

    spread = SPREAD[pair]
    signals = {
        'AAIM/TrailX'  : 'trailx_dir',
        'EMA 9/21'     : 'ema_dir',
        'MACD 12/26/9' : 'macd_dir',
        'ADX 14'       : 'adx_dir',
        'Ichimoku'     : 'ichi',
    }

    results = []

    for sig_name, sig_col in signals.items():
        for rrr_name, rrr_mult in RRR.items():
            tp_hits = 0; sl_hits = 0; timeouts = 0
            wins    = 0; total   = 0
            total_pnl = 0.0

            for i in range(len(sess) - 1):
                row       = sess.iloc[i]
                direction = int(row[sig_col])
                if direction == 0:
                    continue

                entry = float(row['Close']) + (spread if direction == 1 else -spread)
                atr_v = max(float(row['atr']), abs(entry) * 0.001)

                tp = entry + direction * atr_v * rrr_mult
                sl = entry - direction * atr_v * 1.0

                # Next 4 x 15M bars (1 hour)
                entry_time = sess.index[i]
                future = df[(df.index > entry_time)].head(4)

                outcome  = 'timeout'
                close_px = float(future['Close'].iloc[-1]) if len(future) else entry

                for _, bar in future.iterrows():
                    h_bar = float(bar['High'])
                    l_bar = float(bar['Low'])
                    if direction == 1:
                        if l_bar <= sl:  outcome = 'SL'; close_px = sl; break
                        if h_bar >= tp:  outcome = 'TP'; close_px = tp; break
                    else:
                        if h_bar >= sl:  outcome = 'SL'; close_px = sl; break
                        if l_bar <= tp:  outcome = 'TP'; close_px = tp; break

                pnl = direction * (close_px - entry) / entry * 100
                total    += 1
                total_pnl += pnl

                if outcome == 'TP':   tp_hits += 1; wins += 1
                elif outcome == 'SL': sl_hits += 1
                else:
                    timeouts += 1
                    if pnl > 0: wins += 1

            if total == 0:
                continue

            clean_wr = tp_hits / total
            eff_wr   = wins    / total
            sharpe   = 0.0  # skip for now

            results.append({
                'pair'      : pair,
                'signal'    : sig_name,
                'rrr'       : rrr_name,
                'n_trades'  : total,
                'tp_hits'   : tp_hits,
                'sl_hits'   : sl_hits,
                'timeouts'  : timeouts,
                'clean_wr'  : round(clean_wr * 100, 1),
                'eff_wr'    : round(eff_wr   * 100, 1),
                'total_ret' : round(total_pnl, 3),
            })

    return pd.DataFrame(results)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
print("=" * 62)
print("  CURRENT ACCURACY TEST — Last 60 Days (Real 15M Data)")
print(f"  Run date: {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC")
print("=" * 62 + "\n")

all_dfs = []
for pair in PAIRS:
    df_r = run_pair(pair)
    all_dfs.append(df_r)

full = pd.concat(all_dfs, ignore_index=True)
full.to_csv('./results/current_accuracy.csv', index=False)

# Print clean table for RRR 1:0.7 and 1:1.2
for rrr in ['1:0.7', '1:1.2']:
    sub = full[full['rrr'] == rrr].copy()
    print(f"\n{'='*62}")
    print(f"  RRR {rrr} — Clean Win Rate (TP hits only)")
    print(f"{'='*62}")
    print(f"  {'Signal':22s}  {'GBPUSD':>7}  {'EURUSD':>7}  {'USDJPY':>7}  {'USDCAD':>7}  {'EURJPY':>7}")
    print(f"  {'─'*22}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}")
    for sig in ['AAIM/TrailX','EMA 9/21','MACD 12/26/9','ADX 14','Ichimoku']:
        row_vals = []
        for pair in PAIRS:
            val = sub[(sub['signal']==sig)&(sub['pair']==pair)]['clean_wr']
            row_vals.append(f"{val.values[0]:>7.1f}%" if len(val) else "     --")
        marker = '  ← AAIM' if sig == 'AAIM/TrailX' else ''
        print(f"  {sig:22s}  {'  '.join(row_vals)}{marker}")

    print(f"\n  {'Signal':22s}  {'GBPUSD':>7}  {'EURUSD':>7}  {'USDJPY':>7}  {'USDCAD':>7}  {'EURJPY':>7}")
    print(f"  {'─'*22}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}")
    print(f"  (Effective WR — includes profitable timeouts)")
    for sig in ['AAIM/TrailX','EMA 9/21','MACD 12/26/9','ADX 14','Ichimoku']:
        row_vals = []
        for pair in PAIRS:
            val = sub[(sub['signal']==sig)&(sub['pair']==pair)]['eff_wr']
            row_vals.append(f"{val.values[0]:>7.1f}%" if len(val) else "     --")
        marker = '  ← AAIM' if sig == 'AAIM/TrailX' else ''
        print(f"  {sig:22s}  {'  '.join(row_vals)}{marker}")

    print(f"\n  {'Signal':22s}  {'GBPUSD':>7}  {'EURUSD':>7}  {'USDJPY':>7}  {'USDCAD':>7}  {'EURJPY':>7}")
    print(f"  {'─'*22}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}")
    print(f"  (Total Return %)")
    for sig in ['AAIM/TrailX','EMA 9/21','MACD 12/26/9','ADX 14','Ichimoku']:
        row_vals = []
        for pair in PAIRS:
            val = sub[(sub['signal']==sig)&(sub['pair']==pair)]['total_ret']
            row_vals.append(f"{val.values[0]:>+7.2f}" if len(val) else "     --")
        marker = '  ← AAIM' if sig == 'AAIM/TrailX' else ''
        print(f"  {sig:22s}  {'  '.join(row_vals)}{marker}")

# Trades count
sub0 = full[(full['rrr']=='1:0.7')&(full['signal']=='AAIM/TrailX')]
print(f"\n  Trades per pair (AAIM, 1:0.7):")
for _,r in sub0.iterrows():
    print(f"    {r['pair']:8s}: {r['n_trades']:3d} trades  "
          f"TP={r['tp_hits']}  SL={r['sl_hits']}  Timeout={r['timeouts']}")

print(f"\n  Saved → ./results/current_accuracy.csv")
