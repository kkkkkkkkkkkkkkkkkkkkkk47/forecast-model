"""
AAIM Live Test Engine — Real-Time 15-Minute Updates
=====================================================
Uses yfinance (free, no API key) to fetch live 15-minute
price bars for all 5 pairs every 15 minutes.

At each bar:
  1. Fetch latest 15M prices for all 5 pairs
  2. Compute live technical indicators (EMA, MACD, ADX, Ichimoku)
  3. Run TrailX hourly bias from intraday OHLC context
  4. Check if any active positions hit TP or SL
  5. Log result to ./live_test/live_trades.csv

Usage:
    python3 live_test.py              # runs continuously
    python3 live_test.py --once       # single update then exit
    python3 live_test.py --status     # show current open positions
    python3 live_test.py --summary    # P&L summary of all closed trades

Data source: yfinance (free, no key, 15-min delay on most feeds)
"""

import argparse
import os
import time
import json
from datetime import datetime, date, timedelta

import pandas as pd
import numpy as np
import yfinance as yf

PAIRS = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']
LIVE_DIR = './live_test'
os.makedirs(LIVE_DIR, exist_ok=True)

TICKERS = {
    'GBPUSD': 'GBPUSD=X', 'EURUSD': 'EURUSD=X',
    'USDJPY': 'USDJPY=X', 'USDCAD': 'USDCAD=X',
    'EURJPY': 'EURJPY=X',
}

SPREAD = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.012,   'USDCAD': 0.00015, 'EURJPY': 0.018,
}

# RRR scenarios
RRR = {
    '1:0.7': 0.7, '1:1.2': 1.2,
    '1:1.5': 1.5, '1:2.0': 2.0,
}

SESSION_START_UTC = 7   # 08:00 WAT = 07:00 UTC
SESSION_END_UTC   = 14  # 15:00 WAT = 14:00 UTC

# -----------------------------------------------------------------------
# Indicator functions
# -----------------------------------------------------------------------

def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()

def compute_indicators(df):
    c  = df['Close']
    h  = df['High']
    lo = df['Low']
    # EMA 9/21
    df['ema9']        = ema(c, 9)
    df['ema21']       = ema(c, 21)
    df['ema_signal']  = np.where(df['ema9'] > df['ema21'], 1, -1)
    # MACD 12/26/9
    macd_line  = ema(c, 12) - ema(c, 26)
    sig_line   = ema(macd_line, 9)
    df['macd']      = macd_line
    df['macd_sig']  = sig_line
    df['macd_hist'] = macd_line - sig_line
    df['macd_dir']  = np.where(macd_line > sig_line, 1, -1)
    # ADX 14
    tr  = pd.concat([h - lo,
                     (h - c.shift()).abs(),
                     (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    up  = h - h.shift(1)
    dn  = lo.shift(1) - lo
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pdi = 100 * pdm.rolling(14).mean() / (atr + 1e-10)
    ndi = 100 * ndm.rolling(14).mean() / (atr + 1e-10)
    dx  = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-10)
    df['adx']         = dx.rolling(14).mean()
    df['adx_dir']     = np.where(pdi > ndi, 1, -1)
    df['adx_trending']= (df['adx'] > 25).astype(int)
    # Ichimoku 5/13/26
    tenkan = (h.rolling(5).max()  + lo.rolling(5).min())  / 2
    kijun  = (h.rolling(13).max() + lo.rolling(13).min()) / 2
    spanA  = ((tenkan + kijun) / 2).shift(13)
    spanB  = ((h.rolling(26).max() + lo.rolling(26).min()) / 2).shift(13)
    cloud_top    = pd.concat([spanA, spanB], axis=1).max(axis=1)
    cloud_bottom = pd.concat([spanA, spanB], axis=1).min(axis=1)
    df['ichi_signal'] = np.where(
        (c > cloud_top)    & (tenkan > kijun), 1,
        np.where((c < cloud_bottom) & (tenkan < kijun), -1, 0)
    )
    return df


def trailx_bias(df):
    """Compute TrailX conviction score and direction from recent OHLC."""
    c   = df['Close']
    ret = np.log(c / c.shift(1)).iloc[-1]
    sma5= c.tail(5).mean()
    trend = 1.0 if c.iloc[-1] > sma5 else -1.0
    # Vol regime
    ranges = df['High'] - df['Low']
    vol_r  = ranges.tail(5).mean() / (ranges.tail(14).mean() + 1e-10)
    mom    = np.sign(ret) * min(abs(ret) * 500, 1.0)
    raw    = 3.0 + mom + trend * 0.4 + np.sign(ret) * min((vol_r-1)*0.3, 0.3)
    score  = float(np.clip(raw, 1.0, 5.0))

    if   score >= 4.75: bias = 'Aggressive Long'
    elif score >= 4.25: bias = 'Strong Long'
    elif score >= 3.75: bias = 'Moderate Long'
    elif score >= 3.15: bias = 'Consolidating (Bullish Accumulation)'
    elif score >= 2.85: bias = 'Consolidating (Bearish Distribution)'
    elif score >= 2.25: bias = 'Moderate Short'
    elif score >= 1.75: bias = 'Strong Short'
    else:               bias = 'Aggressive Short'

    direction = 1 if 'Long' in bias or 'Bullish' in bias else -1
    return score, bias, direction


# -----------------------------------------------------------------------
# Price fetch
# -----------------------------------------------------------------------

def fetch_prices(pair, bars=60):
    """Fetch latest 15M bars. Returns DataFrame or None."""
    ticker = TICKERS[pair]
    try:
        df = yf.download(ticker, period='2d', interval='15m',
                         progress=False, auto_adjust=True)
        if df.empty:
            return None
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.index = pd.to_datetime(df.index).tz_localize(None) if df.index.tzinfo else pd.to_datetime(df.index)
        df.index = df.index.tz_localize(None) if hasattr(df.index, 'tz_localize') else df.index
        return df.tail(bars)
    except Exception as e:
        print(f"  fetch error {pair}: {e}")
        return None


# -----------------------------------------------------------------------
# Position tracking
# -----------------------------------------------------------------------

POSITIONS_FILE = f'{LIVE_DIR}/open_positions.json'
TRADES_FILE    = f'{LIVE_DIR}/live_trades.csv'

def load_positions():
    if os.path.exists(POSITIONS_FILE):
        with open(POSITIONS_FILE) as f:
            return json.load(f)
    return {}

def save_positions(pos):
    with open(POSITIONS_FILE, 'w') as f:
        json.dump(pos, f, indent=2)

def log_trade(row):
    cols = ['timestamp_gmt','timestamp_wat','pair','direction','bias',
            'trailx_score','entry_price','atr',
            'tp_1r0.7','sl_1r0.7','tp_1r1.2','sl_1r1.2',
            'tp_1r1.5','sl_1r1.5','tp_1r2.0','sl_1r2.0',
            'close_price','close_time','close_reason',
            'pnl_pct_1r0.7','pnl_pct_1r1.2','pnl_pct_1r1.5','pnl_pct_1r2.0',
            'ema_signal','macd_dir','adx','adx_trending','ichi_signal']
    exists = os.path.exists(TRADES_FILE)
    df = pd.DataFrame([row])
    df.to_csv(TRADES_FILE, mode='a', header=not exists, index=False)


# -----------------------------------------------------------------------
# Core update function
# -----------------------------------------------------------------------

def update(verbose=True):
    now_gmt = datetime.utcnow()
    now_wat = now_gmt + timedelta(hours=1)
    hour_utc= now_gmt.hour
    in_session = SESSION_START_UTC <= hour_utc <= SESSION_END_UTC

    if verbose:
        print(f"\n{'='*60}")
        print(f"  {now_gmt.strftime('%Y-%m-%d %H:%M')} GMT  |  "
              f"{now_wat.strftime('%H:%M')} WAT  |  "
              f"Session: {'ACTIVE' if in_session else 'CLOSED'}")
        print('='*60)

    positions = load_positions()
    new_trades = []

    for pair in PAIRS:
        df = fetch_prices(pair)
        if df is None or len(df) < 26:
            if verbose: print(f"  {pair}: insufficient data")
            continue

        df = compute_indicators(df)
        latest     = df.iloc[-1]
        current_px = float(latest['Close'])
        current_hi = float(latest['High'])
        current_lo = float(latest['Low'])

        score, bias, direction = trailx_bias(df)
        spread = SPREAD[pair]

        # ATR for SL/TP sizing (14-bar ATR on 15M)
        ranges = (df['High'] - df['Low']).tail(14)
        atr    = float(ranges.mean())

        # Check open position TP/SL hits
        if pair in positions:
            pos = positions[pair]
            entry  = pos['entry_price']
            dir_   = pos['direction']
            hit    = None
            close_px = current_px

            for rrr_name, mult in RRR.items():
                tp = pos[f'tp_{rrr_name}']
                sl = pos[f'sl_{rrr_name}']
                if dir_ == 1:
                    if current_lo <= sl: hit = ('SL', sl, rrr_name); break
                    if current_hi >= tp: hit = ('TP', tp, rrr_name); break
                else:
                    if current_hi >= sl: hit = ('SL', sl, rrr_name); break
                    if current_lo <= tp: hit = ('TP', tp, rrr_name); break

            if hit:
                reason, px, rrr_hit = hit
                # Compute P&L for all RRRs
                pnls = {}
                for rn, rm in RRR.items():
                    tp_ = pos[f'tp_{rn}']; sl_ = pos[f'sl_{rn}']
                    if reason == 'TP' and rn == rrr_hit:
                        close_ = tp_
                    elif reason == 'SL' and rn == rrr_hit:
                        close_ = sl_
                    else:
                        close_ = current_px
                    pnls[rn] = round(dir_ * (close_ - entry) / entry * 100, 4)

                row = {
                    'timestamp_gmt'  : now_gmt.strftime('%Y-%m-%d %H:%M'),
                    'timestamp_wat'  : now_wat.strftime('%Y-%m-%d %H:%M'),
                    'pair'           : pair,
                    'direction'      : 'LONG' if dir_==1 else 'SHORT',
                    'bias'           : pos.get('bias',''),
                    'trailx_score'   : pos.get('score',0),
                    'entry_price'    : entry,
                    'atr'            : pos.get('atr',0),
                    'tp_1r0.7'       : pos.get('tp_1:0.7',0),
                    'sl_1r0.7'       : pos.get('sl_1:0.7',0),
                    'tp_1r1.2'       : pos.get('tp_1:1.2',0),
                    'sl_1r1.2'       : pos.get('sl_1:1.2',0),
                    'tp_1r1.5'       : pos.get('tp_1:1.5',0),
                    'sl_1r1.5'       : pos.get('sl_1:1.5',0),
                    'tp_1r2.0'       : pos.get('tp_1:2.0',0),
                    'sl_1r2.0'       : pos.get('sl_1:2.0',0),
                    'close_price'    : round(px, 5),
                    'close_time'     : now_gmt.strftime('%Y-%m-%d %H:%M'),
                    'close_reason'   : f'{reason} ({rrr_hit})',
                    'pnl_pct_1r0.7'  : pnls.get('1:0.7',0),
                    'pnl_pct_1r1.2'  : pnls.get('1:1.2',0),
                    'pnl_pct_1r1.5'  : pnls.get('1:1.5',0),
                    'pnl_pct_1r2.0'  : pnls.get('1:2.0',0),
                    'ema_signal'     : int(latest.get('ema_signal',0)),
                    'macd_dir'       : int(latest.get('macd_dir',0)),
                    'adx'            : round(float(latest.get('adx',0)),2),
                    'adx_trending'   : int(latest.get('adx_trending',0)),
                    'ichi_signal'    : int(latest.get('ichi_signal',0)),
                }
                log_trade(row)
                del positions[pair]
                win = reason == 'TP'
                color = '\033[92m' if win else '\033[91m'
                reset = '\033[0m'
                if verbose:
                    print(f"  {pair}: CLOSED  {color}{'WIN' if win else 'LOSS'}{reset}  "
                          f"{reason}@{px:.5f}  P&L(1:0.7)={pnls['1:0.7']:+.4f}%")
                new_trades.append(row)

        # Enter new position if in session and no open position
        if pair not in positions and in_session:
            entry  = current_px + (spread if direction == 1 else -spread)
            sl_dist= atr * 1.0
            pos_data = {
                'pair'         : pair,
                'entry_price'  : round(entry, 5),
                'direction'    : direction,
                'bias'         : bias,
                'score'        : round(score, 2),
                'atr'          : round(atr, 5),
                'entry_time'   : now_gmt.strftime('%Y-%m-%d %H:%M'),
            }
            for rrr_name, mult in RRR.items():
                tp_dist = sl_dist * mult
                pos_data[f'tp_{rrr_name}'] = round(entry + direction * tp_dist, 5)
                pos_data[f'sl_{rrr_name}'] = round(entry - direction * sl_dist, 5)
            positions[pair] = pos_data

            if verbose:
                arrow = '▲' if direction==1 else '▼'
                print(f"  {pair}: ENTER {arrow}{'LONG' if direction==1 else 'SHORT'}  "
                      f"@{entry:.5f}  [{bias}]  score={score:.1f}  ATR={atr:.5f}")
                print(f"    TP(1:0.7)={pos_data['tp_1:0.7']:.5f}  "
                      f"SL(1:0.7)={pos_data['sl_1:0.7']:.5f}")
        elif pair in positions and verbose:
            pos   = positions[pair]
            entry = pos['entry_price']
            dir_  = pos['direction']
            pnl_now = dir_ * (current_px - entry) / entry * 100
            print(f"  {pair}: OPEN  {'LONG' if dir_==1 else 'SHORT'}  "
                  f"entry={entry:.5f}  now={current_px:.5f}  "
                  f"P&L={pnl_now:+.4f}%  [{pos['bias']}]")
        elif not in_session and pair not in positions and verbose:
            print(f"  {pair}: FLAT  (session closed)  last={current_px:.5f}")

    save_positions(positions)
    return new_trades


# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------

def show_summary():
    if not os.path.exists(TRADES_FILE):
        print("No closed trades yet.")
        return

    df = pd.read_csv(TRADES_FILE)
    print(f"\n{'='*60}")
    print(f"  LIVE TEST SUMMARY — {len(df)} closed trades")
    print('='*60)

    for pair in PAIRS:
        p = df[df['pair']==pair]
        if p.empty: continue
        for rrr in ['pnl_pct_1r0.7','pnl_pct_1r1.2']:
            wins = (p[rrr] > 0).sum()
            wr   = wins / len(p)
            tot  = p[rrr].sum()
            print(f"  {pair} {rrr.replace('pnl_pct_','RRR ')}: "
                  f"WR={wr:.1%}  Total={tot:+.3f}%  "
                  f"({len(p)} trades)")

    print(f"\n  Open positions:")
    pos = load_positions()
    if not pos:
        print("  None")
    for pair, p in pos.items():
        print(f"    {pair}: {'LONG' if p['direction']==1 else 'SHORT'}  "
              f"entry={p['entry_price']}  [{p['bias']}]")


def show_status():
    pos = load_positions()
    now = datetime.utcnow()
    print(f"\n{'='*60}")
    print(f"  OPEN POSITIONS  [{now.strftime('%Y-%m-%d %H:%M')} GMT]")
    print('='*60)
    if not pos:
        print("  No open positions")
        return
    for pair, p in pos.items():
        df = fetch_prices(pair, bars=5)
        px = float(df['Close'].iloc[-1]) if df is not None and not df.empty else 0
        pnl = p['direction'] * (px - p['entry_price']) / p['entry_price'] * 100 if px else 0
        color = '\033[92m' if pnl >= 0 else '\033[91m'
        reset = '\033[0m'
        print(f"  {pair:8s} {'LONG' if p['direction']==1 else 'SHORT':5s}  "
              f"entry={p['entry_price']:.5f}  now={px:.5f}  "
              f"{color}P&L={pnl:+.4f}%{reset}")
        print(f"    TP(1:0.7)={p['tp_1:0.7']:.5f}  SL(1:0.7)={p['sl_1:0.7']:.5f}")
        print(f"    Bias: {p['bias']}  Score: {p['score']}")


# -----------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='AAIM Live Test Engine')
    parser.add_argument('--once',    action='store_true', help='Single update then exit')
    parser.add_argument('--status',  action='store_true', help='Show open positions')
    parser.add_argument('--summary', action='store_true', help='P&L summary')
    parser.add_argument('--clear',   action='store_true', help='Clear all positions and trades')
    args = parser.parse_args()

    if args.status:
        show_status(); return
    if args.summary:
        show_summary(); return
    if args.clear:
        for f in [POSITIONS_FILE, TRADES_FILE]:
            if os.path.exists(f): os.remove(f)
        print("Cleared all positions and trades."); return

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║     AAIM Live Test Engine — 15-Minute Updates           ║")
    print("║     Source: yfinance (free, no API key required)        ║")
    print("║     Pairs:  GBPUSD EURUSD USDJPY USDCAD EURJPY         ║")
    print("║     Trades: ./live_test/live_trades.csv                 ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print("  Press Ctrl+C to stop\n")

    if args.once:
        update()
        show_status()
        return

    # Continuous loop — update every 15 minutes
    while True:
        try:
            update()
            # Sleep until next 15-min boundary
            now      = datetime.utcnow()
            mins     = now.minute % 15
            wait_sec = (15 - mins) * 60 - now.second
            if wait_sec < 30:
                wait_sec += 900
            print(f"\n  Next update in {wait_sec//60}m {wait_sec%60}s "
                  f"(at {(now + timedelta(seconds=wait_sec)).strftime('%H:%M')} GMT)")
            time.sleep(wait_sec)
        except KeyboardInterrupt:
            print("\n\nStopped.")
            show_summary()
            break


if __name__ == '__main__':
    main()
