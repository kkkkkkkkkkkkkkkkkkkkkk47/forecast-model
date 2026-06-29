"""
AAIM Live Test v2 — Full v7 ML Model with Real Signals
========================================================
Uses the actual trained v7 ensemble (not just TrailX price bias).
Updates data daily, generates real model predictions every 15 min.

Usage:
    python3 live_test_v2.py              # run continuously
    python3 live_test_v2.py --once       # single update then exit
    python3 live_test_v2.py --status     # show open positions + live P&L
    python3 live_test_v2.py --summary    # closed trade P&L summary
    python3 live_test_v2.py --update-data # refresh all data sources now
"""

import argparse, os, sys, json, time, pickle, warnings, subprocess
from datetime import datetime, date, timedelta

import pandas as pd
import numpy as np
import yfinance as yf

warnings.filterwarnings('ignore')

PAIRS     = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']
MODEL_DIR = './models/final_v7'
FEAT_DIR  = './data/features_v6'
LIVE_DIR  = './live_test_v2'
os.makedirs(LIVE_DIR, exist_ok=True)

TICKERS = {
    'GBPUSD': 'GBPUSD=X', 'EURUSD': 'EURUSD=X',
    'USDJPY': 'USDJPY=X', 'USDCAD': 'USDCAD=X', 'EURJPY': 'EURJPY=X',
}
SPREAD = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.012,   'USDCAD': 0.00015, 'EURJPY': 0.00018,
}
SESSION_HOURS_UTC = list(range(7, 15))   # 08:00–15:00 WAT = 07:00–14:00 UTC
RRR = {'1:0.7': 0.7, '1:1.2': 1.2, '1:1.5': 1.5, '1:2.0': 2.0}

POSITIONS_FILE = f'{LIVE_DIR}/positions.json'
TRADES_FILE    = f'{LIVE_DIR}/live_trades.csv'
PREDS_FILE     = f'{LIVE_DIR}/predictions_log.csv'
DATA_FLAG      = f'{LIVE_DIR}/last_data_update.txt'


# -----------------------------------------------------------------------
# Step 1: Refresh daily data sources (runs once per day)
# -----------------------------------------------------------------------
def needs_data_update():
    if not os.path.exists(DATA_FLAG):
        return True
    with open(DATA_FLAG) as f:
        last = f.read().strip()
    return last != str(date.today())

def update_data():
    print("\n  Refreshing data sources...")
    scripts = [
        ('FX prices',    'fetch_dukascopy.py'),
        ('FRED macro',   'fetch_fred.py'),
        ('COT',          'fetch_cot.py'),
        ('H15 curve',    'fetch_h15.py'),
        ('EIA oil',      'fetch_eia.py'),
    ]
    for name, script in scripts:
        if os.path.exists(script):
            print(f"    {name}...", end=' ', flush=True)
            r = subprocess.run([sys.executable, script],
                               capture_output=True, text=True, timeout=180)
            print("✓" if r.returncode == 0 else f"WARN ({r.returncode})")
        else:
            print(f"    {name}: skipped (script not found)")

    print("    Rebuilding features...", end=' ', flush=True)
    r = subprocess.run([sys.executable, 'feature_engineering_v6.py'],
                       capture_output=True, text=True, timeout=300)
    print("✓" if r.returncode == 0 else f"WARN")

    with open(DATA_FLAG, 'w') as f:
        f.write(str(date.today()))
    print("  Data refresh complete.")


# -----------------------------------------------------------------------
# Step 2: Run v7 ML model on latest feature row
# -----------------------------------------------------------------------
def get_model_prediction(pair):
    """
    Load the v7 model and run it on the most recent feature row.
    Returns: (prob_up, signal, confidence_pct, tier, model_name)
    """
    pkl = f'{MODEL_DIR}/{pair}_model.pkl'
    feat_path = f'{FEAT_DIR}/features_{pair}.csv'

    if not os.path.exists(pkl) or not os.path.exists(feat_path):
        return None, 'FLAT', 0.0, 'LOW', 'unknown'

    with open(pkl, 'rb') as f:
        m = pickle.load(f)

    feat  = pd.read_csv(feat_path, index_col=0, parse_dates=True).sort_index()
    skip  = ['target_ret', 'target_dir', 'close']
    fcols = m['fcols']
    keep  = m['keep_mask']

    # Latest available row
    row   = feat[[c for c in fcols if c not in skip]].iloc[-1:]
    X_now = row.values[:, keep]

    # Get base model probabilities
    base_probs = []
    for pipe in m['bases']:
        try:
            base_probs.append(float(pipe.predict_proba(X_now)[:, 1][0]))
        except:
            base_probs.append(0.5)

    # Stack or XGB
    if 'XGB' in m['best_key']:
        raw = base_probs[0]
    else:
        raw = float(m['meta'].predict_proba(
            np.array([base_probs]))[0, 1])

    # Calibrate
    cal_prob = float(m['cal_iso'].predict([raw])[0])

    # Signal decision
    cfg = m['thresholds']
    tl, ts, sh = cfg['long'], cfg['short'], cfg['allow_short']

    if cal_prob > tl:
        signal    = 'LONG'
        confidence = cal_prob
    elif sh and cal_prob < ts:
        signal    = 'SHORT'
        confidence = 1 - cal_prob
    else:
        signal    = 'FLAT'
        confidence = max(cal_prob, 1 - cal_prob)

    tier = 'HIGH' if confidence >= 0.70 else ('MEDIUM' if confidence >= 0.62 else 'LOW')

    return cal_prob, signal, round(confidence * 100, 1), tier, m['best_key']


# -----------------------------------------------------------------------
# Step 3: Fetch live price + check TP/SL on open positions
# -----------------------------------------------------------------------
def fetch_live_price(pair):
    try:
        df = yf.download(TICKERS[pair], period='1d', interval='15m',
                         progress=False, auto_adjust=True)
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.index = df.index.tz_localize(None) if df.index.tzinfo else pd.to_datetime(df.index)
        if df.empty:
            return None
        latest = df.iloc[-1]
        return {
            'close': float(latest['Close']),
            'high' : float(latest['High']),
            'low'  : float(latest['Low']),
            'time' : str(df.index[-1]),
        }
    except:
        return None

def load_positions():
    if os.path.exists(POSITIONS_FILE):
        with open(POSITIONS_FILE) as f:
            return json.load(f)
    return {}

def save_positions(pos):
    with open(POSITIONS_FILE, 'w') as f:
        json.dump(pos, f, indent=2, default=str)

def log_trade(row):
    exists = os.path.exists(TRADES_FILE)
    pd.DataFrame([row]).to_csv(TRADES_FILE, mode='a', header=not exists, index=False)

def log_prediction(row):
    exists = os.path.exists(PREDS_FILE)
    pd.DataFrame([row]).to_csv(PREDS_FILE, mode='a', header=not exists, index=False)


# -----------------------------------------------------------------------
# Step 4: Main update cycle
# -----------------------------------------------------------------------
def update(verbose=True):
    now_utc = datetime.utcnow()
    now_wat = now_utc + timedelta(hours=1)
    in_session = now_utc.hour in SESSION_HOURS_UTC

    if verbose:
        GREEN = '\033[92m'; RED = '\033[91m'; YELLOW = '\033[93m'
        BOLD  = '\033[1m';  DIM  = '\033[2m'; RESET  = '\033[0m'
        sess_str = f"{GREEN}ACTIVE{RESET}" if in_session else f"{DIM}CLOSED{RESET}"
        print(f"\n{'='*62}")
        print(f"  {now_utc.strftime('%Y-%m-%d %H:%M')} UTC  |  "
              f"{now_wat.strftime('%H:%M')} WAT  |  Session: {sess_str}")
        print('='*62)
    else:
        GREEN=RED=YELLOW=BOLD=DIM=RESET=''

    # Refresh data once per day
    if needs_data_update():
        update_data()

    positions = load_positions()

    for pair in PAIRS:
        price = fetch_live_price(pair)
        if not price:
            if verbose: print(f"  {pair}: price fetch failed")
            continue

        px    = price['close']
        hi    = price['high']
        lo    = price['low']
        spread= SPREAD[pair]

        # Get v7 ML model prediction
        prob_up, signal, conf_pct, tier, model_name = get_model_prediction(pair)

        # Log prediction
        log_prediction({
            'timestamp_utc' : now_utc.strftime('%Y-%m-%d %H:%M'),
            'timestamp_wat' : now_wat.strftime('%Y-%m-%d %H:%M'),
            'pair'          : pair,
            'prob_up'       : round(prob_up, 4) if prob_up else 0.5,
            'signal'        : signal,
            'confidence_pct': conf_pct,
            'tier'          : tier,
            'model'         : model_name,
            'live_price'    : round(px, 5),
        })

        # Check open position for TP/SL
        if pair in positions:
            pos    = positions[pair]
            entry  = pos['entry_price']
            dir_   = pos['direction']
            hit    = None
            close_px = px

            for rrr_name in RRR:
                tp = pos.get(f'tp_{rrr_name}', 0)
                sl = pos.get(f'sl_{rrr_name}', 0)
                if dir_ == 1:
                    if lo <= sl: hit = ('SL', sl, rrr_name); break
                    if hi >= tp: hit = ('TP', tp, rrr_name); break
                else:
                    if hi >= sl: hit = ('SL', sl, rrr_name); break
                    if lo <= tp: hit = ('TP', tp, rrr_name); break

            if hit:
                reason, close_price, rrr_hit = hit
                pnls = {}
                for rn, rm in RRR.items():
                    tp_ = pos.get(f'tp_{rn}', entry)
                    sl_ = pos.get(f'sl_{rn}', entry)
                    cp  = tp_ if (reason=='TP' and rn==rrr_hit) else \
                          sl_ if (reason=='SL' and rn==rrr_hit) else px
                    pnls[rn] = round(dir_ * (cp - entry) / entry * 100, 4)

                win = reason == 'TP'
                log_trade({
                    'timestamp_utc'  : now_utc.strftime('%Y-%m-%d %H:%M'),
                    'timestamp_wat'  : now_wat.strftime('%Y-%m-%d %H:%M'),
                    'pair'           : pair,
                    'direction'      : 'LONG' if dir_==1 else 'SHORT',
                    'entry_price'    : entry,
                    'close_price'    : round(close_price, 5),
                    'close_reason'   : f'{reason} ({rrr_hit})',
                    'signal_at_entry': pos.get('signal',''),
                    'prob_at_entry'  : pos.get('prob_up', 0),
                    'conf_at_entry'  : pos.get('conf_pct', 0),
                    'tier_at_entry'  : pos.get('tier', ''),
                    'model'          : pos.get('model', ''),
                    'entry_time'     : pos.get('entry_time', ''),
                    'close_time'     : now_utc.strftime('%Y-%m-%d %H:%M'),
                    'pnl_1r0.7'      : pnls.get('1:0.7', 0),
                    'pnl_1r1.2'      : pnls.get('1:1.2', 0),
                    'pnl_1r1.5'      : pnls.get('1:1.5', 0),
                    'pnl_1r2.0'      : pnls.get('1:2.0', 0),
                    'win'            : int(win),
                })
                del positions[pair]
                c = GREEN if win else RED
                if verbose:
                    print(f"  {pair}: CLOSED  {c}{'WIN ✓' if win else 'LOSS ✗'}{RESET}  "
                          f"{reason}@{close_price:.5f}  "
                          f"P&L(1:0.7)={pnls['1:0.7']:+.4f}%")

        # Enter new position
        if pair not in positions and in_session and signal in ('LONG', 'SHORT'):
            dir_  = 1 if signal == 'LONG' else -1
            entry = px + (spread if dir_ == 1 else -spread)

            # ATR from recent H1 data for SL/TP
            try:
                h1 = yf.download(TICKERS[pair], period='5d', interval='1h',
                                  progress=False, auto_adjust=True)
                h1.columns = [c[0] if isinstance(c,tuple) else c for c in h1.columns]
                atr = float((h1['High'] - h1['Low']).tail(14).mean())
            except:
                atr = abs(entry) * 0.005

            pos_data = {
                'pair'       : pair,
                'entry_price': round(entry, 5),
                'direction'  : dir_,
                'signal'     : signal,
                'prob_up'    : round(prob_up, 4) if prob_up else 0.5,
                'conf_pct'   : conf_pct,
                'tier'       : tier,
                'model'      : model_name,
                'entry_time' : now_utc.strftime('%Y-%m-%d %H:%M'),
                'atr'        : round(atr, 5),
            }
            for rrr_name, mult in RRR.items():
                pos_data[f'tp_{rrr_name}'] = round(entry + dir_ * atr * mult, 5)
                pos_data[f'sl_{rrr_name}'] = round(entry - dir_ * atr * 1.0,  5)
            positions[pair] = pos_data

            arrow = '▲' if dir_==1 else '▼'
            tier_color = GREEN if tier=='HIGH' else YELLOW if tier=='MEDIUM' else DIM
            if verbose:
                print(f"  {pair}: ENTER {BOLD}{arrow}{'LONG' if dir_==1 else 'SHORT'}{RESET}  "
                      f"@{entry:.5f}  "
                      f"conf={tier_color}{conf_pct}% {tier}{RESET}  "
                      f"prob={prob_up:.4f}  [{model_name}]")
                print(f"    TP(1:0.7)={pos_data['tp_1:0.7']:.5f}  "
                      f"SL(1:0.7)={pos_data['sl_1:0.7']:.5f}")

        elif pair in positions and verbose:
            pos   = positions[pair]
            dir_  = pos['direction']
            pnl_now = dir_ * (px - pos['entry_price']) / pos['entry_price'] * 100
            c = GREEN if pnl_now >= 0 else RED
            print(f"  {pair}: OPEN {'LONG' if dir_==1 else 'SHORT':5s}  "
                  f"entry={pos['entry_price']:.5f}  now={px:.5f}  "
                  f"{c}P&L={pnl_now:+.4f}%{RESET}  "
                  f"prob={pos.get('prob_up',0):.3f} [{pos.get('tier','')}]")

        elif not in_session and pair not in positions and verbose:
            if signal != 'FLAT':
                print(f"  {pair}: SIGNAL {signal} (session closed) "
                      f"prob={prob_up:.4f} conf={conf_pct}% [{tier}]")
            else:
                print(f"  {pair}: FLAT  prob={prob_up:.4f}  now={px:.5f}")

    save_positions(positions)


# -----------------------------------------------------------------------
# Status and Summary
# -----------------------------------------------------------------------
def show_status():
    pos = load_positions()
    now = datetime.utcnow()
    print(f"\n{'='*62}")
    print(f"  OPEN POSITIONS  [{now.strftime('%Y-%m-%d %H:%M')} UTC]")
    print('='*62)
    if not pos:
        print("  No open positions")
    for pair, p in pos.items():
        price = fetch_live_price(pair)
        px    = price['close'] if price else p['entry_price']
        dir_  = p['direction']
        pnl   = dir_ * (px - p['entry_price']) / p['entry_price'] * 100
        c     = '\033[92m' if pnl >= 0 else '\033[91m'
        r     = '\033[0m'
        print(f"  {pair:8s} {'LONG' if dir_==1 else 'SHORT':5s}  "
              f"entry={p['entry_price']:.5f}  now={px:.5f}  "
              f"{c}P&L={pnl:+.4f}%{r}")
        print(f"    Model: {p.get('model','')}  "
              f"Signal: {p.get('signal','')}  "
              f"Conf: {p.get('conf_pct',0)}% [{p.get('tier','')}]  "
              f"Prob: {p.get('prob_up',0):.4f}")
        print(f"    TP(1:0.7)={p.get('tp_1:0.7',0):.5f}  "
              f"SL(1:0.7)={p.get('sl_1:0.7',0):.5f}")

def show_summary():
    if not os.path.exists(TRADES_FILE):
        print("  No closed trades yet.")
        return
    df = pd.read_csv(TRADES_FILE)
    n  = len(df)
    print(f"\n{'='*62}")
    print(f"  LIVE TEST SUMMARY — {n} closed trades")
    print('='*62)

    overall_wr  = df['win'].mean() * 100 if 'win' in df.columns else 0
    print(f"\n  Overall win rate : {overall_wr:.1f}%  ({df['win'].sum()} wins / {n} trades)")

    print(f"\n  Per-pair breakdown:")
    for pair in PAIRS:
        p = df[df['pair'] == pair]
        if p.empty: continue
        wr  = p['win'].mean() * 100
        ret = p['pnl_1r0.7'].sum()
        print(f"    {pair:8s}: {len(p):3d} trades  WR={wr:.1f}%  "
              f"Total P&L(1:0.7)={ret:+.3f}%")

    print(f"\n  P&L by RRR (all pairs combined):")
    for col, label in [('pnl_1r0.7','1:0.7'),('pnl_1r1.2','1:1.2'),
                       ('pnl_1r1.5','1:1.5'),('pnl_1r2.0','1:2.0')]:
        if col in df.columns:
            total = df[col].sum()
            avg   = df[col].mean()
            print(f"    RRR {label}: total={total:+.3f}%  avg/trade={avg:+.4f}%")

    if os.path.exists(PREDS_FILE):
        preds = pd.read_csv(PREDS_FILE)
        print(f"\n  Predictions logged: {len(preds)}")
        sig_counts = preds['signal'].value_counts()
        for sig, cnt in sig_counts.items():
            print(f"    {sig}: {cnt}")


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='AAIM Live Test v2 — Full ML Model')
    parser.add_argument('--once',        action='store_true', help='Single update then exit')
    parser.add_argument('--status',      action='store_true', help='Show open positions')
    parser.add_argument('--summary',     action='store_true', help='Closed trade summary')
    parser.add_argument('--update-data', action='store_true', help='Force data refresh now')
    parser.add_argument('--clear',       action='store_true', help='Clear all data and start fresh')
    args = parser.parse_args()

    if args.clear:
        for f in [POSITIONS_FILE, TRADES_FILE, PREDS_FILE, DATA_FLAG]:
            if os.path.exists(f): os.remove(f)
        print("  Cleared."); return

    if args.status:      show_status();  return
    if args.summary:     show_summary(); return
    if args.update_data: update_data();  return

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║  AAIM Live Test v2 — Full v7 ML Model                   ║")
    print("║  Source: yfinance (free, no API key)                    ║")
    print("║  Model:  v7 ensemble (XGBoost+RF+LR+ET, calibrated)    ║")
    print("║  Data:   refreshed daily (FRED, COT, H15, EIA, FX)     ║")
    print("║  Output: ./live_test_v2/live_trades.csv                 ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print("  Press Ctrl+C to stop\n")

    if args.once:
        update()
        show_status()
        return

    # Continuous loop — sync to 15-min boundary
    while True:
        try:
            update()
            now      = datetime.utcnow()
            mins     = now.minute % 15
            wait_sec = (15 - mins) * 60 - now.second
            if wait_sec < 30:
                wait_sec += 900
            next_t = (now + timedelta(seconds=wait_sec)).strftime('%H:%M')
            print(f"\n  Next update: {next_t} UTC  "
                  f"({wait_sec//60}m {wait_sec%60}s)")
            time.sleep(wait_sec)
        except KeyboardInterrupt:
            print("\n\nStopped.")
            show_summary()
            break


if __name__ == '__main__':
    main()
