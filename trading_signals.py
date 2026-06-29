"""
FX Trading Signal Tool
=======================
Answers four questions for each currency pair:
  1. What to buy/sell
  2. When to buy/sell (entry)
  3. How long to hold
  4. When to exit (exact date + price target logic)

Usage:
    python3 trading_signals.py              # full report
    python3 trading_signals.py --pair GBPUSD   # single pair
    python3 trading_signals.py --refresh    # re-run signal engine then report
"""

import argparse
import pickle
import os
import sys
import numpy as np
import pandas as pd
from datetime import date, timedelta

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
MODEL_DIR  = './models/v5'
FEAT_DIR   = './data/features_v5'
SIG_FILE   = './signals/today_signals.csv'
HISTORY    = './results/final_v3_trades.csv'

PAIRS = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']

PAIR_DESC = {
    'GBPUSD': 'British Pound / US Dollar',
    'EURUSD': 'Euro / US Dollar',
    'USDJPY': 'US Dollar / Japanese Yen',
    'USDCAD': 'US Dollar / Canadian Dollar',
    'EURJPY': 'Euro / Japanese Yen',
}

THRESHOLDS = {
    'GBPUSD': dict(long=0.63, short=0.37, allow_short=True),
    'EURJPY': dict(long=0.58, short=0.42, allow_short=False),
    'EURUSD': dict(long=0.53, short=0.47, allow_short=True),
    'USDJPY': dict(long=0.60, short=0.40, allow_short=False),
    'USDCAD': dict(long=0.57, short=0.43, allow_short=True),
}

SPREAD_PIPS = {
    'GBPUSD': 1.0, 'EURUSD': 0.8,
    'USDJPY': 1.2, 'USDCAD': 1.5, 'EURJPY': 1.8,
}

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
def next_n_trading_days(n, from_date=None):
    """Return a list of the next n business days."""
    start  = from_date or date.today()
    result = []
    d      = start
    while len(result) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:   # Mon–Fri
            result.append(d)
    return result


def trading_days_until(target: date, from_date=None) -> int:
    start = from_date or date.today()
    count = 0
    d     = start
    while d < target:
        d += timedelta(days=1)
        if d.weekday() < 5:
            count += 1
    return count


def load_signal(pair: str):
    if not os.path.exists(SIG_FILE):
        return None
    df = pd.read_csv(SIG_FILE)
    row = df[df['pair'] == pair]
    if row.empty:
        return None
    return row.iloc[0].to_dict()


def load_pair_history(pair: str) -> pd.DataFrame:
    if not os.path.exists(HISTORY):
        return pd.DataFrame()
    df = pd.read_csv(HISTORY, parse_dates=['entry_date', 'exit_date'])
    return df[df['pair'] == pair].sort_values('entry_date')


def confidence_stars(pct: float) -> str:
    if pct >= 70: return '★★★  HIGH'
    if pct >= 62: return '★★☆  MEDIUM'
    return '★☆☆  LOW'


def position_size_guidance(confidence_pct: float, account: float = 100_000) -> dict:
    """Return recommended position size based on confidence tier."""
    if confidence_pct >= 70:
        risk_pct  = 1.0
        size_note = 'Full size (HIGH confidence)'
    elif confidence_pct >= 62:
        risk_pct  = 1.0
        size_note = 'Standard size (MEDIUM confidence)'
    else:
        risk_pct  = 0.0
        size_note = 'No trade — below threshold'

    dollar_risk    = account * risk_pct / 100
    notional       = dollar_risk * 10            # 10x leverage
    mini_lots      = notional / 10_000
    return {
        'risk_pct'    : risk_pct,
        'dollar_risk' : dollar_risk,
        'notional'    : notional,
        'mini_lots'   : round(mini_lots, 2),
        'note'        : size_note,
    }


# -----------------------------------------------------------------------
# Core: generate signal report for one pair
# -----------------------------------------------------------------------
def signal_report(pair: str, verbose: bool = True) -> dict:
    sig   = load_signal(pair)
    hist  = load_pair_history(pair)
    today = date.today()
    cfg   = THRESHOLDS[pair]

    if sig is None:
        return {'pair': pair, 'error': 'No signal file found. Run signal_engine.py first.'}

    signal        = sig.get('signal', 'FLAT')
    direction     = sig.get('direction', 'NO TRADE')
    prob_up       = float(sig.get('prob_up', 0.5))
    conf_pct      = float(sig.get('confidence_pct', 50))
    conf_tier     = sig.get('confidence_tier', 'LOW')
    current_price = float(sig.get('current_price', 0))
    model_wr      = float(sig.get('model_wr_pct', 0))
    data_as_of    = sig.get('data_as_of', '--')
    model_name    = sig.get('model', '--')

    # Entry / exit dates
    trading_days   = next_n_trading_days(5, today)
    entry_date     = today
    exit_date      = trading_days[-1]   # 5th trading day
    hold_calendar  = (exit_date - today).days
    hold_trading   = 5

    # Historical context
    hist_wr   = (hist['pnl'] > 0).mean() * 100 if len(hist) else 0
    hist_n    = len(hist)
    avg_win   = hist[hist['pnl'] > 0]['pnl'].mean() if len(hist[hist['pnl'] > 0]) else 0
    avg_loss  = hist[hist['pnl'] <= 0]['pnl'].mean() if len(hist[hist['pnl'] <= 0]) else 0
    last_5    = hist.tail(5)

    # Position sizing
    sizing = position_size_guidance(conf_pct)

    result = {
        'pair'         : pair,
        'description'  : PAIR_DESC[pair],
        'signal'       : signal,
        'direction'    : direction,
        'prob_up'      : prob_up,
        'confidence_pct': conf_pct,
        'confidence_tier': conf_tier,
        'current_price': current_price,
        'entry_date'   : entry_date,
        'exit_date'    : exit_date,
        'hold_trading' : hold_trading,
        'hold_calendar': hold_calendar,
        'model_wr_pct' : model_wr,
        'hist_wr_pct'  : hist_wr,
        'hist_trades'  : hist_n,
        'avg_win'      : avg_win,
        'avg_loss'     : avg_loss,
        'data_as_of'   : data_as_of,
        'model_name'   : model_name,
        'sizing'       : sizing,
        'last_5_trades': last_5[['entry_date','direction','pnl']].to_dict('records') if hist_n else [],
    }
    return result


# -----------------------------------------------------------------------
# Print functions
# -----------------------------------------------------------------------
W = 62   # line width

def line(char='─'): return char * W

def header(text):
    pad = (W - len(text) - 2) // 2
    print(f"\n{'█' * W}")
    print(f"{'█'}{' ' * pad}{text}{' ' * (W - pad - len(text) - 1)}{'█'}")
    print(f"{'█' * W}")


def section(title):
    print(f"\n  ┌─ {title} {'─' * (W - len(title) - 5)}┐")


def row(label, value, color=''):
    RESET = '\033[0m'
    GREEN = '\033[92m'
    RED   = '\033[91m'
    YELLOW= '\033[93m'
    CYAN  = '\033[96m'
    BOLD  = '\033[1m'

    colors = {'green': GREEN, 'red': RED, 'yellow': YELLOW, 'cyan': CYAN, 'bold': BOLD}
    c = colors.get(color, '')
    label_pad = label.ljust(22)
    print(f"  │  {label_pad}: {c}{value}{RESET if c else ''}")


def print_report(r: dict):
    GREEN  = '\033[92m'
    RED    = '\033[91m'
    YELLOW = '\033[93m'
    CYAN   = '\033[96m'
    BOLD   = '\033[1m'
    DIM    = '\033[2m'
    RESET  = '\033[0m'

    signal = r['signal']
    is_long  = signal == 'LONG'
    is_short = signal == 'SHORT'
    is_flat  = signal == 'FLAT'

    sig_color  = GREEN if is_long else RED if is_short else DIM
    sig_arrow  = '▲ BUY  (LONG)' if is_long else '▼ SELL (SHORT)' if is_short else '— NO TRADE (FLAT)'

    print(f"\n{'═' * W}")
    print(f"  {BOLD}{r['pair']:8s}{RESET}  {DIM}{r['description']}{RESET}")
    print(f"  {sig_color}{BOLD}{sig_arrow}{RESET}")
    print(f"{'═' * W}")

    if is_flat:
        conf = r['confidence_pct']
        cfg  = THRESHOLDS[r['pair']]
        need_long  = cfg['long'] * 100
        need_short = cfg['short'] * 100
        print(f"\n  Model probability : {r['prob_up']*100:.1f}% chance up")
        print(f"  Threshold to trade: >{need_long:.0f}% (long)  or  <{need_short:.0f}% (short)")
        print(f"  Current confidence: {conf:.1f}% — {DIM}below threshold, stay flat{RESET}")
        print(f"\n  {DIM}No action required for {r['pair']} today.{RESET}")
        return

    # ── WHAT TO BUY/SELL ──────────────────────────────────────────────
    print(f"\n  {BOLD}1. WHAT TO TRADE{RESET}")
    print(f"  {line()}")
    row('Pair',         f"{r['pair']}  ({r['description']})")
    row('Action',       f"{sig_color}{sig_arrow}{RESET}")
    row('Current price',f"{r['current_price']}")
    row('Probability up',f"{r['prob_up']*100:.1f}%")
    row('Confidence',   f"{r['confidence_pct']:.1f}%  {confidence_stars(r['confidence_pct'])}")
    row('Data as of',   f"{r['data_as_of']}")

    # ── WHEN TO BUY ───────────────────────────────────────────────────
    print(f"\n  {BOLD}2. WHEN TO ENTER{RESET}")
    print(f"  {line()}")
    row('Entry date',   f"{CYAN}{r['entry_date']}{RESET}  (TODAY — at market open)")
    row('Entry price',  f"Market order at open (ref: {r['current_price']})")
    row('Spread cost',  f"~{SPREAD_PIPS[r['pair']]} pips  (factored into model)")

    # ── HOW LONG TO HOLD ──────────────────────────────────────────────
    print(f"\n  {BOLD}3. HOW LONG TO HOLD{RESET}")
    print(f"  {line()}")
    row('Hold period',  f"{GREEN}5 trading days{RESET}  (~{r['hold_calendar']} calendar days)")
    row('Trading days', f"{', '.join(str(d) for d in next_n_trading_days(5))}")
    row('No stop-loss', 'Time-based exit only (model design)')
    row('No TP',        'Exit on close of day 5 regardless of P&L')

    # ── WHEN TO SELL / EXIT ───────────────────────────────────────────
    print(f"\n  {BOLD}4. WHEN TO EXIT{RESET}")
    print(f"  {line()}")
    row('Exit date',    f"{YELLOW}{r['exit_date']}{RESET}  (close of trading, day 5)")
    row('Exit type',    'Close position at market close on exit date')
    row('Early exit?',  'Only if a new opposing signal fires before day 5')

    # ── POSITION SIZING ───────────────────────────────────────────────
    s = r['sizing']
    print(f"\n  {BOLD}5. POSITION SIZING  (based on $100,000 account){RESET}")
    print(f"  {line()}")
    row('Risk per trade',f"{s['risk_pct']:.1f}% of equity  =  ${s['dollar_risk']:,.0f}")
    row('Leverage',      '10x')
    row('Notional',      f"${s['notional']:,.0f}")
    row('Mini lots',     f"{s['mini_lots']} mini lots")
    row('Sizing note',   s['note'])

    # ── MODEL TRACK RECORD ────────────────────────────────────────────
    print(f"\n  {BOLD}6. MODEL TRACK RECORD{RESET}")
    print(f"  {line()}")
    row('Model',         r['model_name'])
    row('Backtest WR',   f"{GREEN}{r['model_wr_pct']:.1f}%{RESET}  (out-of-sample Jan 2023–Jun 2026)")
    row('Historical WR', f"{r['hist_wr_pct']:.1f}%  ({r['hist_trades']} trades in log)")
    if r['avg_win']:
        row('Avg win',  f"${r['avg_win']:+.0f}")
    if r['avg_loss']:
        row('Avg loss', f"${r['avg_loss']:+.0f}")

    # ── LAST 5 TRADES ─────────────────────────────────────────────────
    if r['last_5_trades']:
        print(f"\n  {BOLD}7. LAST 5 TRADES{RESET}")
        print(f"  {line()}")
        for t in r['last_5_trades']:
            d    = str(t.get('entry_date',''))[:10]
            dirn = t.get('direction','')
            pnl  = t.get('pnl', 0)
            c    = GREEN if pnl > 0 else RED
            mark = '✓' if pnl > 0 else '✗'
            print(f"  │  {d}  {dirn:6s}  {c}{mark} ${pnl:+.0f}{RESET}")

    print(f"\n  {'─'*W}\n")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='FX Trading Signals')
    parser.add_argument('--pair',    type=str, help='Single pair e.g. GBPUSD')
    parser.add_argument('--refresh', action='store_true', help='Re-run signal engine first')
    parser.add_argument('--summary', action='store_true', help='One-line summary per pair')
    args = parser.parse_args()

    # Optionally regenerate signals
    if args.refresh:
        print("Regenerating signals...")
        os.system('python3 signal_engine.py --signals')

    # Choose pairs
    pairs = [args.pair.upper()] if args.pair else PAIRS

    # Validate
    for p in pairs:
        if p not in PAIRS:
            print(f"Unknown pair: {p}. Valid: {', '.join(PAIRS)}")
            sys.exit(1)

    today = date.today()

    print(f"\n{'═'*62}")
    print(f"  FX TRADING SIGNALS — {today.strftime('%A %d %B %Y')}")
    print(f"  Generated by: Real-World FX Forecast Model (v5)")
    print(f"{'═'*62}")

    reports = [signal_report(p) for p in pairs]

    if args.summary:
        # One-liner per pair
        GREEN = '\033[92m'; RED = '\033[91m'; DIM = '\033[2m'; RESET = '\033[0m'; BOLD = '\033[1m'
        print()
        print(f"  {'Pair':8s}  {'Signal':22s}  {'Confidence':12s}  {'Entry':12s}  {'Exit':12s}  {'Model WR':8s}")
        print(f"  {'─'*8}  {'─'*22}  {'─'*12}  {'─'*12}  {'─'*12}  {'─'*8}")
        for r in reports:
            sig = r['signal']
            c   = GREEN if sig == 'LONG' else RED if sig == 'SHORT' else DIM
            print(f"  {r['pair']:8s}  {c}{r['direction']:22s}{RESET}  "
                  f"{r['confidence_pct']:5.1f}% {r['confidence_tier']:8s}  "
                  f"{str(r['entry_date']):12s}  "
                  f"{str(r['exit_date']):12s}  "
                  f"{r['model_wr_pct']:5.1f}%")
        print()
    else:
        # Full report per pair
        for r in reports:
            print_report(r)

    # Active signals summary at bottom
    active = [r for r in reports if r['signal'] != 'FLAT']
    flat   = [r for r in reports if r['signal'] == 'FLAT']
    GREEN  = '\033[92m'; RED = '\033[91m'; DIM = '\033[2m'; RESET = '\033[0m'; BOLD = '\033[1m'

    print(f"{'═'*62}")
    print(f"  {BOLD}TODAY'S ACTION SUMMARY{RESET}")
    print(f"{'─'*62}")

    if active:
        for r in active:
            c = GREEN if r['signal'] == 'LONG' else RED
            print(f"  {c}{'▲' if r['signal']=='LONG' else '▼'} {r['pair']:8s}"
                  f"  {r['direction']:6s}"
                  f"  Confidence {r['confidence_pct']:.1f}%"
                  f"  Enter: {r['entry_date']}"
                  f"  Exit: {r['exit_date']}"
                  f"  WR {r['model_wr_pct']:.1f}%{RESET}")
    else:
        print(f"  {DIM}No active signals today — all pairs flat{RESET}")

    if flat:
        print(f"\n  {DIM}No trade: {', '.join(r['pair'] for r in flat)}{RESET}")

    print(f"{'═'*62}\n")


if __name__ == '__main__':
    main()
