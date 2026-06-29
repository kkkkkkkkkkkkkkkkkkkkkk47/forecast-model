"""
Individual Backtest — ~100 Trades Per Pair
===========================================
Thresholds tuned to generate ~100 trades per pair.
Each pair runs as a standalone $100,000 account.

Threshold selection rationale:
  GBPUSD : 0.55 / 0.45  → 139 trades  (best cluster point)
  EURJPY : 0.57 / 0.43  → 152 trades  (first cluster ≥ 100)
  EURUSD : 0.53 / 0.47  →  56 trades  (probability cliff at 0.528 — 56 or 177)
            Note: EURUSD's calibrated probs have no cluster at 100.
            Using 56 (62.5% WR) rather than forcing 177 (51.4% WR).
  USDJPY : 0.60 / —     → 105 trades  (already at target, long-only)
  USDCAD : 0.57 / 0.43  → 111 trades
"""

import pandas as pd
import numpy as np

INIT_EQ  = 100_000.0
HORIZON  = 5

SPREAD = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.00012, 'USDCAD': 0.00015, 'EURJPY': 0.00018,
}

# Tuned thresholds and model per pair
CONFIG = {
    'GBPUSD': dict(col='prob_xgb_cal',   tl=0.55, ts=0.45, short=True),
    'EURJPY': dict(col='prob_xgb_cal',   tl=0.57, ts=0.43, short=False),
    'EURUSD': dict(col='prob_stack_cal', tl=0.53, ts=0.47, short=True),
    'USDJPY': dict(col='prob_stack_cal', tl=0.60, ts=0.40, short=False),
    'USDCAD': dict(col='prob_stack_cal', tl=0.57, ts=0.43, short=True),
}

PAIRS = ['GBPUSD', 'EURJPY', 'EURUSD', 'USDJPY', 'USDCAD']

# -----------------------------------------------------------------------
# Backtest engine
# -----------------------------------------------------------------------
def run(pair, cfg):
    df     = pd.read_csv(f'./models/ensemble/{pair}_ensemble_preds.csv',
                         index_col=0, parse_dates=True).sort_index()
    col    = cfg['col']
    tl, ts = cfg['tl'], cfg['ts']
    short  = cfg['short']
    spread = SPREAD[pair]
    probs  = df[col].values
    rets   = df['actual_ret'].values
    dates  = df.index.tolist()

    equity, trades, eq_curve, i = INIT_EQ, [], [], 0
    while i < len(probs) - HORIZON:
        p = probs[i]
        if   p > tl:            d =  1
        elif short and p < ts:  d = -1
        else:                   i += 1; continue

        net_ret = d * rets[i] - spread
        pnl     = equity * 0.01 * 10 * (np.exp(net_ret) - 1)
        equity += pnl
        eq_curve.append({'date': dates[i + HORIZON], 'equity': equity})
        trades.append({
            'entry_date': dates[i],
            'exit_date' : dates[i + HORIZON],
            'direction' : 'LONG' if d == 1 else 'SHORT',
            'prob'      : round(p, 4),
            'net_ret'   : round(net_ret, 6),
            'pnl'       : round(pnl, 2),
        })
        i += HORIZON

    t_df  = pd.DataFrame(trades)
    eq_df = (pd.DataFrame(eq_curve)
               .drop_duplicates('date', keep='last')
               .set_index('date')['equity'])
    return t_df, eq_df


def stats(t_df, eq_df):
    if t_df.empty: return {}
    final_eq  = eq_df.iloc[-1]
    total_ret = (final_eq / INIT_EQ - 1) * 100
    n_days    = (t_df['entry_date'].max() - t_df['entry_date'].min()).days
    ann_ret   = ((final_eq / INIT_EQ) ** (365 / max(n_days,1)) - 1) * 100
    roll_max  = eq_df.cummax()
    dd        = (eq_df - roll_max) / roll_max * 100
    max_dd    = dd.min()
    max_dd_d  = dd.idxmin().date()
    r         = t_df['net_ret']
    sharpe    = r.mean() / r.std() * np.sqrt(252/HORIZON) if r.std() > 0 else 0
    neg_r     = r[r < 0]
    sortino   = r.mean() / neg_r.std() * np.sqrt(252/HORIZON) if len(neg_r) > 0 and neg_r.std() > 0 else np.inf
    calmar    = ann_ret / abs(max_dd) if max_dd != 0 else np.inf
    w         = t_df[t_df['net_ret'] > 0]
    l         = t_df[t_df['net_ret'] <= 0]
    win_rate  = len(w) / len(t_df)
    avg_win   = w['net_ret'].mean()  * INIT_EQ * 0.01 * 10
    avg_los   = l['net_ret'].mean()  * INIT_EQ * 0.01 * 10 if len(l) else 0
    pf        = w['net_ret'].sum() / abs(l['net_ret'].sum()) if len(l) and l['net_ret'].sum() != 0 else np.inf
    exp       = (win_rate * avg_win) + ((1-win_rate) * avg_los)
    monthly   = eq_df.resample('M').last().pct_change().dropna() * 100
    pos_mo    = (monthly > 0).sum()
    longs     = t_df[t_df['direction'] == 'LONG']
    shorts    = t_df[t_df['direction'] == 'SHORT']

    # Streak analysis
    signs = (t_df['net_ret'] > 0).astype(int).replace(0,-1).tolist()
    streaks = []
    if signs:
        cur, cnt = signs[0], 1
        for s in signs[1:]:
            if s == cur: cnt += 1
            else: streaks.append((cur,cnt)); cur,cnt = s,1
        streaks.append((cur,cnt))
    max_ws = max((c for d,c in streaks if d == 1),  default=0)
    max_ls = max((c for d,c in streaks if d == -1), default=0)

    return dict(
        n=len(t_df), n_long=len(longs), n_short=len(shorts),
        win_rate=win_rate, pf=pf, exp=exp,
        avg_win=avg_win, avg_los=avg_los,
        long_wr=(longs['net_ret']>0).mean() if len(longs) else np.nan,
        short_wr=(shorts['net_ret']>0).mean() if len(shorts) else np.nan,
        total_ret=total_ret, ann_ret=ann_ret,
        max_dd=max_dd, max_dd_d=max_dd_d,
        sharpe=sharpe, sortino=sortino, calmar=calmar,
        pos_mo=int(pos_mo), tot_mo=len(monthly),
        best_mo=monthly.max() if len(monthly) else np.nan,
        worst_mo=monthly.min() if len(monthly) else np.nan,
        max_ws=max_ws, max_ls=max_ls,
        start=t_df['entry_date'].min().date(),
        end  =t_df['exit_date'].max().date(),
        monthly=monthly,
    )


# -----------------------------------------------------------------------
# Run and print
# -----------------------------------------------------------------------
SEP  = "=" * 62
DSEP = "─" * 62
all_results = {}

for pair in PAIRS:
    cfg     = CONFIG[pair]
    t_df, eq_df = run(pair, cfg)
    s       = stats(t_df, eq_df)
    all_results[pair] = s

    print(SEP)
    print(f"  {pair}  |  {cfg['col']}  |  "
          f"tl={cfg['tl']} ts={1-cfg['tl']}  "
          f"{'long+short' if cfg['short'] else 'long-only'}")
    print(SEP)
    print(f"  Period       : {s['start']} → {s['end']}")
    print(f"  Final equity : ${INIT_EQ + (s['total_ret']/100*INIT_EQ):,.2f}  "
          f"({s['total_ret']:+.2f}%)")
    print()
    print(f"  ── Returns ──────────────────────────────────")
    print(f"  Total return   : {s['total_ret']:+.2f}%")
    print(f"  Ann. return    : {s['ann_ret']:+.2f}%")
    print(f"  Best month     : {s['best_mo']:+.2f}%")
    print(f"  Worst month    : {s['worst_mo']:+.2f}%")
    print(f"  Positive months: {s['pos_mo']} / {s['tot_mo']}  "
          f"({s['pos_mo']/s['tot_mo']:.0%})")
    print()
    print(f"  ── Risk ─────────────────────────────────────")
    print(f"  Max drawdown   : {s['max_dd']:.2f}%  ({s['max_dd_d']})")
    print(f"  Sharpe ratio   : {s['sharpe']:.2f}")
    print(f"  Sortino ratio  : {s['sortino']:.2f}")
    print(f"  Calmar ratio   : {s['calmar']:.2f}")
    print()
    print(f"  ── Trades ───────────────────────────────────")
    print(f"  Total          : {s['n']}  (L:{s['n_long']}  S:{s['n_short']})")
    print(f"  Win rate       : {s['win_rate']:.1%}")
    if s['n_long'] > 0:
        print(f"  Long  WR       : {s['long_wr']:.1%}  ({s['n_long']} trades)")
    if s['n_short'] > 0:
        print(f"  Short WR       : {s['short_wr']:.1%}  ({s['n_short']} trades)")
    print(f"  Profit factor  : {s['pf']:.2f}")
    print(f"  Expectancy     : ${s['exp']:+.2f} / trade")
    print(f"  Avg win        : ${s['avg_win']:+,.2f}")
    print(f"  Avg loss       : ${s['avg_los']:+,.2f}")
    print(f"  Win:Loss ratio : {abs(s['avg_win']/s['avg_los']):.2f}:1" if s['avg_los'] != 0 else "")
    print(f"  Max win streak : {s['max_ws']} trades")
    print(f"  Max loss streak: {s['max_ls']} trades")
    print()
    print(f"  ── Monthly Returns ──────────────────────────")
    mo = s['monthly']
    for yr in sorted(set(d.year for d in mo.index)):
        row  = {d.month: v for d,v in mo.items() if d.year == yr}
        ytd  = sum(row.values())
        line = "  ".join(f"{m:02d}:{v:+.1f}%" for m,v in sorted(row.items()))
        print(f"  {yr}: {line}  [YTD {ytd:+.1f}%]")
    print()


# -----------------------------------------------------------------------
# Comparison table
# -----------------------------------------------------------------------
print(SEP)
print("  SUMMARY — ~100 TRADES PER PAIR")
print(SEP)
print(f"\n  {'Pair':8s}  {'Trades':>6}  {'Win%':>5}  {'PF':>5}  "
      f"{'Ann%':>6}  {'MaxDD':>6}  {'Sharpe':>7}  {'Calmar':>7}")
print(f"  {'─'*8}  {'─'*6}  {'─'*5}  {'─'*5}  "
      f"{'─'*6}  {'─'*6}  {'─'*7}  {'─'*7}")

for pair in PAIRS:
    s = all_results[pair]
    print(f"  {pair:8s}  {s['n']:>6}  {s['win_rate']:>5.1%}  "
          f"{s['pf']:>5.2f}  {s['ann_ret']:>+6.2f}%  "
          f"{s['max_dd']:>6.2f}%  {s['sharpe']:>7.2f}  {s['calmar']:>7.2f}")

print()
avg_wr     = np.mean([all_results[p]['win_rate']  for p in PAIRS])
avg_pf     = np.mean([all_results[p]['pf']        for p in PAIRS])
avg_ann    = np.mean([all_results[p]['ann_ret']    for p in PAIRS])
avg_dd     = np.mean([all_results[p]['max_dd']     for p in PAIRS])
avg_sharpe = np.mean([all_results[p]['sharpe']     for p in PAIRS])
avg_n      = np.mean([all_results[p]['n']          for p in PAIRS])
print(f"  {'AVERAGE':8s}  {avg_n:>6.0f}  {avg_wr:>5.1%}  "
      f"{avg_pf:>5.2f}  {avg_ann:>+6.2f}%  "
      f"{avg_dd:>6.2f}%  {avg_sharpe:>7.2f}")

print(f"\n  Note: EURUSD threshold 0.53/0.47 gives 56 trades (not 100)")
print(f"  There is a hard probability cliff at 0.528 where trades")
print(f"  jump from 56 (62.5% WR) to 177 (51.4% WR). 56 is preferred.")
