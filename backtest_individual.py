"""
Individual Model Backtest — Each Pair Tested Separately
=========================================================
Each pair runs as a standalone $100,000 account.
Shows exactly what each model delivers on its own.
"""

import pandas as pd
import numpy as np

INIT_EQ = 100_000.0
PAIRS   = ['GBPUSD', 'EURJPY', 'EURUSD', 'USDJPY', 'USDCAD']

all_trades = pd.read_csv('./results/final_v3_trades.csv',
                         parse_dates=['entry_date', 'exit_date'])

# -----------------------------------------------------------------------
# Helper: full stats from a trade list
# -----------------------------------------------------------------------
def full_stats(trades_df, init_eq=INIT_EQ):
    if trades_df.empty:
        return {}

    # Rebuild equity curve from scratch for this pair alone
    equity = init_eq
    eq_curve = []
    for _, row in trades_df.sort_values('entry_date').iterrows():
        pnl    = equity * 0.01 * 10 * (np.exp(row['net_ret']) - 1)
        equity += pnl
        eq_curve.append({'date': row['exit_date'], 'equity': equity, 'pnl': pnl})

    eq_df  = pd.DataFrame(eq_curve).set_index('date')['equity']
    # Deduplicate dates (multiple exits same day)
    eq_df  = eq_df.groupby(eq_df.index).last()

    final_eq  = eq_df.iloc[-1]
    total_ret = (final_eq / init_eq - 1) * 100
    n_days    = (trades_df['entry_date'].max() - trades_df['entry_date'].min()).days
    ann_ret   = ((final_eq / init_eq) ** (365 / max(n_days, 1)) - 1) * 100

    roll_max = eq_df.cummax()
    dd       = (eq_df - roll_max) / roll_max * 100
    max_dd   = dd.min()
    max_dd_d = dd.idxmin().date() if hasattr(dd.idxmin(), 'date') else dd.idxmin()

    # Sharpe on trade-level returns
    r      = trades_df['net_ret']
    sharpe = r.mean() / r.std() * np.sqrt(252 / 5) if r.std() > 0 else 0
    neg_r  = r[r < 0]
    sortino= r.mean() / neg_r.std() * np.sqrt(252 / 5) if len(neg_r) > 0 and neg_r.std() > 0 else np.inf
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else np.inf

    winners = trades_df[trades_df['pnl'] > 0]   # Note: using stored pnl for win/loss classification
    # Recalculate pnl for accuracy
    losers  = trades_df[trades_df['net_ret'] <= 0]
    winners = trades_df[trades_df['net_ret'] > 0]
    win_rate= len(winners) / len(trades_df)
    avg_win = winners['net_ret'].mean() * init_eq * 0.01 * 10
    avg_los = losers['net_ret'].mean()  * init_eq * 0.01 * 10 if len(losers) else 0

    pf_num  = sum(r for r in trades_df['net_ret'] if r > 0)
    pf_den  = abs(sum(r for r in trades_df['net_ret'] if r <= 0))
    pf      = pf_num / pf_den if pf_den > 0 else np.inf

    longs   = trades_df[trades_df['direction'] == 'LONG']
    shorts  = trades_df[trades_df['direction'] == 'SHORT']

    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_los)

    # Monthly returns
    monthly = eq_df.resample('M').last().pct_change().dropna() * 100
    pos_mo  = (monthly > 0).sum() if len(monthly) else 0

    # Consecutive streaks
    signs   = (trades_df['net_ret'] > 0).astype(int).replace(0, -1).tolist()
    streaks = []
    if signs:
        cur, cnt = signs[0], 1
        for s in signs[1:]:
            if s == cur: cnt += 1
            else: streaks.append((cur, cnt)); cur, cnt = s, 1
        streaks.append((cur, cnt))
    max_win_streak  = max((c for d,c in streaks if d == 1),  default=0)
    max_loss_streak = max((c for d,c in streaks if d == -1), default=0)

    return dict(
        n_trades        = len(trades_df),
        n_long          = len(longs),
        n_short         = len(shorts),
        win_rate        = win_rate,
        profit_factor   = pf,
        avg_win_d       = avg_win,
        avg_loss_d      = avg_los,
        expectancy_d    = expectancy,
        long_wr         = (longs['net_ret'] > 0).mean() if len(longs) else np.nan,
        short_wr        = (shorts['net_ret'] > 0).mean() if len(shorts) else np.nan,
        total_ret_pct   = total_ret,
        ann_ret_pct     = ann_ret,
        final_equity    = final_eq,
        max_dd_pct      = max_dd,
        max_dd_date     = max_dd_d,
        sharpe          = sharpe,
        sortino         = sortino,
        calmar          = calmar,
        pos_months      = int(pos_mo),
        total_months    = len(monthly),
        best_month_pct  = monthly.max() if len(monthly) else np.nan,
        worst_month_pct = monthly.min() if len(monthly) else np.nan,
        max_win_streak  = max_win_streak,
        max_loss_streak = max_loss_streak,
        period_start    = trades_df['entry_date'].min().date(),
        period_end      = trades_df['exit_date'].max().date(),
        model           = trades_df['model'].iloc[0],
        feat            = trades_df['feat'].iloc[0],
        eq_df           = eq_df,
        monthly         = monthly,
    )


# -----------------------------------------------------------------------
# Run per pair
# -----------------------------------------------------------------------
SEP   = "=" * 62
DSEP  = "─" * 62
results = {}

for pair in PAIRS:
    t = all_trades[all_trades['pair'] == pair].sort_values('entry_date').copy()
    s = full_stats(t)
    results[pair] = s

    print(SEP)
    print(f"  {pair}  |  {s['model']}  |  {s['feat']}")
    print(SEP)
    print(f"  Period       : {s['period_start']} → {s['period_end']}")
    print(f"  Starting equity: $100,000")
    print(f"  Final equity   : ${s['final_equity']:,.2f}")
    print()
    print(f"  ── Returns ────────────────────────────────────")
    print(f"  Total return    : {s['total_ret_pct']:+.2f}%")
    print(f"  Ann. return     : {s['ann_ret_pct']:+.2f}%")
    print(f"  Best month      : {s['best_month_pct']:+.2f}%")
    print(f"  Worst month     : {s['worst_month_pct']:+.2f}%")
    print(f"  Positive months : {s['pos_months']} / {s['total_months']}")
    print()
    print(f"  ── Risk ───────────────────────────────────────")
    print(f"  Max drawdown    : {s['max_dd_pct']:.2f}%  (on {s['max_dd_date']})")
    print(f"  Sharpe ratio    : {s['sharpe']:.2f}")
    print(f"  Sortino ratio   : {s['sortino']:.2f}")
    print(f"  Calmar ratio    : {s['calmar']:.2f}")
    print()
    print(f"  ── Trades ─────────────────────────────────────")
    print(f"  Total trades    : {s['n_trades']}  "
          f"(L:{s['n_long']}  S:{s['n_short']})")
    print(f"  Win rate        : {s['win_rate']:.1%}")
    if s['n_long'] > 0:
        print(f"  Long  win rate  : {s['long_wr']:.1%}  "
              f"({s['n_long']} trades)")
    if s['n_short'] > 0:
        print(f"  Short win rate  : {s['short_wr']:.1%}  "
              f"({s['n_short']} trades)")
    print(f"  Profit factor   : {s['profit_factor']:.2f}")
    print(f"  Expectancy      : ${s['expectancy_d']:+.2f} per trade")
    print(f"  Avg win         : ${s['avg_win_d']:+,.2f}")
    print(f"  Avg loss        : ${s['avg_loss_d']:+,.2f}")
    print(f"  Win:loss ratio  : {abs(s['avg_win_d']/s['avg_loss_d']):.2f}:1" if s['avg_loss_d'] != 0 else "")
    print(f"  Max win streak  : {s['max_win_streak']} trades")
    print(f"  Max loss streak : {s['max_loss_streak']} trades")
    print()
    print(f"  ── Monthly Returns ────────────────────────────")
    mo = s['monthly']
    for yr in sorted(set(d.year for d in mo.index)):
        row  = {d.month: v for d, v in mo.items() if d.year == yr}
        ytd  = sum(row.values())
        line = "  ".join(f"{m:02d}:{v:+.1f}%" for m, v in sorted(row.items()))
        print(f"  {yr}: {line}  [YTD {ytd:+.1f}%]")
    print()

# -----------------------------------------------------------------------
# Summary comparison table
# -----------------------------------------------------------------------
print(SEP)
print("  INDIVIDUAL MODEL COMPARISON — ALL PAIRS")
print(SEP)
print(f"\n  {'Pair':8s}  {'Model':12s}  {'Trades':>6}  {'Win%':>5}  "
      f"{'PF':>5}  {'Ann%':>6}  {'MaxDD%':>7}  {'Sharpe':>7}  {'Calmar':>7}")
print(f"  {'─'*8}  {'─'*12}  {'─'*6}  {'─'*5}  "
      f"{'─'*5}  {'─'*6}  {'─'*7}  {'─'*7}  {'─'*7}")

for pair in PAIRS:
    s = results[pair]
    print(f"  {pair:8s}  {s['model']:12s}  {s['n_trades']:>6}  "
          f"{s['win_rate']:>5.1%}  {s['profit_factor']:>5.2f}  "
          f"{s['ann_ret_pct']:>+6.2f}%  {s['max_dd_pct']:>6.2f}%  "
          f"{s['sharpe']:>7.2f}  {s['calmar']:>7.2f}")

print()
print(f"  {'─'*8}  {'─'*12}  {'─'*6}  {'─'*5}  "
      f"{'─'*5}  {'─'*6}  {'─'*7}  {'─'*7}  {'─'*7}")

# Averages
avg_ann    = np.mean([results[p]['ann_ret_pct']  for p in PAIRS])
avg_dd     = np.mean([results[p]['max_dd_pct']   for p in PAIRS])
avg_sharpe = np.mean([results[p]['sharpe']        for p in PAIRS])
avg_wr     = np.mean([results[p]['win_rate']      for p in PAIRS])
avg_pf     = np.mean([results[p]['profit_factor'] for p in PAIRS])
print(f"  {'AVERAGE':8s}  {'':12s}  {'':>6}  "
      f"{avg_wr:>5.1%}  {avg_pf:>5.2f}  "
      f"{avg_ann:>+6.2f}%  {avg_dd:>6.2f}%  "
      f"{avg_sharpe:>7.2f}")

# Save
rows = []
for pair in PAIRS:
    s = results[pair]
    rows.append({k: v for k, v in s.items()
                 if k not in ('eq_df', 'monthly')})
pd.DataFrame(rows).to_csv('./results/individual_backtest.csv', index=False)
print(f"\n  Saved → ./results/individual_backtest.csv")
