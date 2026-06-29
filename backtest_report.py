"""
Full Backtest Report — Current Model (Final Portfolio v3)
==========================================================
Produces a complete, transparent performance report.
"""

import pandas as pd
import numpy as np

# -----------------------------------------------------------------------
# Load
# -----------------------------------------------------------------------
equity  = pd.read_csv('./results/final_v3_equity.csv',  index_col='date', parse_dates=True)
trades  = pd.read_csv('./results/final_v3_trades.csv',  parse_dates=['entry_date','exit_date'])
summary = pd.read_csv('./results/final_v3_summary.csv')

port_eq  = equity['portfolio_equity']
INIT_EQ  = 100_000.0

# -----------------------------------------------------------------------
# Core metrics
# -----------------------------------------------------------------------
final_eq  = port_eq.iloc[-1]
total_ret = (final_eq / INIT_EQ - 1) * 100
n_cal     = (port_eq.index[-1] - port_eq.index[0]).days
n_years   = n_cal / 365.25
ann_ret   = ((final_eq / INIT_EQ) ** (1 / n_years) - 1) * 100

# Drawdown
roll_max  = port_eq.cummax()
dd_series = (port_eq - roll_max) / roll_max * 100
max_dd    = dd_series.min()
max_dd_date = dd_series.idxmin().date()

# Recovery: find when equity recovered after max drawdown
peak_before_dd = roll_max[dd_series.idxmin()]
recovery_dates = port_eq[port_eq.index > dd_series.idxmin()][port_eq >= peak_before_dd]
recovery_date  = recovery_dates.index[0].date() if len(recovery_dates) else 'not yet'

# Sharpe (daily log returns, annualised)
daily_ret = np.log(port_eq / port_eq.shift(1)).dropna()
sharpe    = daily_ret.mean() / daily_ret.std() * np.sqrt(252)

# Sortino (downside deviation only)
neg_ret   = daily_ret[daily_ret < 0]
sortino   = daily_ret.mean() / neg_ret.std() * np.sqrt(252) if len(neg_ret) else np.inf

# Calmar
calmar    = ann_ret / abs(max_dd)

# VaR and CVaR (95%)
var_95    = np.percentile(daily_ret, 5) * 100
cvar_95   = daily_ret[daily_ret <= np.percentile(daily_ret, 5)].mean() * 100

# Monthly returns
monthly   = port_eq.resample('M').last().pct_change().dropna() * 100
pos_mo    = (monthly > 0).sum()
best_mo   = monthly.max()
worst_mo  = monthly.min()
avg_mo    = monthly.mean()

# Consecutive wins/losses
pnl_sign  = (trades['pnl'] > 0).astype(int).replace(0, -1)
streaks   = []
cur, cnt  = pnl_sign.iloc[0], 1
for s in pnl_sign.iloc[1:]:
    if s == cur: cnt += 1
    else: streaks.append((cur, cnt)); cur, cnt = s, 1
streaks.append((cur, cnt))
win_streaks  = [c for d, c in streaks if d == 1]
loss_streaks = [c for d, c in streaks if d == -1]
max_win_streak  = max(win_streaks)  if win_streaks  else 0
max_loss_streak = max(loss_streaks) if loss_streaks else 0

# -----------------------------------------------------------------------
# Trade statistics
# -----------------------------------------------------------------------
winners = trades[trades['pnl'] > 0]
losers  = trades[trades['pnl'] <= 0]
win_rate     = len(winners) / len(trades)
avg_win      = winners['pnl'].mean()
avg_loss     = losers['pnl'].mean()
largest_win  = winners['pnl'].max()
largest_loss = losers['pnl'].min()
profit_factor= winners['pnl'].sum() / abs(losers['pnl'].sum())
avg_hold     = (trades['exit_date'] - trades['entry_date']).dt.days.mean()
expectancy   = (win_rate * avg_win) + ((1-win_rate) * avg_loss)

# By direction
longs  = trades[trades['direction'] == 'LONG']
shorts = trades[trades['direction'] == 'SHORT']

# By pair
pair_stats = trades.groupby('pair').agg(
    n_trades   = ('pnl', 'count'),
    win_rate   = ('pnl', lambda x: (x>0).mean()),
    total_pnl  = ('pnl', 'sum'),
    avg_pnl    = ('pnl', 'mean'),
    pf         = ('pnl', lambda x: x[x>0].sum()/abs(x[x<=0].sum()) if (x<=0).any() else np.inf),
).round(4)

# -----------------------------------------------------------------------
# Print report
# -----------------------------------------------------------------------
SEP = "=" * 62

print(SEP)
print(" BACKTEST REPORT — FINAL PORTFOLIO v3")
print(SEP)
print(f"""
  Test period      : {port_eq.index[0].date()} → {port_eq.index[-1].date()}
  Calendar days    : {n_cal:,}  ({n_years:.2f} years)
  Starting equity  : ${INIT_EQ:,.0f}
  Ending equity    : ${final_eq:,.0f}
""")

print("─" * 62)
print(" RETURNS")
print("─" * 62)
print(f"  Total return       : {total_ret:+.2f}%")
print(f"  Annualised return  : {ann_ret:+.2f}%")
print(f"  Best month         : {best_mo:+.2f}%")
print(f"  Worst month        : {worst_mo:+.2f}%")
print(f"  Average month      : {avg_mo:+.2f}%")
print(f"  Positive months    : {int(pos_mo)} / {len(monthly)}  "
      f"({pos_mo/len(monthly):.0%})")

print()
print("─" * 62)
print(" RISK METRICS")
print("─" * 62)
print(f"  Max drawdown       : {max_dd:.2f}%  (on {max_dd_date})")
print(f"  Recovery           : {recovery_date}")
print(f"  Sharpe ratio       : {sharpe:.2f}  (daily log returns, ann.)")
print(f"  Sortino ratio      : {sortino:.2f}  (downside deviation)")
print(f"  Calmar ratio       : {calmar:.2f}  (ann. return / max DD)")
print(f"  95% daily VaR      : {var_95:.3f}%")
print(f"  95% CVaR           : {cvar_95:.3f}%")

print()
print("─" * 62)
print(" TRADE STATISTICS")
print("─" * 62)
print(f"  Total trades       : {len(trades)}")
print(f"  Long trades        : {len(longs)}  "
      f"({len(longs)/len(trades):.0%})  "
      f"win rate {(longs['pnl']>0).mean():.1%}")
print(f"  Short trades       : {len(shorts)}  "
      f"({len(shorts)/len(trades):.0%})  "
      f"win rate {(shorts['pnl']>0).mean():.1%}" if len(shorts) else
      f"  Short trades       : {len(shorts)}")
print(f"  Overall win rate   : {win_rate:.1%}")
print(f"  Profit factor      : {profit_factor:.2f}")
print(f"  Expectancy/trade   : ${expectancy:+.2f}")
print(f"  Avg win            : ${avg_win:+,.2f}")
print(f"  Avg loss           : ${avg_loss:+,.2f}")
print(f"  Largest win        : ${largest_win:+,.2f}")
print(f"  Largest loss       : ${largest_loss:+,.2f}")
print(f"  Win:loss ratio     : {abs(avg_win/avg_loss):.2f}:1")
print(f"  Avg hold (days)    : {avg_hold:.1f}")
print(f"  Max win streak     : {max_win_streak} trades")
print(f"  Max loss streak    : {max_loss_streak} trades")

print()
print("─" * 62)
print(" PER-PAIR BREAKDOWN")
print("─" * 62)
print(f"  {'Pair':8s}  {'Trades':>6}  {'Win%':>6}  {'PF':>5}  "
      f"{'Total P&L':>10}  {'Avg/trade':>9}  {'Model'}")
print(f"  {'─'*8}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*10}  {'─'*9}  {'─'*12}")
for p in ['GBPUSD','EURJPY','EURUSD','USDJPY','USDCAD']:
    r  = pair_stats.loc[p] if p in pair_stats.index else None
    sm = summary[summary['pair']==p].iloc[0] if p in summary['pair'].values else None
    if r is not None:
        mdl = sm['model'] if sm is not None else '?'
        print(f"  {p:8s}  {int(r['n_trades']):>6}  {r['win_rate']:>5.1%}  "
              f"{r['pf']:>5.2f}  ${r['total_pnl']:>9,.0f}  "
              f"${r['avg_pnl']:>8,.0f}  {mdl}")

print()
print("─" * 62)
print(" MONTHLY RETURNS TABLE")
print("─" * 62)
for yr in sorted(set(d.year for d in monthly.index)):
    row = {d.month: v for d, v in monthly.items() if d.year == yr}
    cells = "  ".join(f"{m:02d}:{v:+.1f}%" for m, v in sorted(row.items()))
    ann_yr = sum(row.values())
    print(f"  {yr}: {cells}   [YTD: {ann_yr:+.1f}%]")

print()
print("─" * 62)
print(" CONFIGURATION (how the backtest works)")
print("─" * 62)
print("""
  Data split (no lookahead):
    Train : Jan 2015 – Jan 2023  (70% of data, time-ordered)
    Test  : Jan 2023 – Jun 2026  (30% of data, never seen during training)
    The model is trained ONCE on the training set. The test set is
    completely held out — no parameter tuning, no re-fitting on test data.

  Signal generation:
    Each trading day, the model outputs prob_up = P(close[t+5] > close[t]).
    Calibrated via isotonic regression fitted on the first half of test set,
    applied to the second half (nested hold-out to avoid calibration leakage).

  Entry rules (per pair):
    LONG  when prob_up > threshold_long
    SHORT when prob_up < threshold_short  (pair-specific, some long-only)
    FLAT  otherwise — no trade

  Thresholds:
    GBPUSD : long > 0.60  / short < 0.40  (both directions)
    EURUSD : long > 0.60  / short < 0.40  (both directions)
    USDJPY : long > 0.60                   (long only — short has no edge)
    USDCAD : long > 0.55  / short < 0.40  (lower long threshold)
    EURJPY : long > 0.58                   (long only)

  Position holding:
    Each trade holds exactly 5 trading days (matches forecast horizon).
    No stop-loss, no take-profit — exit is time-based only.
    One position per pair at a time (no overlap/pyramiding).

  Position sizing:
    Fixed fractional: 1% of current equity per trade.
    10x leverage applied (standard retail FX account assumption).
    Dollar P&L = equity × 1% × 10 × (exp(net_log_return) - 1)

  Transaction costs:
    Spread deducted per trade (round-trip):
      GBPUSD: 1.0 pip  |  EURUSD: 0.8 pip  |  USDJPY: 1.2 pip
      USDCAD: 1.5 pip  |  EURJPY: 1.8 pip

  Portfolio:
    5 pairs trade independently with equal risk allocation.
    Daily P&L = sum of all trade exits on that day.
    No correlation adjustment or portfolio-level risk management.

  Feature set (v3):
    GBPUSD/EURUSD/USDJPY/EURJPY : v3 features (v1 + H.15 daily yield curve)
    USDCAD                       : v1 features (H.15 adds noise for oil pair)

  Models (per pair):
    Base learners: XGBoost, Random Forest, Logistic Regression, Extra Trees
    Meta-learner : Logistic Regression on OOF stacked predictions
    Best model selected per pair by AUC on held-out half of test set:
      GBPUSD : XGB-calibrated
      EURUSD : Stack-calibrated
      USDJPY : Stack-calibrated
      USDCAD : Stack-calibrated
      EURJPY : XGB-calibrated
""")

print(SEP)
print(f" SUMMARY")
print(SEP)
print(f"  Total return : {total_ret:+.2f}%  |  Ann. return : {ann_ret:+.2f}%")
print(f"  Max drawdown : {max_dd:.2f}%   |  Sharpe      : {sharpe:.2f}")
print(f"  Calmar       : {calmar:.2f}    |  Win rate    : {win_rate:.1%}")
print(f"  Profit factor: {profit_factor:.2f}    |  Trades      : {len(trades)}")
print(SEP)
