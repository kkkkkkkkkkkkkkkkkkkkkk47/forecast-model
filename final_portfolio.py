"""
Final Portfolio — Best Model Per Pair
======================================
Uses the winning model from the ensemble evaluation:

  GBPUSD : Stack-cal  (Sharpe 1.75 vs XGB 1.47)
  EURUSD : XGB-cal    (Sharpe 2.72 vs Stack -0.18)
  USDJPY : Stack-cal  (Sharpe 2.38 vs XGB 0.92)
  USDCAD : Stack-cal  (Sharpe 1.81 vs XGB 1.07)
  EURJPY : XGB-cal    (Sharpe 1.69 vs Stack 1.21)

Portfolio construction:
  - Equal risk allocation: 1% of equity per trade per pair
  - 10x leverage (standard retail FX)
  - Trades are independent — multiple pairs can be active simultaneously
  - Daily portfolio P&L = sum of all open/closed trade P&L on that day

Outputs:
  ./results/final_portfolio_equity.csv   — daily equity curve
  ./results/final_portfolio_trades.csv   — all trades across all pairs
  ./results/final_portfolio_summary.csv  — full metrics
"""

import pandas as pd
import numpy as np
import os

RESULT_DIR = './results'
ENS_DIR    = './models/ensemble'
os.makedirs(RESULT_DIR, exist_ok=True)

HORIZON     = 5
INIT_EQUITY = 100_000
RISK        = 0.01
LEVERAGE    = 10

SPREAD_COST = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.00012, 'USDCAD': 0.00015, 'EURJPY': 0.00018,
}

# Best model + strategy per pair
CONFIG = {
    'GBPUSD': dict(prob_col='prob_stack_cal', tl=0.60, ts=0.40, short=True),
    'EURUSD': dict(prob_col='prob_xgb_cal',   tl=0.60, ts=0.40, short=True),
    'USDJPY': dict(prob_col='prob_stack_cal', tl=0.60, ts=0.40, short=False),
    'USDCAD': dict(prob_col='prob_stack_cal', tl=0.55, ts=0.40, short=True),
    'EURJPY': dict(prob_col='prob_xgb_cal',   tl=0.58, ts=0.40, short=False),
}

# -----------------------------------------------------------------------
# Run backtest per pair, collect all trades with dates
# -----------------------------------------------------------------------
all_trades   = []
pair_equity  = {}   # pair → final equity scalar
pair_metrics = []

print("="*60)
print(" FINAL PORTFOLIO — BEST MODEL PER PAIR")
print("="*60)

for pair, cfg in CONFIG.items():
    df = pd.read_csv(f'{ENS_DIR}/{pair}_ensemble_preds.csv',
                     index_col=0, parse_dates=True).sort_index()

    spread   = SPREAD_COST[pair]
    prob_col = cfg['prob_col']
    tl, ts   = cfg['tl'], cfg['ts']
    allow_sh = cfg['short']

    equity = INIT_EQUITY
    i = 0
    pair_trades = []

    while i < len(df) - HORIZON:
        p = df[prob_col].iloc[i]
        if   p > tl:                  d =  1
        elif allow_sh and p < ts:     d = -1
        else:                         i += 1; continue

        entry_date = df.index[i]
        exit_date  = df.index[i + HORIZON]
        ret        = d * df['actual_ret'].iloc[i] - spread
        pnl        = equity * RISK * LEVERAGE * (np.exp(ret) - 1)
        equity    += pnl

        pair_trades.append({
            'pair'       : pair,
            'entry_date' : entry_date,
            'exit_date'  : exit_date,
            'direction'  : 'LONG' if d == 1 else 'SHORT',
            'prob'       : round(p, 4),
            'net_ret'    : round(ret, 6),
            'pnl'        : round(pnl, 2),
            'model'      : prob_col,
        })
        i += HORIZON

    all_trades.extend(pair_trades)
    pair_equity[pair] = equity

    # Per-pair stats
    t       = pd.DataFrame(pair_trades)
    if t.empty:
        continue
    winners = t[t['pnl'] > 0]
    losers  = t[t['pnl'] <= 0]
    pf      = (winners['pnl'].sum() / abs(losers['pnl'].sum())
               if len(losers) and losers['pnl'].sum() != 0 else np.inf)
    wr      = (t['pnl'] > 0).mean()
    ann     = ((equity/INIT_EQUITY)**(365/max(
               (t['exit_date'].max()-t['entry_date'].min()).days, 1))-1)*100
    sh      = (t['net_ret'].mean()/t['net_ret'].std()*np.sqrt(252/HORIZON)
               if t['net_ret'].std() > 0 else 0)
    longs   = t[t['direction']=='LONG']
    shorts  = t[t['direction']=='SHORT']

    print(f"\n  {pair}  [{prob_col}]")
    print(f"  Trades: {len(t)}  (L:{len(longs)}  S:{len(shorts)})")
    print(f"  Win rate    : {wr:.1%}")
    print(f"  Profit factor: {pf:.2f}")
    print(f"  Ann. return : {ann:+.2f}%")
    print(f"  Sharpe      : {sh:.2f}")
    if len(longs):
        print(f"  Long  win % : {(longs['pnl']>0).mean():.1%}  "
              f"avg ${longs['pnl'].mean():,.0f}")
    if len(shorts):
        print(f"  Short win % : {(shorts['pnl']>0).mean():.1%}  "
              f"avg ${shorts['pnl'].mean():,.0f}")

    pair_metrics.append(dict(
        pair=pair, model=prob_col, n_trades=len(t),
        n_long=len(longs), n_short=len(shorts),
        win_rate=round(wr,4), profit_factor=round(pf,3),
        ann_ret_pct=round(ann,2), sharpe=round(sh,3),
        final_equity=round(equity,2),
        total_pnl=round(equity-INIT_EQUITY,2),
    ))

# -----------------------------------------------------------------------
# Build combined portfolio equity curve
# -----------------------------------------------------------------------
print(f"\n{'='*60}")
print(" COMBINED PORTFOLIO EQUITY CURVE")
print("="*60)

trades_df = pd.DataFrame(all_trades)
trades_df['entry_date'] = pd.to_datetime(trades_df['entry_date'])
trades_df['exit_date']  = pd.to_datetime(trades_df['exit_date'])

# Build daily P&L: credit each trade's P&L on its exit date
all_dates = pd.date_range(
    start=trades_df['entry_date'].min(),
    end  =trades_df['exit_date'].max(),
    freq ='B'
)

daily_pnl = pd.Series(0.0, index=all_dates)
for _, row in trades_df.iterrows():
    if row['exit_date'] in daily_pnl.index:
        daily_pnl[row['exit_date']] += row['pnl']

portfolio_equity = INIT_EQUITY + daily_pnl.cumsum()

# -----------------------------------------------------------------------
# Portfolio metrics
# -----------------------------------------------------------------------
final_eq  = portfolio_equity.iloc[-1]
total_ret = (final_eq / INIT_EQUITY - 1) * 100
n_days    = (all_dates[-1] - all_dates[0]).days
ann_ret   = ((final_eq / INIT_EQUITY) ** (365 / max(n_days, 1)) - 1) * 100
roll_max  = portfolio_equity.cummax()
max_dd    = ((portfolio_equity - roll_max) / roll_max * 100).min()
dr        = portfolio_equity.pct_change().dropna()
sharpe    = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0
calmar    = ann_ret / abs(max_dd) if max_dd != 0 else np.inf

# Win/loss on whole trade log
total_winners = (trades_df['pnl'] > 0).sum()
total_losers  = (trades_df['pnl'] <= 0).sum()
overall_wr    = total_winners / len(trades_df)
avg_win       = trades_df[trades_df['pnl']>0]['pnl'].mean()
avg_loss      = trades_df[trades_df['pnl']<=0]['pnl'].mean()
overall_pf    = (trades_df[trades_df['pnl']>0]['pnl'].sum() /
                 abs(trades_df[trades_df['pnl']<=0]['pnl'].sum()))

# Monthly returns
monthly = portfolio_equity.resample('M').last().pct_change().dropna() * 100
pos_months = (monthly > 0).sum()
neg_months = (monthly <= 0).sum()

print(f"""
  Period          : {all_dates[0].date()} → {all_dates[-1].date()}
  Starting equity : ${INIT_EQUITY:,}

  ── Returns ──────────────────────────────
  Total return    : {total_ret:+.2f}%
  Final equity    : ${final_eq:,.0f}
  Ann. return     : {ann_ret:+.2f}%
  Best month      : {monthly.max():+.2f}%
  Worst month     : {monthly.min():+.2f}%
  Positive months : {pos_months} / {len(monthly)}

  ── Risk ─────────────────────────────────
  Max drawdown    : {max_dd:.2f}%
  Sharpe (ann)    : {sharpe:.2f}
  Calmar ratio    : {calmar:.2f}

  ── Trades ───────────────────────────────
  Total trades    : {len(trades_df)}
  Overall win rate: {overall_wr:.1%}
  Avg win         : ${avg_win:,.0f}
  Avg loss        : ${avg_loss:,.0f}
  Overall PF      : {overall_pf:.2f}
""")

print("  Per-pair P&L contribution:")
for m in pair_metrics:
    pct_contrib = m['total_pnl'] / (final_eq - INIT_EQUITY) * 100 if (final_eq - INIT_EQUITY) != 0 else 0
    print(f"    {m['pair']:8s} [{m['model']:15s}]  "
          f"${m['total_pnl']:+7,.0f}  ({pct_contrib:+5.1f}% of total P&L)  "
          f"Sharpe={m['sharpe']:.2f}")

# -----------------------------------------------------------------------
# Monthly returns table
# -----------------------------------------------------------------------
print(f"\n  Monthly returns (%):")
monthly_df = monthly.rename('ret')
monthly_df.index = monthly_df.index.strftime('%Y-%m')
for yr in sorted(set(d[:4] for d in monthly_df.index)):
    row = {d[5:]: round(v, 2) for d, v in monthly_df.items() if d[:4] == yr}
    months_str = "  ".join(f"{m}:{v:+5.1f}%" for m, v in row.items())
    print(f"  {yr}: {months_str}")

# -----------------------------------------------------------------------
# Save outputs
# -----------------------------------------------------------------------
port_df = pd.DataFrame({
    'portfolio_equity': portfolio_equity,
    'daily_pnl'       : daily_pnl,
    'drawdown_pct'    : (portfolio_equity - portfolio_equity.cummax()) /
                         portfolio_equity.cummax() * 100,
})
port_df.index.name = 'date'
port_df.to_csv(f'{RESULT_DIR}/final_portfolio_equity.csv')

trades_df.to_csv(f'{RESULT_DIR}/final_portfolio_trades.csv', index=False)

summary_df = pd.DataFrame(pair_metrics)
summary_df.to_csv(f'{RESULT_DIR}/final_portfolio_summary.csv', index=False)

# Portfolio-level summary row
port_summary = pd.DataFrame([{
    'total_trades'   : len(trades_df),
    'overall_win_rate': round(overall_wr, 4),
    'overall_pf'     : round(overall_pf, 3),
    'total_ret_pct'  : round(total_ret, 2),
    'ann_ret_pct'    : round(ann_ret, 2),
    'max_dd_pct'     : round(max_dd, 2),
    'sharpe'         : round(sharpe, 3),
    'calmar'         : round(calmar, 3),
    'pos_months'     : pos_months,
    'neg_months'     : neg_months,
    'final_equity'   : round(final_eq, 2),
}])
port_summary.to_csv(f'{RESULT_DIR}/final_portfolio_metrics.csv', index=False)

print(f"\n  Saved:")
print(f"    {RESULT_DIR}/final_portfolio_equity.csv")
print(f"    {RESULT_DIR}/final_portfolio_trades.csv")
print(f"    {RESULT_DIR}/final_portfolio_summary.csv")
print(f"    {RESULT_DIR}/final_portfolio_metrics.csv")
