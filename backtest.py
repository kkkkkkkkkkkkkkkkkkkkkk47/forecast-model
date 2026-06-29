"""
Backtest Engine
================
Simulates a directional trading strategy on top of model predictions.

Strategy rules:
  - Go LONG  when prob_up > THRESH_LONG
  - Go SHORT when prob_up < THRESH_SHORT  (i.e. prob_down > THRESH_LONG)
  - Flat otherwise (no trade)
  - Hold for HORIZON trading days (5), then exit
  - One position at a time per pair
  - Position sizing: fixed fractional (1% of equity per trade)
  - Transaction cost: 0.5 pip spread per side (pair-specific)
  - No leverage assumed beyond the fixed fraction

Outputs:
  ./results/backtest_summary.csv   — per-pair headline metrics
  ./results/<PAIR>_equity.csv      — daily equity curve
"""

import pandas as pd
import numpy as np
import os

RESULT_DIR = './results'
os.makedirs(RESULT_DIR, exist_ok=True)

PAIRS      = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
HORIZON    = 5          # days per trade (matches forecast horizon)
THRESH_LONG  = 0.60    # prob_up threshold to go long
THRESH_SHORT = 0.40    # prob_up threshold to go short (prob_down > 0.60)
INIT_EQUITY  = 100_000 # starting equity ($)
RISK_PER_TRADE = 0.01  # 1% of equity per trade (base position size)
LEVERAGE       = 10   # 10:1 leverage — standard retail FX account

# Typical round-trip spread cost in log-return terms (very conservative)
SPREAD_COST = {
    'GBPUSD': 0.00010,   # ~1 pip
    'EURUSD': 0.00008,   # ~0.8 pip
    'USDJPY': 0.00012,   # ~1.2 pip
    'USDCAD': 0.00015,   # ~1.5 pip
    'EURJPY': 0.00018,   # ~1.8 pip
}

all_summaries = []

for pair in PAIRS:
    print(f"\n{'='*55}")
    print(f" {pair}")
    print('='*55)

    df = pd.read_csv(
        f'{RESULT_DIR}/{pair}_test_predictions.csv',
        index_col=0, parse_dates=True
    ).sort_index()

    spread = SPREAD_COST[pair]

    # ------------------------------------------------------------------
    # Build trade log
    # Each row is one potential trade signal (one per trading day)
    # We hold HORIZON days, so we check for overlapping positions.
    # Simple rule: skip a new signal if a trade is still open.
    # ------------------------------------------------------------------
    equity   = INIT_EQUITY
    eq_curve = []          # (date, equity) after each trade closes
    trades   = []

    i = 0
    while i < len(df) - HORIZON:
        row        = df.iloc[i]
        entry_date = df.index[i]
        prob_up    = row['prob_up']

        # Determine signal
        if prob_up > THRESH_LONG:
            direction = 1    # long
        elif prob_up < THRESH_SHORT:
            direction = -1   # short
        else:
            eq_curve.append((entry_date, equity))
            i += 1
            continue

        # Exit HORIZON days later
        exit_idx   = i + HORIZON
        exit_date  = df.index[exit_idx]
        exit_row   = df.iloc[exit_idx]

        # P&L = direction × actual 5-day log return − spread cost
        gross_ret  = direction * row['actual_ret']
        net_ret    = gross_ret - spread

        # Fixed fractional sizing
        trade_size = equity * RISK_PER_TRADE
        pnl        = trade_size * net_ret / 0.01  # scale: 1% risk → net_ret in log units

        # Actually: simpler and cleaner — just apply net log return to equity fraction
        # trade_size = equity * RISK_PER_TRADE
        # dollar_pnl = trade_size * (exp(net_ret) - 1)
        dollar_pnl = trade_size * LEVERAGE * (np.exp(net_ret) - 1)

        equity    += dollar_pnl
        eq_curve.append((exit_date, equity))

        trades.append({
            'entry_date' : entry_date,
            'exit_date'  : exit_date,
            'direction'  : 'LONG' if direction == 1 else 'SHORT',
            'prob_up'    : round(prob_up, 4),
            'gross_ret'  : round(gross_ret, 6),
            'net_ret'    : round(net_ret, 6),
            'dollar_pnl' : round(dollar_pnl, 2),
            'equity'     : round(equity, 2),
        })

        i = exit_idx   # jump to next non-overlapping bar

    if not trades:
        print(f"  No trades generated (check thresholds)")
        continue

    trades_df = pd.DataFrame(trades).set_index('entry_date')
    eq_df     = pd.DataFrame(eq_curve, columns=['date','equity']).set_index('date')

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------
    n_trades   = len(trades_df)
    winners    = trades_df[trades_df['dollar_pnl'] > 0]
    losers     = trades_df[trades_df['dollar_pnl'] <= 0]
    win_rate   = len(winners) / n_trades
    avg_win    = winners['dollar_pnl'].mean() if len(winners) else 0
    avg_loss   = losers['dollar_pnl'].mean()  if len(losers)  else 0
    profit_factor = (winners['dollar_pnl'].sum() /
                     abs(losers['dollar_pnl'].sum())) if len(losers) else np.inf

    total_pnl  = equity - INIT_EQUITY
    total_ret  = (equity / INIT_EQUITY - 1) * 100

    # Annualised return
    n_days     = (trades_df.index.max() - trades_df.index.min()).days
    ann_ret    = ((equity / INIT_EQUITY) ** (365 / max(n_days, 1)) - 1) * 100

    # Max drawdown on equity curve
    eq_series  = eq_df['equity']
    roll_max   = eq_series.cummax()
    drawdowns  = (eq_series - roll_max) / roll_max * 100
    max_dd     = drawdowns.min()

    # Sharpe (using per-trade returns, annualised assuming ~252/HORIZON trades/yr)
    trade_rets = trades_df['net_ret']
    periods_yr = 252 / HORIZON
    sharpe     = (trade_rets.mean() / trade_rets.std() * np.sqrt(periods_yr)
                  if trade_rets.std() > 0 else 0)

    # Long / short breakdown
    longs  = trades_df[trades_df['direction'] == 'LONG']
    shorts = trades_df[trades_df['direction'] == 'SHORT']

    print(f"  Test period  : {trades_df.index.min().date()} → {trades_df.index.max().date()}")
    print(f"  Trades       : {n_trades}  (L:{len(longs)}  S:{len(shorts)})")
    print(f"  Win rate     : {win_rate:.1%}")
    print(f"  Avg win      : ${avg_win:,.0f}")
    print(f"  Avg loss     : ${avg_loss:,.0f}")
    print(f"  Profit factor: {profit_factor:.2f}")
    print(f"  Total P&L    : ${total_pnl:,.0f}  ({total_ret:+.1f}%)")
    print(f"  Ann. return  : {ann_ret:+.1f}%")
    print(f"  Max drawdown : {max_dd:.1f}%")
    print(f"  Sharpe ratio : {sharpe:.2f}")

    if len(longs):
        lw = (longs['dollar_pnl'] > 0).mean()
        print(f"  Long  win rate: {lw:.1%}  |  avg P&L: ${longs['dollar_pnl'].mean():,.0f}")
    if len(shorts):
        sw = (shorts['dollar_pnl'] > 0).mean()
        print(f"  Short win rate: {sw:.1%}  |  avg P&L: ${shorts['dollar_pnl'].mean():,.0f}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    trades_df.to_csv(f'{RESULT_DIR}/{pair}_trades.csv')
    eq_df.to_csv(f'{RESULT_DIR}/{pair}_equity.csv')

    all_summaries.append({
        'pair'           : pair,
        'n_trades'       : n_trades,
        'n_long'         : len(longs),
        'n_short'        : len(shorts),
        'win_rate'       : round(win_rate, 4),
        'avg_win_$'      : round(avg_win, 2),
        'avg_loss_$'     : round(avg_loss, 2),
        'profit_factor'  : round(profit_factor, 3),
        'total_pnl_$'    : round(total_pnl, 2),
        'total_ret_%'    : round(total_ret, 2),
        'ann_ret_%'      : round(ann_ret, 2),
        'max_drawdown_%' : round(max_dd, 2),
        'sharpe'         : round(sharpe, 3),
    })

# ------------------------------------------------------------------
# Summary table
# ------------------------------------------------------------------
summary = pd.DataFrame(all_summaries)
summary.to_csv(f'{RESULT_DIR}/backtest_summary.csv', index=False)

print(f"\n\n{'='*55}")
print(" BACKTEST SUMMARY  (threshold: >{THRESH_LONG:.0%} long / <{THRESH_SHORT:.0%} short)")
print(f" Initial equity: ${INIT_EQUITY:,}  |  Risk per trade: {RISK_PER_TRADE:.0%}  |  Leverage: {LEVERAGE}x")
print('='*55)
cols = ['pair','n_trades','win_rate','profit_factor',
        'total_ret_%','ann_ret_%','max_drawdown_%','sharpe']
print(summary[cols].to_string(index=False))
print(f"\nDetailed results saved -> {RESULT_DIR}/")
