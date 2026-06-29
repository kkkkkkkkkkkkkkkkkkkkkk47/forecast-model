"""
1000-Trade Test Per Pair
=========================
Uses the existing intraday backtest (real M1 data, Histdata.com).
Takes the most recent 1000 trades per pair for the cleanest
out-of-sample test (Dec 2025 – Jun 2026).

Reports: Win rate, effective WR, P&L, Sharpe, max DD,
         all 4 RRR scenarios, and indicator comparison.
"""

import pandas as pd
import numpy as np
import os

PAIRS     = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']
BACKTEST  = './backtests'
OUT_DIR   = './results'
N_TRADES  = 1000

RRR_LIST  = ['1r0.7', '1r1.2', '1r1.5', '1r2.0']
RRR_DISP  = {'1r0.7':'1:0.7','1r1.2':'1:1.2','1r1.5':'1:1.5','1r2.0':'1:2.0'}
IND_COLS  = {
    'AAIM Model' : None,          # use pnl directly
    'EMA 9/21'   : 'ind_ema_signal',
    'MACD 12/26/9':'ind_macd_dir',
    'ADX 14'     : 'ind_adx_dir',
    'Ichimoku'   : 'ind_ichi_signal',
}

SEP  = "=" * 68
DSEP = "─" * 68

all_summary = []

for pair in PAIRS:
    path = f'{BACKTEST}/{pair}_backtest.csv'
    if not os.path.exists(path):
        print(f"  {pair}: backtest file not found")
        continue

    df = pd.read_csv(path, comment='#')
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').tail(N_TRADES).reset_index(drop=True)

    period_start = str(df['date'].iloc[0].date())
    period_end   = str(df['date'].iloc[-1].date())
    n            = len(df)

    print(f"\n{SEP}")
    print(f"  {pair}  —  {N_TRADES} Most Recent Trades")
    print(f"  Period: {period_start}  →  {period_end}")
    print(SEP)

    pair_rrr = {}
    for rrr in RRR_LIST:
        oc  = f'outcome_{rrr}'
        pnl = f'pnl_pct_{rrr}'
        if oc not in df.columns:
            continue

        tp      = (df[oc] == 'TP').sum()
        sl      = (df[oc] == 'SL').sum()
        timeout = (df[oc] == 'timeout').sum()
        wins    = (df[pnl] > 0).sum()
        clean_wr= tp / n
        eff_wr  = wins / n
        total_ret = df[pnl].sum()
        avg_win   = df[df[pnl]>0][pnl].mean()
        avg_loss  = df[df[pnl]<=0][pnl].mean() if (df[pnl]<=0).any() else 0
        pf        = (df[df[pnl]>0][pnl].sum() /
                     abs(df[df[pnl]<=0][pnl].sum())
                     if (df[pnl]<=0).any() else np.inf)
        # Sharpe on trade-level returns
        ret_s   = df[pnl]
        sharpe  = ret_s.mean() / ret_s.std() * np.sqrt(252/5) if ret_s.std() > 0 else 0
        # Max DD
        eq_curve = 100 + df[pnl].cumsum()
        mdd      = ((eq_curve - eq_curve.cummax()) / eq_curve.cummax() * 100).min()

        pair_rrr[rrr] = {
            'tp':tp,'sl':sl,'timeout':timeout,
            'clean_wr':clean_wr,'eff_wr':eff_wr,
            'total_ret':total_ret,'avg_win':avg_win,'avg_loss':avg_loss,
            'pf':pf,'sharpe':sharpe,'mdd':mdd
        }

        disp = RRR_DISP[rrr]
        print(f"\n  RRR {disp}:")
        print(f"    Clean WR     : {clean_wr:.1%}  ({tp} TP hits)")
        print(f"    Effective WR : {eff_wr:.1%}  ({wins} profitable trades)")
        print(f"    TP / SL / TO : {tp} / {sl} / {timeout}")
        print(f"    Total return : {total_ret:+.2f}%")
        print(f"    Avg win      : {avg_win:+.4f}%")
        print(f"    Avg loss     : {avg_loss:+.4f}%")
        print(f"    Profit factor: {pf:.2f}")
        print(f"    Sharpe ratio : {sharpe:.2f}")
        print(f"    Max drawdown : {mdd:.2f}%")

    # Indicator comparison at RRR 1:0.7
    print(f"\n  {DSEP}")
    print(f"  INDICATOR COMPARISON vs AAIM  (RRR 1:0.7, last {n} trades)")
    print(f"  {DSEP}")
    print(f"  {'Indicator':22s}  {'Clean WR':>9}  {'Eff WR':>8}  {'Total Ret':>10}  {'Sharpe':>7}")
    print(f"  {'─'*22}  {'─'*9}  {'─'*8}  {'─'*10}  {'─'*7}")

    rrr = '1r0.7'
    pnl = f'pnl_pct_{rrr}'

    # AAIM model row
    if rrr in pair_rrr:
        r = pair_rrr[rrr]
        print(f"  {'AAIM MODEL':22s}  {r['clean_wr']:>9.1%}  {r['eff_wr']:>8.1%}  "
              f"{r['total_ret']:>+10.2f}%  {r['sharpe']:>7.2f}  ← PROPRIETARY")

    # Indicator rows
    for ind_name, ind_col in list(IND_COLS.items())[1:]:
        if ind_col not in df.columns:
            continue
        ind_dir    = df[ind_col]            # +1 or -1
        model_dir  = df['direction'].map({'LONG':1,'SHORT':-1})
        # Flip PnL when indicator disagrees with model direction
        adj_pnl    = df[pnl] * ind_dir * model_dir
        tw         = (adj_pnl > 0).sum()
        tp_ind     = ((ind_dir == model_dir) & (df[f'outcome_{rrr}']=='TP')).sum()
        eff_wr_ind = tw / n
        clean_wr_i = tp_ind / n
        tot_r      = adj_pnl.sum()
        sh_ind     = adj_pnl.mean()/adj_pnl.std()*np.sqrt(252/5) if adj_pnl.std()>0 else 0
        print(f"  {ind_name:22s}  {clean_wr_i:>9.1%}  {eff_wr_ind:>8.1%}  "
              f"{tot_r:>+10.2f}%  {sh_ind:>7.2f}")

    # Collect for summary
    for rrr in RRR_LIST:
        if rrr not in pair_rrr:
            continue
        r = pair_rrr[rrr]
        all_summary.append({
            'pair'       : pair,
            'rrr'        : RRR_DISP[rrr],
            'n_trades'   : n,
            'period'     : f'{period_start} to {period_end}',
            'clean_wr'   : round(r['clean_wr']*100, 1),
            'eff_wr'     : round(r['eff_wr']*100, 1),
            'total_ret'  : round(r['total_ret'], 2),
            'profit_factor': round(r['pf'], 3),
            'sharpe'     : round(r['sharpe'], 3),
            'max_dd'     : round(r['mdd'], 2),
            'tp'         : r['tp'],
            'sl'         : r['sl'],
            'timeout'    : r['timeout'],
        })

# Grand summary table
print(f"\n\n{SEP}")
print(f"  GRAND SUMMARY — {N_TRADES} TRADES PER PAIR (Dec 2025 – Jun 2026)")
print(SEP)
print(f"\n  {'Pair':8s}  {'RRR':6s}  {'CleanWR':>8}  {'EffWR':>7}  "
      f"{'TotalRet':>10}  {'PF':>6}  {'Sharpe':>7}  {'MaxDD':>7}")
print(f"  {'─'*8}  {'─'*6}  {'─'*8}  {'─'*7}  "
      f"{'─'*10}  {'─'*6}  {'─'*7}  {'─'*7}")

for r in all_summary:
    print(f"  {r['pair']:8s}  {r['rrr']:6s}  {r['clean_wr']:>7.1f}%  "
          f"{r['eff_wr']:>7.1f}%  {r['total_ret']:>+10.2f}%  "
          f"{r['profit_factor']:>6.2f}  {r['sharpe']:>7.2f}  {r['max_dd']:>7.2f}%")

# Save
summ_df = pd.DataFrame(all_summary)
summ_df.to_csv(f'{OUT_DIR}/test_1000_trades.csv', index=False)
print(f"\n  Saved → {OUT_DIR}/test_1000_trades.csv")
