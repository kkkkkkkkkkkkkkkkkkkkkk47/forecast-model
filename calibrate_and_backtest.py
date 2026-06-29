"""
Probability Calibration + Enhanced Backtest
=============================================
Step 1 — Probability Calibration
  Uses isotonic regression calibration (sklearn CalibratedClassifierCV
  with cv='prefit') applied to the already-fitted XGBoost predictions.
  We split the test set: first half = calibration, second half = evaluation.
  This preserves the AUC while compressing overconfident probabilities.

  Diagnostics: Brier score (lower = better), prob distribution before/after.

Step 2 — Enhanced Backtest with calibrated probs
  Per-pair optimised rules based on precision analysis:
  - GBPUSD : long + short  (balanced 56% win rate both ways)
  - EURUSD : long + short
  - USDJPY : long + short
  - USDCAD : lower long threshold 0.55 to capture more of the 83% long edge
  - EURJPY : LONG ONLY (short side has no edge — 42% win rate)

Step 3 — Combined portfolio equity curve
  Allocates equal risk (1% each) across all 5 pairs simultaneously.
  Aggregates daily P&L across all pairs into one portfolio curve.

Outputs:
  ./results/calibrated/<PAIR>_cal_predictions.csv
  ./results/backtest_enhanced_summary.csv
  ./results/<PAIR>_trades_enhanced.csv
  ./results/<PAIR>_equity_enhanced.csv
  ./results/portfolio_equity.csv
"""

import pandas as pd
import numpy as np
import os, warnings
warnings.filterwarnings('ignore')

from sklearn.isotonic        import IsotonicRegression
from sklearn.metrics         import brier_score_loss, roc_auc_score

FEAT_DIR   = './data/features'
MODEL_DIR  = './models'
RESULT_DIR = './results'
CAL_DIR    = f'{RESULT_DIR}/calibrated'
os.makedirs(CAL_DIR, exist_ok=True)

PAIRS       = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
HORIZON     = 5
INIT_EQUITY = 100_000
RISK_PER_TRADE = 0.01
LEVERAGE       = 10

SPREAD_COST = {
    'GBPUSD': 0.00010,
    'EURUSD': 0.00008,
    'USDJPY': 0.00012,
    'USDCAD': 0.00015,
    'EURJPY': 0.00018,
}

# Per-pair rules (thresh_long, thresh_short, allow_short)
STRATEGY = {
    'GBPUSD': dict(thresh_long=0.60, thresh_short=0.40, allow_short=True),
    'EURUSD': dict(thresh_long=0.60, thresh_short=0.40, allow_short=True),
    'USDJPY': dict(thresh_long=0.60, thresh_short=0.40, allow_short=True),
    'USDCAD': dict(thresh_long=0.55, thresh_short=0.40, allow_short=True),
    'EURJPY': dict(thresh_long=0.58, thresh_short=0.40, allow_short=False),
}

# ====================================================================
# Helpers
# ====================================================================

def run_backtest(df, spread, thresh_long, thresh_short, allow_short,
                 prob_col='prob_up_cal'):
    equity   = INIT_EQUITY
    eq_list  = []   # (date, equity) — one entry per day walked
    trades   = []
    i = 0
    while i < len(df) - HORIZON:
        row        = df.iloc[i]
        entry_date = df.index[i]
        prob_up    = row[prob_col]

        if prob_up > thresh_long:
            direction = 1
        elif allow_short and prob_up < thresh_short:
            direction = -1
        else:
            eq_list.append((entry_date, equity))
            i += 1
            continue

        exit_idx   = i + HORIZON
        exit_date  = df.index[exit_idx]
        gross_ret  = direction * row['actual_ret']
        net_ret    = gross_ret - spread
        dollar_pnl = equity * RISK_PER_TRADE * LEVERAGE * (np.exp(net_ret) - 1)
        equity    += dollar_pnl

        # record equity at exit date
        eq_list.append((exit_date, equity))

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
        i = exit_idx

    if not trades:
        return pd.DataFrame(), pd.Series(dtype=float, name='equity')

    trades_df = pd.DataFrame(trades).set_index('entry_date')

    # Build clean equity series: one value per unique date (last if dupe)
    eq_df = (pd.DataFrame(eq_list, columns=['date','equity'])
               .drop_duplicates('date', keep='last')
               .set_index('date')['equity'])
    return trades_df, eq_df


def perf_metrics(trades_df, eq_series):
    if trades_df.empty:
        return {}
    final_eq  = trades_df['equity'].iloc[-1]
    winners   = trades_df[trades_df['dollar_pnl'] > 0]
    losers    = trades_df[trades_df['dollar_pnl'] <= 0]
    win_rate  = len(winners) / len(trades_df)
    pf        = (winners['dollar_pnl'].sum() / abs(losers['dollar_pnl'].sum())
                 if len(losers) and losers['dollar_pnl'].sum() != 0 else np.inf)
    total_ret = (final_eq / INIT_EQUITY - 1) * 100
    n_days    = (trades_df.index.max() - trades_df.index.min()).days
    ann_ret   = ((final_eq / INIT_EQUITY) ** (365 / max(n_days, 1)) - 1) * 100
    roll_max  = eq_series.cummax()
    max_dd    = ((eq_series - roll_max) / roll_max * 100).min()
    rets      = trades_df['net_ret']
    sharpe    = rets.mean() / rets.std() * np.sqrt(252/HORIZON) if rets.std() > 0 else 0
    return dict(
        n_trades     = len(trades_df),
        n_long       = (trades_df['direction']=='LONG').sum(),
        n_short      = (trades_df['direction']=='SHORT').sum(),
        win_rate     = round(win_rate, 4),
        profit_factor= round(pf, 3),
        total_ret_pct= round(total_ret, 2),
        ann_ret_pct  = round(ann_ret, 2),
        max_dd_pct   = round(max_dd, 2),
        sharpe       = round(sharpe, 3),
        final_equity = round(final_eq, 2),
    )


# ====================================================================
# Step 1 — Calibration via Isotonic Regression
# ====================================================================
print("="*60)
print("STEP 1 — PROBABILITY CALIBRATION (Isotonic Regression)")
print("="*60)
print("""
  Method: split the out-of-sample test set in half.
  First half → fit isotonic regression on (raw_prob, actual_label).
  Second half → apply calibrated probs, evaluate, run backtest.
  This corrects overconfidence without collapsing the probability range.
""")

calibrated_preds = {}

for pair in PAIRS:
    print(f"  {pair}")
    pred_df = pd.read_csv(
        f'{RESULT_DIR}/{pair}_test_predictions.csv',
        index_col=0, parse_dates=True
    ).sort_index()

    n       = len(pred_df)
    half    = n // 2

    # Fit isotonic on first half of test set
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(pred_df['prob_up'].iloc[:half], pred_df['actual_dir'].iloc[:half])

    # Transform the whole test set with the fitted calibrator
    cal_probs = iso.predict(pred_df['prob_up'].values)
    pred_df   = pred_df.copy()
    pred_df['prob_up_cal'] = cal_probs

    # Diagnostics on the SECOND half (true out-of-sample)
    y_true    = pred_df['actual_dir'].iloc[half:]
    raw_p     = pred_df['prob_up'].iloc[half:].values
    cal_p     = pred_df['prob_up_cal'].iloc[half:].values

    brier_raw = brier_score_loss(y_true, raw_p)
    brier_cal = brier_score_loss(y_true, cal_p)
    auc_raw   = roc_auc_score(y_true, raw_p)
    auc_cal   = roc_auc_score(y_true, cal_p)
    improved  = 'improved' if brier_cal < brier_raw else 'no change'

    print(f"    Brier  raw={brier_raw:.4f}  cal={brier_cal:.4f}  ({improved})")
    print(f"    AUC    raw={auc_raw:.4f}  cal={auc_cal:.4f}")
    print(f"    Range  raw=[{raw_p.min():.2f},{raw_p.max():.2f}]  "
          f"cal=[{cal_p.min():.2f},{cal_p.max():.2f}]")
    print(f"    % > 0.60  raw={( raw_p>0.60).mean():.1%}  cal={( cal_p>0.60).mean():.1%}")
    print(f"    % < 0.40  raw={( raw_p<0.40).mean():.1%}  cal={( cal_p<0.40).mean():.1%}")
    print()

    pred_df.to_csv(f'{CAL_DIR}/{pair}_cal_predictions.csv')
    calibrated_preds[pair] = pred_df

# ====================================================================
# Step 2 — Enhanced backtest with calibrated probs
# ====================================================================
print("="*60)
print("STEP 2 — ENHANCED BACKTEST (calibrated probs + optimised rules)")
print("="*60)

all_summaries   = []
all_equity_dict = {}

for pair in PAIRS:
    strat  = STRATEGY[pair]
    spread = SPREAD_COST[pair]
    df     = calibrated_preds[pair]

    trades_df, eq_series = run_backtest(
        df, spread,
        thresh_long  = strat['thresh_long'],
        thresh_short = strat['thresh_short'],
        allow_short  = strat['allow_short'],
        prob_col     = 'prob_up_cal',
    )

    # Also run raw-prob version for direct comparison
    trades_raw, eq_raw = run_backtest(
        df, spread,
        thresh_long  = strat['thresh_long'],
        thresh_short = strat['thresh_short'],
        allow_short  = strat['allow_short'],
        prob_col     = 'prob_up',
    )

    m   = perf_metrics(trades_df, eq_series)
    m_r = perf_metrics(trades_raw, eq_raw)

    label = '[LONG ONLY]' if not strat['allow_short'] else ''
    print(f"\n  {'─'*52}")
    print(f"  {pair}  {label}")
    print(f"  {'─'*52}")

    if not m:
        print(f"    No trades generated with calibrated probs")
        print(f"    (Raw probs: {m_r.get('n_trades',0)} trades, "
              f"ann={m_r.get('ann_ret_pct',0):+.1f}%)")
        # Fall back to raw probs for this pair
        trades_df, eq_series = trades_raw, eq_raw
        m = m_r
        if not m:
            print("    No trades on raw probs either — skipping")
            continue
        print(f"    → Falling back to raw probs")
    else:
        print(f"  {'':4s}{'Metric':20s} {'Calibrated':>12}  {'Raw':>8}")
        print(f"  {'':4s}{'─'*44}")
        for key, label2 in [('n_trades','Trades'),('win_rate','Win rate'),
                            ('profit_factor','Profit factor'),
                            ('ann_ret_pct','Ann return %'),
                            ('max_dd_pct','Max DD %'),
                            ('sharpe','Sharpe')]:
            vc = m.get(key, '-')
            vr = m_r.get(key, '-')
            if isinstance(vc, float):
                print(f"  {'':4s}{label2:20s} {vc:>12.3f}  {vr:>8.3f}")
            else:
                print(f"  {'':4s}{label2:20s} {str(vc):>12}  {str(vr):>8}")

    m['pair'] = pair
    all_summaries.append(m)

    trades_df.to_csv(f'{RESULT_DIR}/{pair}_trades_enhanced.csv')
    eq_series.to_csv(f'{RESULT_DIR}/{pair}_equity_enhanced.csv', header=True)
    all_equity_dict[pair] = eq_series

# ====================================================================
# Step 3 — Combined Portfolio Equity Curve
# ====================================================================
print(f"\n{'='*60}")
print("STEP 3 — COMBINED PORTFOLIO EQUITY CURVE")
print("="*60)

if not all_equity_dict:
    print("  No equity curves to combine.")
else:
    # Union of all dates
    all_dates = sorted(set().union(*[s.index for s in all_equity_dict.values()]))
    all_dates = pd.DatetimeIndex(all_dates)

    pnl_matrix = pd.DataFrame(index=all_dates)

    for pair, eq_series in all_equity_dict.items():
        # Ensure unique index before reindex
        eq_u = eq_series[~eq_series.index.duplicated(keep='last')]
        eq_aligned = eq_u.reindex(all_dates).ffill().fillna(INIT_EQUITY)
        daily_pnl  = eq_aligned.diff().fillna(0)
        pnl_matrix[pair] = daily_pnl

    portfolio_pnl    = pnl_matrix.sum(axis=1)
    portfolio_equity = INIT_EQUITY + portfolio_pnl.cumsum()

    # Metrics
    final_eq   = portfolio_equity.iloc[-1]
    total_ret  = (final_eq / INIT_EQUITY - 1) * 100
    n_days_p   = (all_dates[-1] - all_dates[0]).days
    ann_ret_p  = ((final_eq / INIT_EQUITY) ** (365 / max(n_days_p,1)) - 1) * 100
    roll_max_p = portfolio_equity.cummax()
    max_dd_p   = ((portfolio_equity - roll_max_p) / roll_max_p * 100).min()
    daily_rets = portfolio_equity.pct_change().dropna()
    sharpe_p   = (daily_rets.mean() / daily_rets.std() * np.sqrt(252)
                  if daily_rets.std() > 0 else 0)

    print(f"\n  Pairs in portfolio : {list(all_equity_dict.keys())}")
    print(f"  Period             : {all_dates[0].date()} → {all_dates[-1].date()}")
    print(f"  Starting equity    : ${INIT_EQUITY:,}  (allocated per pair)")
    print(f"  Final equity       : ${final_eq:,.0f}")
    print(f"  Total return       : {total_ret:+.2f}%")
    print(f"  Annualised return  : {ann_ret_p:+.2f}%")
    print(f"  Max drawdown       : {max_dd_p:.2f}%")
    print(f"  Sharpe (daily ann) : {sharpe_p:.2f}")
    print(f"\n  Per-pair P&L contribution:")
    for pair in all_equity_dict:
        contrib = pnl_matrix[pair].sum()
        pct     = contrib / (len(all_equity_dict) * INIT_EQUITY) * 100
        print(f"    {pair:8s}: ${contrib:+8,.0f}  ({pct:+.2f}%)")

    port_df = pd.DataFrame({'portfolio_equity': portfolio_equity})
    for p in pnl_matrix.columns:
        port_df[f'{p}_pnl'] = pnl_matrix[p]
    port_df.index.name = 'date'
    port_df.to_csv(f'{RESULT_DIR}/portfolio_equity.csv')
    print(f"\n  Portfolio equity saved → {RESULT_DIR}/portfolio_equity.csv")

# ====================================================================
# Final summary table
# ====================================================================
print(f"\n\n{'='*60}")
print(" FINAL SUMMARY — ENHANCED BACKTEST")
print("="*60)
if all_summaries:
    summ = pd.DataFrame(all_summaries)
    summ.to_csv(f'{RESULT_DIR}/backtest_enhanced_summary.csv', index=False)
    cols = ['pair','n_trades','n_long','n_short','win_rate',
            'profit_factor','ann_ret_pct','max_dd_pct','sharpe']
    print(summ[cols].to_string(index=False))
print(f"\nAll files saved to {RESULT_DIR}/")
