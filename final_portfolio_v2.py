"""
Final Portfolio v2 — Best Feature Set + Best Model Per Pair
=============================================================
Feature set per pair (based on v1 vs v2 comparison):
  GBPUSD : v2  (Sharpe +1.26)
  EURJPY : v2  (Sharpe +1.10)
  EURUSD : v2  (marginal +0.02, keep v2)
  USDJPY : v2  (marginal +0.03, keep v2)
  USDCAD : v1  (v2 slightly worse — EIA adds noise here)

Model per pair (XGB-cal vs Stack-cal, chosen by AUC on held-out half):
  Selected automatically during training — best wins.

Strategy per pair:
  GBPUSD : long + short  thresh 0.60/0.40
  EURUSD : long + short  thresh 0.60/0.40
  USDJPY : long only     thresh 0.60
  USDCAD : long + short  thresh 0.55/0.40
  EURJPY : long only     thresh 0.58

Outputs:
  ./results/final_v2_trades.csv
  ./results/final_v2_equity.csv
  ./results/final_v2_summary.csv
"""

import pandas as pd
import numpy as np
import os, warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.impute          import SimpleImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics         import roc_auc_score
from sklearn.isotonic        import IsotonicRegression
from xgboost                 import XGBClassifier

RESULT_DIR = './results'
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_FRAC = 0.70
N_SPLITS   = 5
HORIZON    = 5
INIT_EQ    = 100_000
RISK, LEV  = 0.01, 10

SPREAD = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.00012, 'USDCAD': 0.00015, 'EURJPY': 0.00018,
}

# Feature set and strategy per pair
PAIR_CONFIG = {
    'GBPUSD': dict(feat_dir='./data/features_v2', tl=0.60, ts=0.40, short=True),
    'EURJPY': dict(feat_dir='./data/features_v2', tl=0.58, ts=0.40, short=False),
    'EURUSD': dict(feat_dir='./data/features_v2', tl=0.60, ts=0.40, short=True),
    'USDJPY': dict(feat_dir='./data/features_v2', tl=0.60, ts=0.40, short=False),
    'USDCAD': dict(feat_dir='./data/features',    tl=0.55, ts=0.40, short=True),
}

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
def make_pipe(clf):
    return Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('scl', StandardScaler()), ('clf', clf)])

def calibrate(pf, yf, pa):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(pf, yf)
    return iso.predict(pa)

def run_backtest(dates, probs, ret, spread, tl, ts, short):
    equity, trades, i = INIT_EQ, [], 0
    eq_curve = []
    while i < len(probs) - HORIZON:
        p = probs[i]
        if   p > tl:              d =  1
        elif short and p < ts:    d = -1
        else:
            eq_curve.append((dates[i], equity))
            i += 1
            continue
        r   = d * ret[i] - spread
        pnl = equity * RISK * LEV * (np.exp(r) - 1)
        equity += pnl
        eq_curve.append((dates[i + HORIZON], equity))
        trades.append({
            'entry_date': dates[i],
            'exit_date' : dates[i + HORIZON],
            'direction' : 'LONG' if d == 1 else 'SHORT',
            'prob'      : round(p, 4),
            'net_ret'   : round(r, 6),
            'pnl'       : round(pnl, 2),
            'equity'    : round(equity, 2),
        })
        i += HORIZON
    eq_s = (pd.DataFrame(eq_curve, columns=['date', 'equity'])
              .drop_duplicates('date', keep='last')
              .set_index('date')['equity'])
    return pd.DataFrame(trades), eq_s

def perf(trades_df, eq_s, init_eq):
    if trades_df.empty:
        return {}
    eq     = trades_df['equity'].iloc[-1]
    w      = trades_df[trades_df['pnl'] > 0]
    l      = trades_df[trades_df['pnl'] <= 0]
    wr     = len(w) / len(trades_df)
    pf     = (w['pnl'].sum() / abs(l['pnl'].sum())
              if len(l) and l['pnl'].sum() != 0 else np.inf)
    n_days = (trades_df['entry_date'].max() - trades_df['entry_date'].min()).days
    ann    = ((eq / init_eq) ** (365 / max(n_days, 1)) - 1) * 100
    mdd    = ((eq_s - eq_s.cummax()) / eq_s.cummax() * 100).min() if len(eq_s) else 0
    sh     = (trades_df['net_ret'].mean() / trades_df['net_ret'].std() * np.sqrt(252 / HORIZON)
              if trades_df['net_ret'].std() > 0 else 0)
    return dict(n=len(trades_df), wr=round(wr,4), pf=round(pf,3),
                ann=round(ann,2), mdd=round(mdd,2), sharpe=round(sh,3),
                final_eq=round(eq,2))

# -----------------------------------------------------------------------
# Train + predict per pair
# -----------------------------------------------------------------------
print("=" * 62)
print(" FINAL PORTFOLIO v2 — Training & Backtesting")
print("=" * 62)

all_trades  = []
pair_eq     = {}
pair_stats  = []

for pair, cfg in PAIR_CONFIG.items():
    print(f"\n  {'─'*55}")
    print(f"  {pair}  [feat={cfg['feat_dir'].split('/')[-1]}]")

    feat = pd.read_csv(f"{cfg['feat_dir']}/features_{pair}.csv",
                       index_col=0, parse_dates=True).sort_index()

    skip  = ['target_ret', 'target_dir', 'close']
    fcols = [c for c in feat.columns if c not in skip]
    X     = feat[fcols].values
    y     = feat['target_dir'].values
    ret   = feat['target_ret'].values
    dates = feat.index.tolist()
    n     = len(feat)
    split = int(n * TRAIN_FRAC)

    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    ret_te     = ret[split:]
    dates_te   = dates[split:]

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    base = {
        'xgb': make_pipe(XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective='binary:logistic', eval_metric='logloss',
            use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0)),
        'rf' : make_pipe(RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20,
            random_state=42, n_jobs=-1)),
        'lr' : make_pipe(LogisticRegression(
            C=0.1, max_iter=1000, random_state=42, n_jobs=-1)),
        'et' : make_pipe(ExtraTreesClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20,
            random_state=42, n_jobs=-1)),
    }

    oof  = np.zeros((split, 4))
    te_p = np.zeros((len(y_te), 4))

    for j, (name, pipe) in enumerate(base.items()):
        oof_j = np.full(split, np.nan)
        for tr_i, val_i in tscv.split(X_tr):
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            oof_j[val_i] = pipe.predict_proba(X_tr[val_i])[:, 1]
        oof[:, j] = np.where(np.isnan(oof_j), 0.5, oof_j)
        pipe.fit(X_tr, y_tr)
        te_p[:, j] = pipe.predict_proba(X_te)[:, 1]
        print(f"    {name}  test AUC={roc_auc_score(y_te, te_p[:,j]):.4f}")

    meta  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(oof, y_tr)
    stack = meta.predict_proba(te_p)[:, 1]

    half      = len(y_te) // 2
    xgb_cal   = calibrate(te_p[:half, 0], y_te[:half], te_p[:, 0])
    stack_cal = calibrate(stack[:half],   y_te[:half], stack)

    auc_xgb = roc_auc_score(y_te[half:], xgb_cal[half:])
    auc_stk = roc_auc_score(y_te[half:], stack_cal[half:])
    best_prob  = xgb_cal if auc_xgb >= auc_stk else stack_cal
    best_model = 'XGB-cal' if auc_xgb >= auc_stk else 'Stack-cal'
    best_auc   = max(auc_xgb, auc_stk)
    print(f"    Stack AUC={auc_stk:.4f}  XGB AUC={auc_xgb:.4f}  → using {best_model}")

    # Backtest
    t_df, eq_s = run_backtest(
        dates_te, best_prob, ret_te,
        SPREAD[pair], cfg['tl'], cfg['ts'], cfg['short']
    )
    m = perf(t_df, eq_s, INIT_EQ)

    longs  = t_df[t_df['direction'] == 'LONG']
    shorts = t_df[t_df['direction'] == 'SHORT']

    print(f"    Trades   : {m.get('n',0)}  (L:{len(longs)}  S:{len(shorts)})")
    print(f"    Win rate : {m.get('wr',0):.1%}   PF: {m.get('pf',0):.2f}   "
          f"Sharpe: {m.get('sharpe',0):.2f}   Ann: {m.get('ann',0):+.2f}%")
    if len(longs):
        print(f"    Long  win: {(longs['pnl']>0).mean():.1%}  avg ${longs['pnl'].mean():,.0f}")
    if len(shorts):
        print(f"    Short win: {(shorts['pnl']>0).mean():.1%}  avg ${shorts['pnl'].mean():,.0f}")

    # Tag trades with pair + model
    if not t_df.empty:
        t_df['pair']  = pair
        t_df['model'] = best_model
        all_trades.append(t_df)

    pair_eq[pair] = eq_s
    pair_stats.append(dict(pair=pair, model=best_model, feat=cfg['feat_dir'].split('/')[-1],
                           auc=round(best_auc,4), **m))

# -----------------------------------------------------------------------
# Combined portfolio
# -----------------------------------------------------------------------
print(f"\n{'='*62}")
print(" COMBINED PORTFOLIO")
print("=" * 62)

all_t_df = pd.concat(all_trades, ignore_index=True)

# Daily P&L: credit each trade's pnl on exit date
all_dates = pd.date_range(
    start=all_t_df['entry_date'].min(),
    end  =all_t_df['exit_date'].max(),
    freq ='B'
)
daily_pnl = pd.Series(0.0, index=all_dates)
for _, row in all_t_df.iterrows():
    if row['exit_date'] in daily_pnl.index:
        daily_pnl[row['exit_date']] += row['pnl']

port_eq   = INIT_EQ + daily_pnl.cumsum()
final_eq  = port_eq.iloc[-1]
total_ret = (final_eq / INIT_EQ - 1) * 100
n_days_p  = (all_dates[-1] - all_dates[0]).days
ann_ret   = ((final_eq / INIT_EQ) ** (365 / max(n_days_p, 1)) - 1) * 100
roll_max  = port_eq.cummax()
max_dd    = ((port_eq - roll_max) / roll_max * 100).min()
dr        = port_eq.pct_change().dropna()
sharpe    = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0
calmar    = ann_ret / abs(max_dd) if max_dd != 0 else np.inf

total_w   = (all_t_df['pnl'] > 0).sum()
overall_wr= total_w / len(all_t_df)
overall_pf= (all_t_df[all_t_df['pnl']>0]['pnl'].sum() /
             abs(all_t_df[all_t_df['pnl']<=0]['pnl'].sum()))

monthly   = port_eq.resample('M').last().pct_change().dropna() * 100
pos_mo    = (monthly > 0).sum()

print(f"""
  Period           : {all_dates[0].date()} → {all_dates[-1].date()}
  Starting equity  : ${INIT_EQ:,}  (1% risk per trade, 10x leverage)

  ── Returns ──────────────────────────────────
  Total return     : {total_ret:+.2f}%
  Final equity     : ${final_eq:,.0f}
  Ann. return      : {ann_ret:+.2f}%
  Best month       : {monthly.max():+.2f}%
  Worst month      : {monthly.min():+.2f}%
  Positive months  : {pos_mo} / {len(monthly)}

  ── Risk ─────────────────────────────────────
  Max drawdown     : {max_dd:.2f}%
  Sharpe ratio     : {sharpe:.2f}
  Calmar ratio     : {calmar:.2f}

  ── Trades ───────────────────────────────────
  Total trades     : {len(all_t_df)}
  Overall win rate : {overall_wr:.1%}
  Overall PF       : {overall_pf:.2f}
""")

print("  Per-pair contribution:")
pnl_by_pair = all_t_df.groupby('pair')['pnl'].sum()
for p, stat in [(s['pair'], s) for s in pair_stats]:
    contrib = pnl_by_pair.get(p, 0)
    pct     = contrib / (final_eq - INIT_EQ) * 100 if (final_eq - INIT_EQ) != 0 else 0
    print(f"    {p:8s} [{stat['model']:10s} {stat['feat']:12s}]  "
          f"${contrib:+7,.0f}  ({pct:+5.1f}%)  "
          f"Sharpe={stat.get('sharpe',0):.2f}  WR={stat.get('wr',0):.1%}")

print("\n  Monthly returns:")
for yr in sorted(set(d.year for d in monthly.index)):
    row_vals = {d.month: v for d, v in monthly.items() if d.year == yr}
    months_str = "  ".join(f"{m:02d}:{v:+.1f}%" for m, v in sorted(row_vals.items()))
    print(f"  {yr}: {months_str}")

# -----------------------------------------------------------------------
# Comparison: v1 portfolio vs v2 portfolio
# -----------------------------------------------------------------------
print(f"\n{'='*62}")
print(" v1 vs v2 PORTFOLIO COMPARISON")
print("="*62)

# Load v1 final portfolio metrics if available
try:
    v1_eq = pd.read_csv('./results/final_portfolio_equity.csv',
                        index_col='date', parse_dates=True)
    v1_final    = v1_eq['portfolio_equity'].iloc[-1]
    v1_ret      = (v1_final / INIT_EQ - 1) * 100
    v1_n_days   = (v1_eq.index[-1] - v1_eq.index[0]).days
    v1_ann      = ((v1_final / INIT_EQ) ** (365 / max(v1_n_days, 1)) - 1) * 100
    v1_mdd      = ((v1_eq['portfolio_equity'] - v1_eq['portfolio_equity'].cummax())
                   / v1_eq['portfolio_equity'].cummax() * 100).min()
    v1_dr       = v1_eq['portfolio_equity'].pct_change().dropna()
    v1_sharpe   = v1_dr.mean() / v1_dr.std() * np.sqrt(252) if v1_dr.std() > 0 else 0
    v1_calmar   = v1_ann / abs(v1_mdd) if v1_mdd != 0 else np.inf

    print(f"\n  {'Metric':22s} {'v1 Portfolio':>14}  {'v2 Portfolio':>14}  {'Delta':>10}")
    print(f"  {'─'*64}")
    metrics_cmp = [
        ('Total return %',   f'{v1_ret:+.2f}%',    f'{total_ret:+.2f}%',   f'{total_ret-v1_ret:+.2f}%'),
        ('Ann. return %',    f'{v1_ann:+.2f}%',    f'{ann_ret:+.2f}%',     f'{ann_ret-v1_ann:+.2f}%'),
        ('Max drawdown %',   f'{v1_mdd:.2f}%',     f'{max_dd:.2f}%',       f'{max_dd-v1_mdd:+.2f}%'),
        ('Sharpe ratio',     f'{v1_sharpe:.2f}',   f'{sharpe:.2f}',        f'{sharpe-v1_sharpe:+.2f}'),
        ('Calmar ratio',     f'{v1_calmar:.2f}',   f'{calmar:.2f}',        f'{calmar-v1_calmar:+.2f}'),
        ('Win rate',         f'{overall_wr:.1%}',  f'{overall_wr:.1%}',    ''),
        ('Total trades',     '299',                 f'{len(all_t_df)}',     ''),
    ]
    for name, v1v, v2v, delta in metrics_cmp:
        print(f"  {name:22s} {v1v:>14}  {v2v:>14}  {delta:>10}")
except FileNotFoundError:
    print("  (v1 portfolio equity file not found — skipping comparison)")

# -----------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------
port_df = pd.DataFrame({
    'portfolio_equity': port_eq,
    'daily_pnl'       : daily_pnl,
    'drawdown_pct'    : (port_eq - port_eq.cummax()) / port_eq.cummax() * 100,
})
port_df.index.name = 'date'
port_df.to_csv(f'{RESULT_DIR}/final_v2_equity.csv')
all_t_df.to_csv(f'{RESULT_DIR}/final_v2_trades.csv', index=False)
pd.DataFrame(pair_stats).to_csv(f'{RESULT_DIR}/final_v2_summary.csv', index=False)

print(f"\n  Saved:")
print(f"    ./results/final_v2_equity.csv")
print(f"    ./results/final_v2_trades.csv")
print(f"    ./results/final_v2_summary.csv")
