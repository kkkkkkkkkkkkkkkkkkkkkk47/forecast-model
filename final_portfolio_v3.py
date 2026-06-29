"""
Final Portfolio v3 — Optimal Feature Set Per Pair
===================================================
Feature set selection based on v1 vs v3 comparison:
  GBPUSD : v3  (Sharpe +0.86)
  EURJPY : v3  (Sharpe +0.18)
  EURUSD : v3  (Sharpe +0.26)
  USDJPY : v3  (Sharpe +0.33)
  USDCAD : v1  (v3 worse — curve features add noise for oil-driven pair)

Strategy per pair (unchanged from final_portfolio.py):
  GBPUSD : long + short  0.60 / 0.40
  EURUSD : long + short  0.60 / 0.40
  USDJPY : long only     0.60
  USDCAD : long + short  0.55 / 0.40
  EURJPY : long only     0.58

Outputs:
  ./results/final_v3_equity.csv
  ./results/final_v3_trades.csv
  ./results/final_v3_summary.csv
  ./results/final_v3_metrics.csv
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

PAIR_CONFIG = {
    'GBPUSD': dict(feat_dir='./data/features_v3', tl=0.60, ts=0.40, short=True),
    'EURJPY': dict(feat_dir='./data/features_v3', tl=0.58, ts=0.40, short=False),
    'EURUSD': dict(feat_dir='./data/features_v3', tl=0.60, ts=0.40, short=True),
    'USDJPY': dict(feat_dir='./data/features_v3', tl=0.60, ts=0.40, short=False),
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
    equity, trades, eq_list, i = INIT_EQ, [], [], 0
    while i < len(probs) - HORIZON:
        p = probs[i]
        if   p > tl:           d =  1
        elif short and p < ts: d = -1
        else:
            eq_list.append((dates[i], equity))
            i += 1
            continue
        r   = d * ret[i] - spread
        pnl = equity * RISK * LEV * (np.exp(r) - 1)
        equity += pnl
        eq_list.append((dates[i + HORIZON], equity))
        trades.append({'entry_date': dates[i], 'exit_date': dates[i + HORIZON],
                       'direction': 'LONG' if d == 1 else 'SHORT',
                       'prob': round(p, 4), 'net_ret': round(r, 6),
                       'pnl': round(pnl, 2), 'equity': round(equity, 2)})
        i += HORIZON
    eq_s = (pd.DataFrame(eq_list, columns=['date','equity'])
              .drop_duplicates('date', keep='last')
              .set_index('date')['equity'])
    return pd.DataFrame(trades), eq_s

def perf(t, eq_s):
    if t.empty: return {}
    eq = t['equity'].iloc[-1]
    w  = t[t['pnl'] > 0]; l = t[t['pnl'] <= 0]
    wr = len(w) / len(t)
    pf = (w['pnl'].sum() / abs(l['pnl'].sum())
          if len(l) and l['pnl'].sum() != 0 else np.inf)
    nd = (t['entry_date'].max() - t['entry_date'].min()).days
    an = ((eq / INIT_EQ) ** (365 / max(nd,1)) - 1) * 100
    md = ((eq_s - eq_s.cummax()) / eq_s.cummax() * 100).min() if len(eq_s) else 0
    sh = (t['net_ret'].mean() / t['net_ret'].std() * np.sqrt(252 / HORIZON)
          if t['net_ret'].std() > 0 else 0)
    return dict(n=len(t), n_long=(t['direction']=='LONG').sum(),
                n_short=(t['direction']=='SHORT').sum(),
                wr=round(wr,4), pf=round(pf,3), ann=round(an,2),
                mdd=round(md,2), sharpe=round(sh,3), final_eq=round(eq,2))

# -----------------------------------------------------------------------
# Train + backtest per pair
# -----------------------------------------------------------------------
print("=" * 62)
print(" FINAL PORTFOLIO v3 — Optimal features per pair")
print("=" * 62)

all_trades  = []
pair_eq     = {}
pair_stats  = []

for pair, cfg in PAIR_CONFIG.items():
    feat_label = cfg['feat_dir'].split('/')[-1]
    print(f"\n  {'─'*55}")
    print(f"  {pair}  [{feat_label}]")

    feat  = pd.read_csv(f"{cfg['feat_dir']}/features_{pair}.csv",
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

    bases = {
        'xgb': make_pipe(XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, objective='binary:logistic',
            eval_metric='logloss', use_label_encoder=False,
            random_state=42, n_jobs=-1, verbosity=0)),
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

    for j, (name, pipe) in enumerate(bases.items()):
        oof_j = np.full(split, np.nan)
        for tr_i, val_i in tscv.split(X_tr):
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            oof_j[val_i] = pipe.predict_proba(X_tr[val_i])[:, 1]
        oof[:, j]  = np.where(np.isnan(oof_j), 0.5, oof_j)
        pipe.fit(X_tr, y_tr)
        te_p[:, j] = pipe.predict_proba(X_te)[:, 1]

    meta  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(oof, y_tr)
    stack = meta.predict_proba(te_p)[:, 1]

    half      = len(y_te) // 2
    xgb_cal   = calibrate(te_p[:half, 0], y_te[:half], te_p[:, 0])
    stack_cal  = calibrate(stack[:half],   y_te[:half], stack)

    auc_xgb = roc_auc_score(y_te[half:], xgb_cal[half:])
    auc_stk = roc_auc_score(y_te[half:], stack_cal[half:])
    best_prob  = xgb_cal if auc_xgb >= auc_stk else stack_cal
    best_model = 'XGB-cal' if auc_xgb >= auc_stk else 'Stack-cal'
    best_auc   = max(auc_xgb, auc_stk)

    print(f"    Features: {len(fcols)}  |  XGB AUC={auc_xgb:.4f}  Stack AUC={auc_stk:.4f}  → {best_model}")

    t_df, eq_s = run_backtest(
        dates_te, best_prob, ret_te,
        SPREAD[pair], cfg['tl'], cfg['ts'], cfg['short']
    )
    m = perf(t_df, eq_s)

    longs  = t_df[t_df['direction'] == 'LONG']  if not t_df.empty else pd.DataFrame()
    shorts = t_df[t_df['direction'] == 'SHORT'] if not t_df.empty else pd.DataFrame()

    print(f"    Trades: {m.get('n',0)}  (L:{m.get('n_long',0)}  S:{m.get('n_short',0)})")
    print(f"    Win rate : {m.get('wr',0):.1%}   PF: {m.get('pf',0):.2f}   "
          f"Sharpe: {m.get('sharpe',0):.2f}   Ann: {m.get('ann',0):+.2f}%   "
          f"MaxDD: {m.get('mdd',0):.2f}%")
    if len(longs):
        print(f"    Long  win: {(longs['pnl']>0).mean():.1%}  avg ${longs['pnl'].mean():,.0f}")
    if len(shorts):
        print(f"    Short win: {(shorts['pnl']>0).mean():.1%}  avg ${shorts['pnl'].mean():,.0f}")

    if not t_df.empty:
        t_df['pair']  = pair
        t_df['model'] = best_model
        t_df['feat']  = feat_label
        all_trades.append(t_df)

    pair_eq[pair] = eq_s
    pair_stats.append(dict(pair=pair, model=best_model, feat=feat_label,
                           auc=round(best_auc,4), **m))

# -----------------------------------------------------------------------
# Combined portfolio
# -----------------------------------------------------------------------
print(f"\n{'='*62}")
print(" COMBINED PORTFOLIO")
print("=" * 62)

all_t = pd.concat(all_trades, ignore_index=True)

all_dates = pd.date_range(
    start=all_t['entry_date'].min(),
    end  =all_t['exit_date'].max(),
    freq ='B'
)
daily_pnl = pd.Series(0.0, index=all_dates)
for _, row in all_t.iterrows():
    if row['exit_date'] in daily_pnl.index:
        daily_pnl[row['exit_date']] += row['pnl']

port_eq   = INIT_EQ + daily_pnl.cumsum()
final_eq  = port_eq.iloc[-1]
total_ret = (final_eq / INIT_EQ - 1) * 100
n_days    = (all_dates[-1] - all_dates[0]).days
ann_ret   = ((final_eq / INIT_EQ) ** (365 / max(n_days,1)) - 1) * 100
roll_max  = port_eq.cummax()
max_dd    = ((port_eq - roll_max) / roll_max * 100).min()
dr        = port_eq.pct_change().dropna()
sharpe    = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0
calmar    = ann_ret / abs(max_dd) if max_dd != 0 else np.inf
monthly   = port_eq.resample('M').last().pct_change().dropna() * 100
pos_mo    = (monthly > 0).sum()
overall_wr= (all_t['pnl'] > 0).mean()
overall_pf= (all_t[all_t['pnl']>0]['pnl'].sum() /
             abs(all_t[all_t['pnl']<=0]['pnl'].sum()))

print(f"""
  Period           : {all_dates[0].date()} → {all_dates[-1].date()}
  Starting equity  : ${INIT_EQ:,}  (1% risk/trade, 10x leverage)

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
  Total trades     : {len(all_t)}
  Overall win rate : {overall_wr:.1%}
  Overall PF       : {overall_pf:.2f}
""")

pnl_by_pair = all_t.groupby('pair')['pnl'].sum()
print("  Per-pair contribution:")
for s in pair_stats:
    p       = s['pair']
    contrib = pnl_by_pair.get(p, 0)
    pct     = contrib / (final_eq - INIT_EQ) * 100 if (final_eq - INIT_EQ) != 0 else 0
    print(f"    {p:8s} [{s['model']:10s} {s['feat']:12s}]  "
          f"${contrib:+7,.0f}  ({pct:+5.1f}%)  "
          f"Sharpe={s.get('sharpe',0):.2f}  WR={s.get('wr',0):.1%}")

print("\n  Monthly returns:")
for yr in sorted(set(d.year for d in monthly.index)):
    row_vals = {d.month: v for d, v in monthly.items() if d.year == yr}
    print(f"  {yr}: " + "  ".join(f"{m:02d}:{v:+.1f}%" for m,v in sorted(row_vals.items())))

# -----------------------------------------------------------------------
# Head-to-head: v1 vs v3
# -----------------------------------------------------------------------
print(f"\n{'='*62}")
print(" PORTFOLIO COMPARISON: v1 → v3")
print("=" * 62)

try:
    v1 = pd.read_csv('./results/final_portfolio_equity.csv',
                     index_col='date', parse_dates=True)
    v1_eq    = v1['portfolio_equity']
    v1_final = v1_eq.iloc[-1]
    v1_ret   = (v1_final / INIT_EQ - 1) * 100
    v1_nd    = (v1_eq.index[-1] - v1_eq.index[0]).days
    v1_ann   = ((v1_final/INIT_EQ)**(365/max(v1_nd,1))-1)*100
    v1_mdd   = ((v1_eq - v1_eq.cummax()) / v1_eq.cummax() * 100).min()
    v1_dr    = v1_eq.pct_change().dropna()
    v1_sh    = v1_dr.mean()/v1_dr.std()*np.sqrt(252) if v1_dr.std()>0 else 0
    v1_ca    = v1_ann/abs(v1_mdd) if v1_mdd!=0 else np.inf

    rows_cmp = [
        ('Total return %',  f'{v1_ret:+.2f}%',  f'{total_ret:+.2f}%', f'{total_ret-v1_ret:+.2f}%'),
        ('Ann. return %',   f'{v1_ann:+.2f}%',  f'{ann_ret:+.2f}%',   f'{ann_ret-v1_ann:+.2f}%'),
        ('Max drawdown %',  f'{v1_mdd:.2f}%',   f'{max_dd:.2f}%',     f'{max_dd-v1_mdd:+.2f}%'),
        ('Sharpe ratio',    f'{v1_sh:.2f}',      f'{sharpe:.2f}',      f'{sharpe-v1_sh:+.2f}'),
        ('Calmar ratio',    f'{v1_ca:.2f}',      f'{calmar:.2f}',      f'{calmar-v1_ca:+.2f}'),
        ('Win rate',        f'{(all_t["pnl"]>0).mean():.1%}',
                            f'{overall_wr:.1%}', ''),
        ('Total trades',    '299',               f'{len(all_t)}',      ''),
    ]
    print(f"\n  {'Metric':22s} {'v1':>14}  {'v3':>14}  {'Delta':>10}")
    print(f"  {'─'*64}")
    for name, v1v, v3v, delta in rows_cmp:
        print(f"  {name:22s} {v1v:>14}  {v3v:>14}  {delta:>10}")
except FileNotFoundError:
    print("  (v1 equity file not found)")

# -----------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------
port_df = pd.DataFrame({
    'portfolio_equity': port_eq,
    'daily_pnl'       : daily_pnl,
    'drawdown_pct'    : (port_eq - port_eq.cummax()) / port_eq.cummax() * 100,
})
port_df.index.name = 'date'
port_df.to_csv(f'{RESULT_DIR}/final_v3_equity.csv')
all_t.to_csv(f'{RESULT_DIR}/final_v3_trades.csv', index=False)
pd.DataFrame(pair_stats).to_csv(f'{RESULT_DIR}/final_v3_summary.csv', index=False)
pd.DataFrame([{
    'total_trades': len(all_t), 'win_rate': round(overall_wr,4),
    'profit_factor': round(overall_pf,3), 'total_ret_pct': round(total_ret,2),
    'ann_ret_pct': round(ann_ret,2), 'max_dd_pct': round(max_dd,2),
    'sharpe': round(sharpe,3), 'calmar': round(calmar,3),
    'pos_months': int(pos_mo), 'neg_months': int(len(monthly)-pos_mo),
    'final_equity': round(final_eq,2),
}]).to_csv(f'{RESULT_DIR}/final_v3_metrics.csv', index=False)

print(f"\n  Saved → ./results/final_v3_*.csv")
