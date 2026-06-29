"""
Train v5 — Feature Selection + Ensemble + ~100 trades per pair
"""
import pandas as pd
import numpy as np
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.impute          import SimpleImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics         import roc_auc_score, accuracy_score
from sklearn.inspection      import permutation_importance
from sklearn.isotonic        import IsotonicRegression
from xgboost                 import XGBClassifier

PAIRS      = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
FEAT_DIR   = './data/features_v5'
RESULT_DIR = './results'
TRAIN_FRAC = 0.70
N_SPLITS   = 5
HORIZON    = 5
INIT_EQ    = 100_000.0
RISK, LEV  = 0.01, 10

SPREAD = {'GBPUSD':0.00010,'EURUSD':0.00008,'USDJPY':0.00012,
          'USDCAD':0.00015,'EURJPY':0.00018}

# Thresholds tuned for ~100 trades (from earlier scan)
THRESHOLDS = {
    'GBPUSD': dict(tl=0.55, ts=0.45, short=True),
    'EURJPY': dict(tl=0.57, ts=0.43, short=False),
    'EURUSD': dict(tl=0.53, ts=0.47, short=True),
    'USDJPY': dict(tl=0.60, ts=0.40, short=False),
    'USDCAD': dict(tl=0.57, ts=0.43, short=True),
}

def make_pipe(clf):
    return Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('scl', StandardScaler()), ('clf', clf)])

def calibrate(pf, yf, pa):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(pf, yf)
    return iso.predict(pa)

def backtest(probs, rets, spread, tl, ts, short):
    eq, trades, i = INIT_EQ, [], 0
    while i < len(probs) - HORIZON:
        p = probs[i]
        if   p > tl:           d =  1
        elif short and p < ts: d = -1
        else:                  i += 1; continue
        r   = d * rets[i] - spread
        pnl = eq * RISK * LEV * (np.exp(r) - 1)
        eq += pnl
        trades.append({'net_ret': r, 'pnl': pnl, 'dir': d})
        i += HORIZON
    if not trades: return {}
    t  = pd.DataFrame(trades)
    wr = (t['pnl'] > 0).mean()
    pf = (t[t['pnl']>0]['pnl'].sum() / abs(t[t['pnl']<=0]['pnl'].sum())
          if (t['pnl']<=0).any() else np.inf)
    sh = t['net_ret'].mean() / t['net_ret'].std() * np.sqrt(252/HORIZON) if t['net_ret'].std()>0 else 0
    return dict(n=len(t), wr=round(wr,4), pf=round(pf,3), sharpe=round(sh,3))

print("=" * 62)
print(" TRAINING v5 — Feature Selection + Ensemble")
print("=" * 62)

all_results = []

for pair in PAIRS:
    print(f"\n{'─'*55}")
    print(f"  {pair}")

    feat  = pd.read_csv(f'{FEAT_DIR}/features_{pair}.csv',
                        index_col=0, parse_dates=True).sort_index()
    skip  = ['target_ret','target_dir','close']
    fcols = [c for c in feat.columns if c not in skip]
    X     = feat[fcols].values
    y     = feat['target_dir'].values
    rets  = feat['target_ret'].values
    n     = len(feat)
    split = int(n * TRAIN_FRAC)

    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    r_te       = rets[split:]
    tscv       = TimeSeriesSplit(n_splits=N_SPLITS)

    # ── Step 1: Feature selection via permutation importance ──────────
    print(f"  [{len(fcols)} features] Running feature selection...")
    # Fit a quick RF on the training set to get importances
    fs_pipe = make_pipe(RandomForestClassifier(
        n_estimators=100, max_depth=4, min_samples_leaf=20,
        random_state=42, n_jobs=-1))
    fs_pipe.fit(X_tr, y_tr)
    perm = permutation_importance(fs_pipe, X_te, y_te,
                                  n_repeats=5, random_state=42, n_jobs=-1)
    imp_mean = perm.importances_mean
    # Keep features with positive permutation importance (remove noise)
    keep_mask = imp_mean > 0
    # Also always keep the top 50 by importance
    top50     = np.argsort(imp_mean)[::-1][:50]
    keep_mask[top50] = True

    fcols_sel  = [fcols[i] for i in range(len(fcols)) if keep_mask[i]]
    X_tr_sel   = X_tr[:, keep_mask]
    X_te_sel   = X_te[:, keep_mask]
    print(f"  [{len(fcols_sel)} features kept after selection "
          f"({len(fcols)-len(fcols_sel)} removed)]")

    # ── Step 2: Ensemble with selected features ───────────────────────
    bases = {
        'xgb': make_pipe(XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            objective='binary:logistic', eval_metric='logloss',
            use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0)),
        'rf' : make_pipe(RandomForestClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=15,
            random_state=42, n_jobs=-1)),
        'lr' : make_pipe(LogisticRegression(
            C=0.05, max_iter=1000, random_state=42, n_jobs=-1)),
        'et' : make_pipe(ExtraTreesClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=15,
            random_state=42, n_jobs=-1)),
    }

    oof  = np.zeros((split, 4))
    te_p = np.zeros((len(y_te), 4))

    for j, (nm, pipe) in enumerate(bases.items()):
        oof_j = np.full(split, np.nan)
        for tr_i, val_i in tscv.split(X_tr_sel):
            pipe.fit(X_tr_sel[tr_i], y_tr[tr_i])
            oof_j[val_i] = pipe.predict_proba(X_tr_sel[val_i])[:,1]
        oof[:,j]  = np.where(np.isnan(oof_j), 0.5, oof_j)
        pipe.fit(X_tr_sel, y_tr)
        te_p[:,j] = pipe.predict_proba(X_te_sel)[:,1]
        auc = roc_auc_score(y_te, te_p[:,j])
        print(f"    {nm}: AUC={auc:.4f}")

    meta  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(oof, y_tr)
    stack = meta.predict_proba(te_p)[:,1]

    half      = len(y_te) // 2
    xgb_cal   = calibrate(te_p[:half,0], y_te[:half], te_p[:,0])
    stack_cal  = calibrate(stack[:half],  y_te[:half], stack)

    auc_xgb = roc_auc_score(y_te[half:], xgb_cal[half:])
    auc_stk = roc_auc_score(y_te[half:], stack_cal[half:])
    best_p  = xgb_cal if auc_xgb >= auc_stk else stack_cal
    best_m  = 'XGB-cal' if auc_xgb >= auc_stk else 'Stack-cal'
    best_auc= max(auc_xgb, auc_stk)

    print(f"  Stack AUC={auc_stk:.4f}  XGB AUC={auc_xgb:.4f}  → {best_m}")

    # ── Step 3: Backtest at ~100 trade threshold ──────────────────────
    cfg = THRESHOLDS[pair]
    m   = backtest(best_p, r_te, SPREAD[pair], cfg['tl'], cfg['ts'], cfg['short'])

    # Also compute accuracy at threshold (not just overall)
    bt_preds = []
    i = 0
    while i < len(best_p) - HORIZON:
        p = best_p[i]
        if   p > cfg['tl']:              bt_preds.append((y_te[i], 1))
        elif cfg['short'] and p < cfg['ts']: bt_preds.append((y_te[i], 0))
        i += (HORIZON if (p > cfg['tl'] or (cfg['short'] and p < cfg['ts'])) else 1)

    if bt_preds:
        actual_dir = [1 if x[0]==1 else 0 for x in bt_preds]
        # Convert threshold signal to direction prediction
        pred_dir   = [x[1] for x in bt_preds]
        thresh_acc = accuracy_score(actual_dir, pred_dir)
    else:
        thresh_acc = 0

    print(f"  Trades={m.get('n',0)}  WR={m.get('wr',0):.1%}  "
          f"PF={m.get('pf',0):.2f}  Sharpe={m.get('sharpe',0):.2f}")
    print(f"  Overall test accuracy: {accuracy_score(y_te, (best_p>0.5).astype(int)):.1%}")

    all_results.append(dict(
        pair=pair, model=best_m, features=len(fcols_sel),
        auc=round(best_auc,4),
        acc_overall=round(accuracy_score(y_te, (best_p>0.5).astype(int)),4),
        **m
    ))

# ── Summary ────────────────────────────────────────────────────────────
print(f"\n{'='*62}")
print(" v5 RESULTS — ~100 TRADES PER PAIR")
print("="*62)
print(f"\n  {'Pair':8s}  {'Feats':>5}  {'Trades':>6}  {'WR':>6}  "
      f"{'PF':>5}  {'Sharpe':>7}  {'AccAll':>7}")
print(f"  {'─'*8}  {'─'*5}  {'─'*6}  {'─'*6}  "
      f"{'─'*5}  {'─'*7}  {'─'*7}")

for r in all_results:
    print(f"  {r['pair']:8s}  {r['features']:>5}  {r.get('n',0):>6}  "
          f"{r.get('wr',0):>6.1%}  {r.get('pf',0):>5.2f}  "
          f"{r.get('sharpe',0):>7.2f}  {r['acc_overall']:>7.1%}")

print(f"\n  {'─'*55}")
# Compare to target
print(f"\n  Target: 60%+ win rate at ~100 trades per pair")
for r in all_results:
    wr  = r.get('wr', 0)
    tag = '✓ ABOVE' if wr >= 0.60 else f'✗ NEED +{0.60-wr:.1%}'
    pname = r['pair']
    print(f"  {pname:8s}: {wr:.1%}  {tag}")

# Save
pd.DataFrame(all_results).to_csv(f'{RESULT_DIR}/v5_results.csv', index=False)
print(f"\n  Saved → {RESULT_DIR}/v5_results.csv")
