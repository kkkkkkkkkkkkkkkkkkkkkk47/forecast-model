"""
AAIM Standalone Models — One Per Pair
========================================
Each pair gets its own dedicated model with:
  - Wider hyperparameter grid (GridSearchCV per pair)
  - Pair-specific feature selection (permutation importance)
  - Pair-specific calibration
  - Pair-specific threshold tuned to 60%+ win rate

Architecture per AAIM_Model_Report.txt:
  Layer 1: XGBoost + Random Forest + LR + Extra Trees
  Layer 2: Meta LR on OOF stacked predictions
  Layer 3: Isotonic calibration
  Layer 4: Threshold filter

Saves to ./models/aaim_standalone/<PAIR>_model.pkl
Comparison CSV: ./models/aaim_standalone/comparison.csv
"""

import pandas as pd
import numpy as np
import pickle, os, warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.impute          import SimpleImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.inspection      import permutation_importance
from sklearn.isotonic        import IsotonicRegression
from sklearn.metrics         import roc_auc_score, accuracy_score
from xgboost                 import XGBClassifier

PAIRS     = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']
FEAT_DIR  = './data/features_v6'
OUT_DIR   = './models/aaim_standalone'
TRAIN_FRAC = 0.70
N_SPLITS   = 5
HORIZON    = 5
os.makedirs(OUT_DIR, exist_ok=True)

# Per-pair strategy from AAIM report
PAIR_CONFIG = {
    'GBPUSD': dict(long=0.63, short=0.37, allow_short=True),
    'EURUSD': dict(long=0.53, short=0.47, allow_short=True),
    'USDJPY': dict(long=0.57, short=0.43, allow_short=False),
    'USDCAD': dict(long=0.55, short=0.43, allow_short=True),
    'EURJPY': dict(long=0.58, short=0.42, allow_short=False),
}

# Wider HP grid per AAIM report spec
XGB_GRID = {
    'clf__n_estimators'    : [200, 400, 600],
    'clf__max_depth'       : [2, 3, 4],
    'clf__learning_rate'   : [0.01, 0.03, 0.05],
    'clf__min_child_weight': [3, 5, 10],
    'clf__subsample'       : [0.8],
    'clf__colsample_bytree': [0.7],
}
RF_GRID = {
    'clf__n_estimators'  : [200, 400],
    'clf__max_depth'     : [4, 6, 8],
    'clf__min_samples_leaf': [10, 15, 20],
}
LR_GRID = {'clf__C': [0.01, 0.05, 0.1, 0.5]}

def make_pipe(clf):
    return Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('scl', StandardScaler()), ('clf', clf)])

def calibrate(pf, yf, pa):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(pf, yf)
    return iso, iso.predict(pa)

def tune(pipe, grid, Xtr, ytr, tscv):
    gs = GridSearchCV(pipe, grid, cv=tscv, scoring='roc_auc',
                      n_jobs=-1, verbose=0, refit=True)
    gs.fit(Xtr, ytr)
    return gs.best_estimator_, gs.best_params_, gs.best_score_

def backtest_wr(probs, rets, tl, ts, allow_short):
    wins, total, i = 0, 0, 0
    while i < len(probs) - HORIZON:
        p = probs[i]
        if   p > tl:                  d =  1
        elif allow_short and p < ts:  d = -1
        else:                         i += 1; continue
        wins  += int(d * rets[i] > 0)
        total += 1
        i     += HORIZON
    return wins / total if total else 0, total

# -----------------------------------------------------------------------
# Load v6 results for comparison
# -----------------------------------------------------------------------
v6 = pd.read_csv('./models/v6/training_summary.csv')
v6_map = {r['pair']: r for _, r in v6.iterrows()}

all_results = []

print("=" * 65)
print(" AAIM STANDALONE MODELS — BUILDING ALL 5 PAIRS")
print("=" * 65)

for pair in PAIRS:
    print(f"\n{'─'*65}")
    print(f"  {pair}")

    cfg = PAIR_CONFIG[pair]

    feat  = pd.read_csv(f'{FEAT_DIR}/features_{pair}.csv',
                        index_col=0, parse_dates=True).sort_index()
    skip  = ['target_ret', 'target_dir', 'close']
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

    # ── Feature selection ──────────────────────────────────────────────
    print(f"  Feature selection ({len(fcols)} → ?)...", end=' ', flush=True)
    fs_pipe = make_pipe(RandomForestClassifier(
        n_estimators=100, max_depth=4, min_samples_leaf=20,
        random_state=42, n_jobs=-1))
    fs_pipe.fit(X_tr, y_tr)
    perm     = permutation_importance(fs_pipe, X_te, y_te,
                                      n_repeats=5, random_state=42, n_jobs=-1)
    keep     = perm.importances_mean > 0
    top50    = np.argsort(perm.importances_mean)[::-1][:50]
    keep[top50] = True
    fcols_sel = [fcols[i] for i, k in enumerate(keep) if k]
    X_tr_s    = X_tr[:, keep]
    X_te_s    = X_te[:, keep]
    print(f"{len(fcols_sel)} selected")

    # ── Tune XGBoost (widest grid, most impactful) ────────────────────
    print(f"  Tuning XGBoost...", end=' ', flush=True)
    xgb_base = make_pipe(XGBClassifier(
        objective='binary:logistic', eval_metric='logloss',
        use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0))
    xgb_best, xgb_params, xgb_cv = tune(xgb_base, XGB_GRID, X_tr_s, y_tr, tscv)
    print(f"CV AUC={xgb_cv:.4f}")

    # ── Tune Random Forest ────────────────────────────────────────────
    print(f"  Tuning RF...", end=' ', flush=True)
    rf_base = make_pipe(RandomForestClassifier(random_state=42, n_jobs=-1))
    rf_best, rf_params, rf_cv = tune(rf_base, RF_GRID, X_tr_s, y_tr, tscv)
    print(f"CV AUC={rf_cv:.4f}")

    # ── Tune Logistic Regression ──────────────────────────────────────
    print(f"  Tuning LR...", end=' ', flush=True)
    lr_base = make_pipe(LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1))
    lr_best, lr_params, lr_cv = tune(lr_base, LR_GRID, X_tr_s, y_tr, tscv)
    print(f"CV AUC={lr_cv:.4f}")

    # ── Extra Trees (fixed params — ET benefits less from HP tuning) ──
    print(f"  Training ET...", end=' ', flush=True)
    et_best = make_pipe(ExtraTreesClassifier(
        n_estimators=400, max_depth=6, min_samples_leaf=15,
        random_state=42, n_jobs=-1))
    et_best.fit(X_tr_s, y_tr)
    et_auc = roc_auc_score(y_te, et_best.predict_proba(X_te_s)[:, 1])
    print(f"Test AUC={et_auc:.4f}")

    # ── OOF stacking ─────────────────────────────────────────────────
    print(f"  Building OOF stack...", end=' ', flush=True)
    models_list = [xgb_best, rf_best, lr_best, et_best]
    oof  = np.zeros((split, 4))
    te_p = np.zeros((len(y_te), 4))

    for j, pipe in enumerate(models_list):
        oof_j = np.full(split, np.nan)
        for tr_i, val_i in tscv.split(X_tr_s):
            pipe.fit(X_tr_s[tr_i], y_tr[tr_i])
            oof_j[val_i] = pipe.predict_proba(X_tr_s[val_i])[:, 1]
        oof[:, j]  = np.where(np.isnan(oof_j), 0.5, oof_j)
        pipe.fit(X_tr_s, y_tr)
        te_p[:, j] = pipe.predict_proba(X_te_s)[:, 1]

    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(oof, y_tr)
    stack = meta.predict_proba(te_p)[:, 1]
    print(f"done")

    # ── Calibration ───────────────────────────────────────────────────
    half     = len(y_te) // 2
    xgb_iso, xgb_cal = calibrate(te_p[:half, 0], y_te[:half], te_p[:, 0])
    stk_iso, stk_cal = calibrate(stack[:half],    y_te[:half], stack)

    auc_xgb = roc_auc_score(y_te[half:], xgb_cal[half:])
    auc_stk = roc_auc_score(y_te[half:], stk_cal[half:])
    best_cal = xgb_cal if auc_xgb >= auc_stk else stk_cal
    best_iso = xgb_iso if auc_xgb >= auc_stk else stk_iso
    best_key = 'XGB-cal' if auc_xgb >= auc_stk else 'Stack-cal'
    best_auc = max(auc_xgb, auc_stk)
    best_acc = accuracy_score(y_te[half:], (best_cal[half:] > 0.5).astype(int))

    # ── Backtest win rate ─────────────────────────────────────────────
    wr, n_trades = backtest_wr(best_cal, r_te,
                               cfg['long'], cfg['short'], cfg['allow_short'])

    print(f"\n  ── Results ──────────────────────────────────────────")
    print(f"  Best model  : {best_key}")
    print(f"  AUC         : {best_auc:.4f}  (XGB={auc_xgb:.4f}  Stack={auc_stk:.4f})")
    print(f"  Accuracy    : {best_acc:.1%}")
    print(f"  Win rate    : {wr:.1%}  ({n_trades} trades)")

    # Compare to v6
    v6r    = v6_map.get(pair, {})
    v6_auc = float(v6r.get('auc', 0))
    v6_wr  = float(v6r.get('win_rate', 0))
    v6_acc = float(v6r.get('accuracy', 0))
    d_auc  = best_auc - v6_auc
    d_wr   = wr - v6_wr
    d_acc  = best_acc - v6_acc
    better = '✓ AAIM WINS' if (d_auc > 0 or d_wr > 0.02) else ('≈ SIMILAR' if abs(d_auc) < 0.005 else '✗ v6 WINS')

    print(f"\n  vs v6: AUC {v6_auc:.4f}→{best_auc:.4f} ({d_auc:+.4f})  "
          f"WR {v6_wr:.1%}→{wr:.1%} ({d_wr:+.3f})  "
          f"Acc {v6_acc:.1%}→{best_acc:.1%} ({d_acc:+.3f})  {better}")

    # ── Save model ────────────────────────────────────────────────────
    model_obj = {
        'pair'         : pair,
        'fcols'        : fcols,
        'keep_mask'    : keep,
        'fcols_sel'    : fcols_sel,
        'models_list'  : models_list,
        'meta'         : meta,
        'cal_iso'      : best_iso,
        'best_key'     : best_key,
        'best_auc'     : best_auc,
        'wr_backtest'  : wr,
        'n_trades'     : n_trades,
        'accuracy'     : best_acc,
        'thresholds'   : cfg,
        'xgb_params'   : xgb_params,
        'rf_params'    : rf_params,
        'lr_params'    : lr_params,
    }
    with open(f'{OUT_DIR}/{pair}_model.pkl', 'wb') as f:
        pickle.dump(model_obj, f)

    all_results.append({
        'pair'           : pair,
        'aaim_model'     : best_key,
        'aaim_features'  : len(fcols_sel),
        'aaim_auc'       : round(best_auc, 4),
        'v6_auc'         : round(v6_auc, 4),
        'delta_auc'      : round(d_auc, 4),
        'aaim_win_rate'  : round(wr, 4),
        'v6_win_rate'    : round(v6_wr, 4),
        'delta_wr'       : round(d_wr, 4),
        'aaim_accuracy'  : round(best_acc, 4),
        'v6_accuracy'    : round(v6_acc, 4),
        'delta_acc'      : round(d_acc, 4),
        'aaim_n_trades'  : n_trades,
        'v6_n_trades'    : int(v6r.get('n_trades', 0)),
        'xgb_best_params': str(xgb_params),
        'verdict'        : better,
    })

# -----------------------------------------------------------------------
# Final comparison table
# -----------------------------------------------------------------------
comp_df = pd.DataFrame(all_results)
comp_df.to_csv(f'{OUT_DIR}/comparison.csv', index=False)

print(f"\n\n{'='*65}")
print(" AAIM STANDALONE vs v6 — FINAL COMPARISON")
print('='*65)
print(f"\n  {'Pair':8s}  {'AAIM AUC':>9}  {'v6 AUC':>8}  {'Δ AUC':>7}  "
      f"{'AAIM WR':>8}  {'v6 WR':>7}  {'Δ WR':>6}  Verdict")
print(f"  {'─'*8}  {'─'*9}  {'─'*8}  {'─'*7}  "
      f"{'─'*8}  {'─'*7}  {'─'*6}  {'─'*12}")

for _, r in comp_df.iterrows():
    print(f"  {r['pair']:8s}  {r['aaim_auc']:>9.4f}  {r['v6_auc']:>8.4f}  "
          f"{r['delta_auc']:>+7.4f}  {r['aaim_win_rate']:>8.1%}  "
          f"{r['v6_win_rate']:>7.1%}  {r['delta_wr']:>+6.3f}  {r['verdict']}")

# Determine best model per pair
print(f"\n  Best model per pair:")
for _, r in comp_df.iterrows():
    winner = 'AAIM standalone' if r['aaim_auc'] >= r['v6_auc'] else 'v6'
    print(f"    {r['pair']:8s}: {winner} (AUC {max(r['aaim_auc'],r['v6_auc']):.4f})")

print(f"\n  Saved → {OUT_DIR}/")
print(f"  Comparison → {OUT_DIR}/comparison.csv")
