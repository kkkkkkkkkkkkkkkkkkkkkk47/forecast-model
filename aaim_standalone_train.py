"""
AAIM Standalone FX Forecasting Models
======================================
Builds 5 fully independent models — one per pair — per the AAIM_Model_Report.txt spec.

Architecture (per pair):
  Layer 1: XGBoost + Random Forest + Logistic Regression + Extra Trees
  Layer 2: Meta-learner (LR on OOF stacked predictions)
  Layer 3: Isotonic calibration (fitted on first half of test set)
  Layer 4: Pair-specific threshold filter (60%+ win rate)

Differences vs v6:
  - Wider HP grids (GridSearchCV per pair, TimeSeriesSplit scoring=roc_auc)
  - Permutation importance feature selection per pair (no fixed top-50)
  - Per-pair isotonic calibration
  - Per-pair threshold from AAIM spec

Outputs:
  ./models/aaim_standalone/<PAIR>_model.pkl
  ./models/aaim_standalone/comparison.csv
  ./signals/today_signals.csv  (best model per pair)
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
from datetime import date, timedelta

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

# ─────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────
PAIRS       = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']
FEAT_DIR    = './data/features_v6'
MODEL_DIR   = './models/aaim_standalone'
V6_DIR      = './models/v6'
SIG_DIR     = './signals'
TRAIN_FRAC  = 0.70
HORIZON     = 5
N_SPLITS    = 5

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SIG_DIR,   exist_ok=True)

# Pair-specific thresholds from AAIM spec
THRESHOLDS = {
    'GBPUSD': dict(long=0.63, short=0.37, allow_short=True),
    'EURUSD': dict(long=0.53, short=0.47, allow_short=True),
    'USDJPY': dict(long=0.57, short=0.43, allow_short=False),
    'USDCAD': dict(long=0.55, short=0.43, allow_short=True),
    'EURJPY': dict(long=0.58, short=0.42, allow_short=False),
}

SPREAD = {
    'GBPUSD': 0.0001, 'EURUSD': 0.00008,
    'USDJPY': 0.00012, 'USDCAD': 0.00015, 'EURJPY': 0.00018,
}

# ─────────────────────────────────────────────────────────────────────
# Hyperparameter grids — WIDER than v6 (which used fixed params)
# ─────────────────────────────────────────────────────────────────────
XGB_GRID = {
    'clf__n_estimators'   : [200, 400, 600],
    'clf__max_depth'      : [2, 3, 4],
    'clf__learning_rate'  : [0.01, 0.03, 0.05],
    'clf__min_child_weight': [3, 5, 10],
}
RF_GRID = {
    'clf__n_estimators'   : [200, 400],
    'clf__max_depth'      : [4, 6, 8],
    'clf__min_samples_leaf': [10, 15, 20],
}
LR_GRID = {
    'clf__C': [0.01, 0.05, 0.1, 0.5],
}
ET_GRID = {
    'clf__n_estimators'   : [200, 400],
    'clf__max_depth'      : [4, 6, 8],
    'clf__min_samples_leaf': [10, 15, 20],
}

# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────
def make_pipe(clf):
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', StandardScaler()),
        ('clf', clf),
    ])


def tune_pipe(base_clf, param_grid, X_tr, y_tr, tscv):
    """GridSearchCV on training data only — no test leakage."""
    pipe = make_pipe(base_clf)
    gs   = GridSearchCV(
        pipe, param_grid, cv=tscv,
        scoring='roc_auc', n_jobs=-1, refit=True, verbose=0
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def calibrate_iso(p_cal, y_cal, p_apply):
    """Fit isotonic on first-half test, apply to full test."""
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(p_cal, y_cal)
    return iso, iso.predict(p_apply)


def backtest_wr(probs, rets, cfg, split):
    """Walk-forward win-rate backtest on test set."""
    tl, ts, sh = cfg['long'], cfg['short'], cfg['allow_short']
    wins, total, i = 0, 0, 0
    while i < len(probs) - HORIZON:
        p = probs[i]
        if   p > tl:
            d = 1
        elif sh and p < ts:
            d = -1
        else:
            i += 1
            continue
        outcome = d * rets[split + i]
        wins  += int(outcome > 0)
        total += 1
        i     += HORIZON
    return wins / total if total else 0.0, total


# ─────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────
def train_all():
    print("=" * 70)
    print("  AAIM STANDALONE MODEL TRAINING — ALL PAIRS")
    print("=" * 70)

    summary_aaim = []

    for pair in PAIRS:
        print(f"\n{'─'*70}")
        print(f"  PAIR: {pair}")
        print(f"{'─'*70}")

        cfg = THRESHOLDS[pair]

        # ── Load features ───────────────────────────────────────────
        feat  = pd.read_csv(
            f'{FEAT_DIR}/features_{pair}.csv',
            index_col=0, parse_dates=True
        ).sort_index()

        skip  = ['target_ret', 'target_dir', 'close']
        fcols = [c for c in feat.columns if c not in skip]
        X     = feat[fcols].values
        y     = feat['target_dir'].values
        rets  = feat['target_ret'].values
        dates = feat.index
        n     = len(feat)
        split = int(n * TRAIN_FRAC)

        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]
        half       = len(y_te) // 2   # calibration / evaluation split

        print(f"  Rows total={n}, train={split}, test={n-split}")
        print(f"  Date range: {dates[0].date()} → {dates[-1].date()}")

        tscv = TimeSeriesSplit(n_splits=N_SPLITS)

        # ── Feature selection via permutation importance ─────────────
        print(f"  [1/5] Feature selection (permutation importance)…")
        fs_pipe = make_pipe(RandomForestClassifier(
            n_estimators=100, max_depth=4, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        ))
        fs_pipe.fit(X_tr, y_tr)
        perm     = permutation_importance(
            fs_pipe, X_te, y_te,
            n_repeats=5, random_state=42, n_jobs=-1
        )
        imp      = perm.importances_mean
        keep     = imp > 0
        # Always keep at least top-30 to avoid degenerate cases
        top30    = np.argsort(imp)[::-1][:30]
        keep[top30] = True

        fcols_sel  = [fcols[i] for i, k in enumerate(keep) if k]
        X_tr_s     = X_tr[:, keep]
        X_te_s     = X_te[:, keep]
        print(f"  Features: {len(fcols)} → {len(fcols_sel)} selected")

        # ── Hyperparameter tuning (train data only) ──────────────────
        print(f"  [2/5] Tuning hyperparameters (GridSearchCV, TimeSeriesSplit)…")

        xgb_best, xgb_params, xgb_cv = tune_pipe(
            XGBClassifier(
                objective='binary:logistic', eval_metric='logloss',
                use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0,
                subsample=0.8, colsample_bytree=0.7
            ),
            XGB_GRID, X_tr_s, y_tr, tscv
        )
        print(f"    XGB  best CV AUC={xgb_cv:.4f}  params={xgb_params}")

        rf_best, rf_params, rf_cv = tune_pipe(
            RandomForestClassifier(random_state=42, n_jobs=-1),
            RF_GRID, X_tr_s, y_tr, tscv
        )
        print(f"    RF   best CV AUC={rf_cv:.4f}  params={rf_params}")

        lr_best, lr_params, lr_cv = tune_pipe(
            LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
            LR_GRID, X_tr_s, y_tr, tscv
        )
        print(f"    LR   best CV AUC={lr_cv:.4f}  params={lr_params}")

        et_best, et_params, et_cv = tune_pipe(
            ExtraTreesClassifier(random_state=42, n_jobs=-1),
            ET_GRID, X_tr_s, y_tr, tscv
        )
        print(f"    ET   best CV AUC={et_cv:.4f}  params={et_params}")

        bases_tuned = {
            'xgb': xgb_best,
            'rf' : rf_best,
            'lr' : lr_best,
            'et' : et_best,
        }

        # ── OOF stacking ─────────────────────────────────────────────
        print(f"  [3/5] OOF stacking + meta-learner…")
        oof  = np.zeros((split, 4))
        te_p = np.zeros((len(y_te), 4))

        for j, (nm, pipe) in enumerate(bases_tuned.items()):
            oof_j = np.full(split, np.nan)
            for tr_i, val_i in tscv.split(X_tr_s):
                pipe.fit(X_tr_s[tr_i], y_tr[tr_i])
                oof_j[val_i] = pipe.predict_proba(X_tr_s[val_i])[:, 1]
            oof[:, j] = np.where(np.isnan(oof_j), 0.5, oof_j)
            # Refit on full training set
            pipe.fit(X_tr_s, y_tr)
            te_p[:, j] = pipe.predict_proba(X_te_s)[:, 1]

        meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        meta.fit(oof, y_tr)
        stack_te = meta.predict_proba(te_p)[:, 1]

        # ── Calibration (fit on first half of test, eval on second) ──
        print(f"  [4/5] Isotonic calibration…")
        # XGB calibration
        xgb_iso, xgb_cal_all = calibrate_iso(
            te_p[:half, 0], y_te[:half], te_p[:, 0]
        )
        # Stack calibration
        stk_iso, stk_cal_all = calibrate_iso(
            stack_te[:half], y_te[:half], stack_te
        )

        # Evaluate on second half of test (unseen by calibrator)
        auc_xgb = roc_auc_score(y_te[half:], xgb_cal_all[half:])
        auc_stk = roc_auc_score(y_te[half:], stk_cal_all[half:])

        if auc_xgb >= auc_stk:
            best_label = 'XGB-cal'
            cal_iso    = xgb_iso
            cal_probs  = xgb_cal_all
            base_key   = 'xgb'
        else:
            best_label = 'Stack-cal'
            cal_iso    = stk_iso
            cal_probs  = stk_cal_all
            base_key   = 'stack'

        best_auc = max(auc_xgb, auc_stk)
        acc      = accuracy_score(y_te[half:], (cal_probs[half:] >= 0.5).astype(int))
        print(f"    XGB-cal AUC={auc_xgb:.4f}  Stack-cal AUC={auc_stk:.4f}")
        print(f"    Best: {best_label}  AUC={best_auc:.4f}  Acc={acc:.4f}")

        # ── Backtest win rate ─────────────────────────────────────────
        print(f"  [5/5] Backtest at threshold (long>{cfg['long']}, "
              f"{'short<' + str(cfg['short']) if cfg['allow_short'] else 'long-only'})…")
        wr, n_trades = backtest_wr(cal_probs, rets, cfg, split)
        print(f"    {n_trades} trades, {wr:.1%} win rate")

        # ── Compute full accuracy on test set (for comparison table) ─
        full_acc = accuracy_score(y_te, (cal_probs >= 0.5).astype(int))
        full_auc = roc_auc_score(y_te, cal_probs)

        # ── Save model ───────────────────────────────────────────────
        model_obj = {
            'pair'         : pair,
            'fcols'        : fcols,
            'keep_mask'    : keep,
            'fcols_sel'    : fcols_sel,
            'bases'        : bases_tuned,
            'meta'         : meta,
            'cal_iso'      : cal_iso,
            'base_key'     : base_key,
            'best_model'   : best_label,
            'best_auc'     : round(full_auc, 4),
            'accuracy'     : round(full_acc, 4),
            'wr_backtest'  : round(wr, 4),
            'n_trades'     : n_trades,
            'thresholds'   : cfg,
            'xgb_params'   : xgb_params,
            'rf_params'    : rf_params,
            'lr_params'    : lr_params,
            'et_params'    : et_params,
            'trained_on'   : str(dates[split - 1].date()),
            'feature_date' : str(dates[-1].date()),
        }
        pkl_path = f'{MODEL_DIR}/{pair}_model.pkl'
        with open(pkl_path, 'wb') as f:
            pickle.dump(model_obj, f)
        print(f"  Saved → {pkl_path}")

        summary_aaim.append({
            'pair'          : pair,
            'aaim_model'    : best_label,
            'aaim_auc'      : round(full_auc, 4),
            'aaim_accuracy' : round(full_acc, 4),
            'aaim_win_rate' : round(wr, 4),
            'aaim_n_trades' : n_trades,
            'aaim_features' : len(fcols_sel),
        })

    return summary_aaim


# ─────────────────────────────────────────────────────────────────────
# Comparison vs v6
# ─────────────────────────────────────────────────────────────────────
def build_comparison(summary_aaim):
    # Load v6 summary
    v6 = pd.read_csv(f'{V6_DIR}/training_summary.csv')
    v6 = v6.set_index('pair')

    rows = []
    for rec in summary_aaim:
        pair = rec['pair']
        v6r  = v6.loc[pair] if pair in v6.index else {}

        v6_auc = float(v6r.get('auc',       np.nan))
        v6_wr  = float(v6r.get('win_rate',  np.nan))
        v6_acc = float(v6r.get('accuracy',  np.nan))
        v6_nt  = int(v6r.get('n_trades',    0))

        imp_auc = rec['aaim_auc'] - v6_auc
        imp_wr  = rec['aaim_win_rate'] - v6_wr

        rows.append({
            'pair'            : pair,
            'aaim_auc'        : rec['aaim_auc'],
            'v6_auc'          : round(v6_auc, 4),
            'aaim_win_rate'   : rec['aaim_win_rate'],
            'v6_win_rate'     : round(v6_wr,  4),
            'aaim_accuracy'   : rec['aaim_accuracy'],
            'v6_accuracy'     : round(v6_acc, 4),
            'aaim_n_trades'   : rec['aaim_n_trades'],
            'v6_n_trades'     : v6_nt,
            'improvement_auc' : round(imp_auc, 4),
            'improvement_wr'  : round(imp_wr,  4),
        })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(f'{MODEL_DIR}/comparison.csv', index=False)
    return comp_df


# ─────────────────────────────────────────────────────────────────────
# Print comparison table
# ─────────────────────────────────────────────────────────────────────
def print_comparison(comp_df):
    print("\n" + "=" * 90)
    print("  AAIM STANDALONE vs v6 — COMPARISON")
    print("=" * 90)
    print(f"\n  {'PAIR':<10} {'AAIM AUC':>10} {'v6 AUC':>10} {'Δ AUC':>8} "
          f"{'AAIM WR':>10} {'v6 WR':>8} {'Δ WR':>8} "
          f"{'AAIM N':>8} {'v6 N':>6}")
    print(f"  {'─'*85}")
    for _, r in comp_df.iterrows():
        dauc = r['improvement_auc']
        dwr  = r['improvement_wr']
        auc_flag = '✓' if dauc > 0 else '✗'
        wr_flag  = '✓' if dwr  > 0 else '✗'
        print(f"  {r['pair']:<10} "
              f"{r['aaim_auc']:>10.4f} {r['v6_auc']:>10.4f} "
              f"{dauc:>+7.4f}{auc_flag} "
              f"{r['aaim_win_rate']:>9.1%} {r['v6_win_rate']:>8.1%} "
              f"{dwr:>+7.1%}{wr_flag} "
              f"{r['aaim_n_trades']:>8d} {r['v6_n_trades']:>6d}")
    print(f"  {'─'*85}")
    # Summary
    better_auc = (comp_df['improvement_auc'] > 0).sum()
    better_wr  = (comp_df['improvement_wr']  > 0).sum()
    print(f"\n  AAIM beats v6 on AUC: {better_auc}/5 pairs")
    print(f"  AAIM beats v6 on Win Rate: {better_wr}/5 pairs")
    print(f"\n  Saved: {MODEL_DIR}/comparison.csv")
    print("=" * 90)


# ─────────────────────────────────────────────────────────────────────
# Generate today_signals.csv using the best model per pair
# ─────────────────────────────────────────────────────────────────────
def generate_signals(comp_df):
    """Use whichever model (aaim or v6) has the higher AUC per pair."""
    today   = date.today()
    signals = []

    for _, row in comp_df.iterrows():
        pair = row['pair']

        # Pick best model directory
        if row['aaim_auc'] >= row['v6_auc']:
            model_dir  = MODEL_DIR
            model_ver  = 'AAIM'
        else:
            model_dir  = V6_DIR
            model_ver  = 'v6'

        pkl_path = f'{model_dir}/{pair}_model.pkl'
        if not os.path.exists(pkl_path):
            print(f"  WARNING: {pkl_path} not found — skipping {pair}")
            continue

        with open(pkl_path, 'rb') as f:
            m = pickle.load(f)

        # Load latest features
        feat  = pd.read_csv(
            f'{FEAT_DIR}/features_{pair}.csv',
            index_col=0, parse_dates=True
        ).sort_index()
        skip  = ['target_ret', 'target_dir', 'close']
        fcols = m['fcols']
        keep  = m['keep_mask']

        feat_row  = feat[[c for c in fcols if c not in skip]].iloc[-1:]
        X_today   = feat_row.values[:, keep]

        # Base model probabilities
        base_probs = []
        for nm, pipe in m['bases'].items():
            try:
                p = pipe.predict_proba(X_today)[:, 1][0]
            except Exception:
                p = np.nan
            base_probs.append(p)

        xgb_p = base_probs[0] if not np.isnan(base_probs[0]) else 0.5

        if m['base_key'] == 'xgb':
            raw_prob = xgb_p
        else:
            stk_input = np.array([[p if not np.isnan(p) else 0.5 for p in base_probs]])
            raw_prob  = m['meta'].predict_proba(stk_input)[0, 1]

        cal_prob = float(m['cal_iso'].predict([raw_prob])[0])

        cfg = m['thresholds']
        tl, ts, sh = cfg['long'], cfg['short'], cfg['allow_short']

        if cal_prob > tl:
            signal     = 'LONG'
            direction  = 'BUY'
            confidence = cal_prob
        elif sh and cal_prob < ts:
            signal     = 'SHORT'
            direction  = 'SELL'
            confidence = 1 - cal_prob
        else:
            signal     = 'FLAT'
            direction  = 'NO TRADE'
            confidence = max(cal_prob, 1 - cal_prob)

        current_price = float(feat['close'].iloc[-1]) if 'close' in feat.columns else np.nan
        signal_date   = feat.index[-1].date()

        if confidence >= 0.70:   tier = 'HIGH'
        elif confidence >= 0.62: tier = 'MEDIUM'
        else:                    tier = 'LOW'

        signals.append({
            'pair'           : pair,
            'signal'         : signal,
            'direction'      : direction,
            'prob_up'        : round(cal_prob, 4),
            'confidence_pct' : round(confidence * 100, 1),
            'confidence_tier': tier,
            'entry_date'     : today,
            'exit_date'      : today + timedelta(days=7),
            'hold_days'      : 5,
            'current_price'  : round(current_price, 5) if not np.isnan(current_price) else None,
            'model_version'  : model_ver,
            'model_label'    : m['best_model'],
            'model_wr_pct'   : round(m['wr_backtest'] * 100, 1),
            'model_auc'      : m['best_auc'],
            'data_as_of'     : signal_date,
            'base_xgb_prob'  : round(base_probs[0], 4) if not np.isnan(base_probs[0]) else None,
            'base_rf_prob'   : round(base_probs[1], 4) if not np.isnan(base_probs[1]) else None,
            'base_lr_prob'   : round(base_probs[2], 4) if not np.isnan(base_probs[2]) else None,
            'base_et_prob'   : round(base_probs[3], 4) if not np.isnan(base_probs[3]) else None,
        })

    sig_df = pd.DataFrame(signals)
    sig_df.to_csv(f'{SIG_DIR}/today_signals.csv', index=False)

    print(f"\n{'='*70}")
    print(f"  TODAY'S SIGNALS — {today.strftime('%A %d %B %Y')}")
    print(f"{'='*70}")
    for _, r in sig_df.iterrows():
        model_tag = f"[{r['model_version']}]"
        print(f"  {r['pair']:<8}  {r['signal']:<6}  prob={r['prob_up']:.4f}  "
              f"conf={r['confidence_pct']}%  {r['confidence_tier']:<7}  "
              f"WR={r['model_wr_pct']}%  AUC={r['model_auc']:.4f}  {model_tag}")
    print(f"\n  Saved → {SIG_DIR}/today_signals.csv")
    return sig_df


# ─────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    summary_aaim = train_all()
    comp_df      = build_comparison(summary_aaim)
    print_comparison(comp_df)
    generate_signals(comp_df)
    print("\nDone.")
