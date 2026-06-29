"""
Stacking Ensemble — EURUSD (+ all pairs)
==========================================
Architecture:
  Level-0 base learners (trained on 70% train set, cv=5 time-series folds):
    1. XGBoost      (original model — tree-based, catches non-linear patterns)
    2. Random Forest (different tree-bagging approach, low correlation with XGB)
    3. Logistic Regression (linear baseline — forces interpretable signal)
    4. Extra Trees  (extremely randomised trees — high variance, low bias)

  Level-1 meta-learner:
    Logistic Regression trained on out-of-fold (OOF) predictions from all
    base learners. Uses TimeSeriesSplit so no future data leaks into OOF.

  Calibration:
    Isotonic regression on first half of test set → applied to second half.

Outputs:
  ./models/ensemble/<PAIR>_ensemble_preds.csv   — all base + stack probs
  ./results/ensemble_summary.csv                — metrics vs XGB baseline
  ./results/ensemble_backtest_summary.csv       — backtest vs XGB baseline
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
from sklearn.metrics         import (roc_auc_score, brier_score_loss,
                                     accuracy_score, precision_score,
                                     recall_score)
from sklearn.isotonic        import IsotonicRegression
from xgboost                 import XGBClassifier

PAIRS      = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
FEAT_DIR   = './data/features'
RESULT_DIR = './results'
ENS_DIR    = './models/ensemble'
os.makedirs(ENS_DIR,    exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_FRAC  = 0.70
N_SPLITS    = 5
HORIZON     = 5
INIT_EQUITY = 100_000
RISK        = 0.01
LEVERAGE    = 10

SPREAD_COST = {
    'GBPUSD': 0.00010, 'EURUSD': 0.00008,
    'USDJPY': 0.00012, 'USDCAD': 0.00015, 'EURJPY': 0.00018,
}
STRATEGY = {
    'GBPUSD': dict(tl=0.60, ts=0.40, short=True),
    'EURUSD': dict(tl=0.60, ts=0.40, short=True),
    'USDJPY': dict(tl=0.60, ts=0.40, short=False),
    'USDCAD': dict(tl=0.55, ts=0.40, short=True),
    'EURJPY': dict(tl=0.58, ts=0.40, short=False),
}

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def make_pipe(clf):
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', StandardScaler()),
        ('clf', clf),
    ])

def backtest(df, spread, tl, ts, allow_short, prob_col):
    equity, trades, eq_list = INIT_EQUITY, [], []
    i = 0
    while i < len(df) - HORIZON:
        p = df[prob_col].iloc[i]
        if   p > tl:                       d =  1
        elif allow_short and p < ts:       d = -1
        else:
            eq_list.append((df.index[i], equity)); i += 1; continue

        ret    = d * df['actual_ret'].iloc[i] - spread
        pnl    = equity * RISK * LEVERAGE * (np.exp(ret) - 1)
        equity += pnl
        eq_list.append((df.index[i + HORIZON], equity))
        trades.append({'dir': d, 'net_ret': ret, 'pnl': pnl, 'equity': equity})
        i += HORIZON

    if not trades:
        return {}, pd.Series(dtype=float)

    t  = pd.DataFrame(trades)
    eq = (pd.DataFrame(eq_list, columns=['d','e'])
            .drop_duplicates('d', keep='last')
            .set_index('d')['e'])

    winners = t[t['pnl'] > 0]
    losers  = t[t['pnl'] <= 0]
    pf = (winners['pnl'].sum() / abs(losers['pnl'].sum())
          if len(losers) and losers['pnl'].sum() != 0 else np.inf)
    ann = ((equity/INIT_EQUITY)**(365/max((eq.index[-1]-eq.index[0]).days,1))-1)*100
    mdd = ((eq - eq.cummax()) / eq.cummax() * 100).min()
    sh  = t['net_ret'].mean()/t['net_ret'].std()*np.sqrt(252/HORIZON) if t['net_ret'].std()>0 else 0

    return dict(
        n=len(t), win_rate=round((t['pnl']>0).mean(),4),
        pf=round(pf,3), ann=round(ann,2), mdd=round(mdd,2), sharpe=round(sh,3)
    ), eq


def calibrate_iso(probs_fit, y_fit, probs_apply):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(probs_fit, y_fit)
    return iso.predict(probs_apply)


# -----------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------
all_metrics   = []
all_backtest  = []

for pair in PAIRS:
    print(f"\n{'='*60}")
    print(f"  ENSEMBLE — {pair}")
    print('='*60)

    feat = pd.read_csv(f'{FEAT_DIR}/features_{pair}.csv',
                       index_col=0, parse_dates=True).sort_index()

    skip     = ['target_ret','target_dir','close']
    fcols    = [c for c in feat.columns if c not in skip]
    X        = feat[fcols].values
    y        = feat['target_dir'].values
    idx      = feat.index
    n        = len(feat)
    split    = int(n * TRAIN_FRAC)

    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    idx_te     = idx[split:]

    # ------------------------------------------------------------------
    # Base learners
    # ------------------------------------------------------------------
    base_learners = {
        'xgb': make_pipe(XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.01,
            subsample=0.8, colsample_bytree=0.8,
            objective='binary:logistic', eval_metric='logloss',
            use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0
        )),
        'rf': make_pipe(RandomForestClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        )),
        'lr': make_pipe(LogisticRegression(
            C=0.1, max_iter=1000, random_state=42, n_jobs=-1
        )),
        'et': make_pipe(ExtraTreesClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        )),
    }

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    # ------------------------------------------------------------------
    # Generate OOF predictions (train set only) for stacking
    # ------------------------------------------------------------------
    print(f"  Generating OOF predictions for {len(base_learners)} base learners...")
    oof_preds = np.zeros((split, len(base_learners)))
    te_preds  = np.zeros((n - split, len(base_learners)))

    for j, (name, pipe) in enumerate(base_learners.items()):
        # OOF on train — manual TimeSeriesSplit loop
        oof_p = np.full(split, np.nan)
        for tr_idx, val_idx in tscv.split(X_tr):
            pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
            oof_p[val_idx] = pipe.predict_proba(X_tr[val_idx])[:, 1]
        # Fill any NaN in the first fold (no OOF coverage) with 0.5
        oof_p = np.where(np.isnan(oof_p), 0.5, oof_p)
        oof_preds[:, j] = oof_p

        # Fit on full train, predict test
        pipe.fit(X_tr, y_tr)
        te_preds[:, j] = pipe.predict_proba(X_te)[:, 1]

        auc_oof = roc_auc_score(y_tr, oof_p)
        auc_te  = roc_auc_score(y_te, te_preds[:, j])
        print(f"    {name:4s}  OOF AUC={auc_oof:.4f}  Test AUC={auc_te:.4f}")

    # ------------------------------------------------------------------
    # Meta-learner: Logistic Regression on OOF probs
    # ------------------------------------------------------------------
    print(f"  Training meta-learner (Logistic Regression on OOF stack)...")
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(oof_preds, y_tr)

    # Stack probabilities on test set
    stack_probs = meta.predict_proba(te_preds)[:, 1]
    auc_stack   = roc_auc_score(y_te, stack_probs)
    auc_xgb     = roc_auc_score(y_te, te_preds[:, 0])   # XGB alone
    print(f"  Stack AUC = {auc_stack:.4f}  (XGB alone = {auc_xgb:.4f})")

    # Meta-learner weights (coefficients show each model's contribution)
    coef_norm = np.abs(meta.coef_[0]) / np.abs(meta.coef_[0]).sum()
    print(f"  Meta weights: " +
          "  ".join(f"{n}={w:.2f}" for n, w in
                    zip(base_learners.keys(), coef_norm)))

    # ------------------------------------------------------------------
    # Calibrate stack probs with isotonic (first half test → second half)
    # ------------------------------------------------------------------
    half       = len(y_te) // 2
    stack_cal  = calibrate_iso(stack_probs[:half], y_te[:half], stack_probs)
    xgb_cal    = calibrate_iso(te_preds[:half, 0], y_te[:half], te_preds[:, 0])

    brier_xgb  = brier_score_loss(y_te[half:], xgb_cal[half:])
    brier_stk  = brier_score_loss(y_te[half:], stack_cal[half:])
    auc_xgb_c  = roc_auc_score(y_te[half:], xgb_cal[half:])
    auc_stk_c  = roc_auc_score(y_te[half:], stack_cal[half:])

    print(f"\n  Post-calibration (2nd half of test):")
    print(f"    XGB  — Brier={brier_xgb:.4f}  AUC={auc_xgb_c:.4f}"
          f"  precision@>0.60: {precision_score(y_te[half:], (xgb_cal[half:]>0.60).astype(int), zero_division=0):.3f}")
    print(f"    Stack— Brier={brier_stk:.4f}  AUC={auc_stk_c:.4f}"
          f"  precision@>0.60: {precision_score(y_te[half:], (stack_cal[half:]>0.60).astype(int), zero_division=0):.3f}")
    print(f"    Improvement: Brier {brier_xgb-brier_stk:+.4f}  AUC {auc_stk_c-auc_xgb_c:+.4f}")

    # ------------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------------
    actual_ret = feat['target_ret'].iloc[split:].values
    out_df = pd.DataFrame({
        'actual_dir'  : y_te,
        'actual_ret'  : actual_ret,
        'prob_xgb'    : te_preds[:, 0],
        'prob_rf'     : te_preds[:, 1],
        'prob_lr'     : te_preds[:, 2],
        'prob_et'     : te_preds[:, 3],
        'prob_stack'  : stack_probs,
        'prob_xgb_cal': xgb_cal,
        'prob_stack_cal': stack_cal,
    }, index=idx_te)
    out_df.index.name = 'date'
    out_df.to_csv(f'{ENS_DIR}/{pair}_ensemble_preds.csv')

    # ------------------------------------------------------------------
    # Backtest: XGB-cal vs Stack-cal
    # ------------------------------------------------------------------
    strat  = STRATEGY[pair]
    spread = SPREAD_COST[pair]

    m_xgb,  _ = backtest(out_df, spread, strat['tl'], strat['ts'],
                          strat['short'], 'prob_xgb_cal')
    m_stk,  _ = backtest(out_df, spread, strat['tl'], strat['ts'],
                          strat['short'], 'prob_stack_cal')

    print(f"\n  Backtest comparison:")
    print(f"  {'Metric':18s} {'XGB-cal':>10}  {'Stack-cal':>10}")
    print(f"  {'─'*42}")
    for k, lab in [('n','Trades'),('win_rate','Win rate'),
                   ('pf','Profit factor'),('ann','Ann ret %'),
                   ('mdd','Max DD %'),('sharpe','Sharpe')]:
        vx = m_xgb.get(k,'-')
        vs = m_stk.get(k,'-')
        if isinstance(vx, float):
            print(f"  {lab:18s} {vx:>10.3f}  {vs:>10.3f}")
        else:
            print(f"  {lab:18s} {str(vx):>10}  {str(vs):>10}")

    # Collect for summary
    all_metrics.append({
        'pair': pair,
        'auc_xgb': round(auc_xgb_c, 4),
        'auc_stack': round(auc_stk_c, 4),
        'brier_xgb': round(brier_xgb, 4),
        'brier_stack': round(brier_stk, 4),
        'xgb_ann': m_xgb.get('ann', 0),
        'stack_ann': m_stk.get('ann', 0),
        'xgb_sharpe': m_xgb.get('sharpe', 0),
        'stack_sharpe': m_stk.get('sharpe', 0),
        'xgb_pf': m_xgb.get('pf', 0),
        'stack_pf': m_stk.get('pf', 0),
    })

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
print(f"\n\n{'='*60}")
print("  ENSEMBLE vs XGB — FULL SUMMARY")
print('='*60)
summ = pd.DataFrame(all_metrics)
summ.to_csv(f'{RESULT_DIR}/ensemble_summary.csv', index=False)

cols = ['pair','auc_xgb','auc_stack','brier_xgb','brier_stack',
        'xgb_sharpe','stack_sharpe','xgb_pf','stack_pf']
print(summ[cols].to_string(index=False))

print(f"\n  ── EURUSD focus ──")
eu = summ[summ['pair']=='EURUSD'].iloc[0]
print(f"  AUC    XGB={eu.auc_xgb:.4f}  Stack={eu.auc_stack:.4f}  delta={eu.auc_stack-eu.auc_xgb:+.4f}")
print(f"  Brier  XGB={eu.brier_xgb:.4f}  Stack={eu.brier_stack:.4f}  delta={eu.brier_stack-eu.brier_xgb:+.4f}")
print(f"  Sharpe XGB={eu.xgb_sharpe:.3f}  Stack={eu.stack_sharpe:.3f}  delta={eu.stack_sharpe-eu.xgb_sharpe:+.3f}")
print(f"  PF     XGB={eu.xgb_pf:.3f}   Stack={eu.stack_pf:.3f}  delta={eu.stack_pf-eu.xgb_pf:+.3f}")

print(f"\nAll files saved to {ENS_DIR}/ and {RESULT_DIR}/")
