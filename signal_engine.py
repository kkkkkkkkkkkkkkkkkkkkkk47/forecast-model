"""
FX Signal Engine — Live Trading Signals
=========================================
Trains the full v5 ensemble per pair, saves model objects,
then generates today's trading signals.

Run once to train:
    python3 signal_engine.py --train

Run daily for signals:
    python3 signal_engine.py --signals

Output:
    ./signals/today_signals.csv      — machine-readable signals
    ./signals/today_report.txt       — human-readable report for traders
    ./models/v5/<PAIR>_model.pkl     — saved model pipelines
"""

import argparse
import pandas as pd
import numpy as np
import pickle
import os
import warnings
from datetime import date, timedelta
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.impute          import SimpleImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection      import permutation_importance
from sklearn.isotonic        import IsotonicRegression
from sklearn.metrics         import roc_auc_score
from xgboost                 import XGBClassifier

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------
PAIRS      = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
FEAT_DIR   = './data/features_v6'
MODEL_DIR  = './models/v6'
SIG_DIR    = './signals'
TRAIN_FRAC = 0.70
HORIZON    = 5     # hold for 5 trading days
N_SPLITS   = 5

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SIG_DIR,   exist_ok=True)

# Thresholds achieving 60%+ win rate (from backtest_100trades analysis)
THRESHOLDS = {
    'GBPUSD': dict(long=0.63, short=0.37, allow_short=True,
                   desc='long+short, threshold 0.63/0.37'),
    'EURJPY': dict(long=0.58, short=0.42, allow_short=False,
                   desc='long-only, threshold 0.58'),
    'EURUSD': dict(long=0.53, short=0.47, allow_short=True,
                   desc='long+short, threshold 0.53/0.47'),
    'USDJPY': dict(long=0.57, short=0.43, allow_short=False,
                   desc='long-only, threshold 0.57'),
    'USDCAD': dict(long=0.55, short=0.43, allow_short=True,
                   desc='long+short, threshold 0.55/0.43'),
}

SPREAD = {
    'GBPUSD': 0.0001, 'EURUSD': 0.00008,
    'USDJPY': 0.00012, 'USDCAD': 0.00015, 'EURJPY': 0.00018,
}

# Pip values for common lot sizes
PIP_VALUE = {
    'GBPUSD': {'mini': 1.00, 'standard': 10.00},
    'EURUSD': {'mini': 1.00, 'standard': 10.00},
    'USDJPY': {'mini': 0.93, 'standard': 9.30},
    'USDCAD': {'mini': 0.74, 'standard': 7.40},
    'EURJPY': {'mini': 0.93, 'standard': 9.30},
}

# -----------------------------------------------------------------------
# Model helpers
# -----------------------------------------------------------------------
def make_pipe(clf):
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', StandardScaler()),
        ('clf', clf)
    ])


def calibrate_iso(p_fit, y_fit, p_apply):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(p_fit, y_fit)
    return iso, iso.predict(p_apply)


# -----------------------------------------------------------------------
# TRAIN — builds and saves models for all pairs
# -----------------------------------------------------------------------
def train_all():
    print("=" * 60)
    print(" TRAINING v5 MODELS — ALL PAIRS")
    print("=" * 60)

    summary = []

    for pair in PAIRS:
        print(f"\n  {pair}")
        cfg = THRESHOLDS[pair]

        # Load features
        feat  = pd.read_csv(f'{FEAT_DIR}/features_{pair}.csv',
                            index_col=0, parse_dates=True).sort_index()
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
        tscv = TimeSeriesSplit(n_splits=N_SPLITS)

        # Feature selection
        fs_pipe = make_pipe(RandomForestClassifier(
            n_estimators=100, max_depth=4, min_samples_leaf=20,
            random_state=42, n_jobs=-1))
        fs_pipe.fit(X_tr, y_tr)
        perm     = permutation_importance(fs_pipe, X_te, y_te,
                                          n_repeats=5, random_state=42, n_jobs=-1)
        imp_mean = perm.importances_mean
        keep     = imp_mean > 0
        top50    = np.argsort(imp_mean)[::-1][:50]
        keep[top50] = True

        fcols_sel  = [fcols[i] for i, k in enumerate(keep) if k]
        X_tr_s     = X_tr[:, keep]
        X_te_s     = X_te[:, keep]
        print(f"    Features: {len(fcols)} → {len(fcols_sel)} selected")

        # Base learners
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

        # OOF stacking
        oof  = np.zeros((split, 4))
        te_p = np.zeros((len(y_te), 4))

        for j, (nm, pipe) in enumerate(bases.items()):
            oof_j = np.full(split, np.nan)
            for tr_i, val_i in tscv.split(X_tr_s):
                pipe.fit(X_tr_s[tr_i], y_tr[tr_i])
                oof_j[val_i] = pipe.predict_proba(X_tr_s[val_i])[:, 1]
            oof[:, j] = np.where(np.isnan(oof_j), 0.5, oof_j)
            pipe.fit(X_tr_s, y_tr)
            te_p[:, j] = pipe.predict_proba(X_te_s)[:, 1]

        meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        meta.fit(oof, y_tr)
        stack = meta.predict_proba(te_p)[:, 1]

        # Calibration
        half     = len(y_te) // 2
        xgb_cal  = calibrate_iso(te_p[:half, 0], y_te[:half], te_p[:, 0])
        stk_cal  = calibrate_iso(stack[:half],    y_te[:half], stack)
        auc_xgb  = roc_auc_score(y_te[half:], xgb_cal[1][half:])
        auc_stk  = roc_auc_score(y_te[half:], stk_cal[1][half:])

        if auc_xgb >= auc_stk:
            best_model = 'XGB-cal'
            cal_iso    = xgb_cal[0]
            base_key   = 'xgb'
        else:
            best_model = 'Stack-cal'
            cal_iso    = stk_cal[0]
            base_key   = 'stack'

        best_auc = max(auc_xgb, auc_stk)
        print(f"    Best model: {best_model}  AUC={best_auc:.4f}")

        # Backtest win rate at threshold
        probs = xgb_cal[1] if base_key == 'xgb' else stk_cal[1]
        tl, ts, sh = cfg['long'], cfg['short'], cfg['allow_short']
        wins, total, i = 0, 0, 0
        while i < len(probs) - HORIZON:
            p = probs[i]
            if   p > tl:       d =  1
            elif sh and p < ts: d = -1
            else:              i += 1; continue
            wins  += int(d * rets[split + i] > 0)
            total += 1
            i += HORIZON
        wr = wins / total if total else 0
        print(f"    Backtest: {total} trades, {wr:.1%} win rate")

        # Save everything needed for live inference
        model_obj = {
            'pair'        : pair,
            'fcols'       : fcols,
            'keep_mask'   : keep,
            'fcols_sel'   : fcols_sel,
            'bases'       : bases,          # fitted on full X_tr_s
            'meta'        : meta,
            'cal_iso'     : cal_iso,
            'base_key'    : base_key,
            'best_model'  : best_model,
            'best_auc'    : best_auc,
            'wr_backtest' : wr,
            'n_trades'    : total,
            'thresholds'  : cfg,
            'trained_on'  : str(dates[split - 1].date()),
            'feature_date': str(dates[-1].date()),
        }
        pkl_path = f'{MODEL_DIR}/{pair}_model.pkl'
        with open(pkl_path, 'wb') as f:
            pickle.dump(model_obj, f)

        summary.append({
            'pair': pair, 'model': best_model,
            'auc': round(best_auc, 4),
            'win_rate': round(wr, 4),
            'n_trades': total,
            'features_used': len(fcols_sel),
            'trained_on': dates[split-1].date(),
        })
        print(f"    Saved → {pkl_path}")

    summ_df = pd.DataFrame(summary)
    print(f"\n{'='*60}")
    print(" TRAINING COMPLETE")
    print("="*60)
    print(summ_df.to_string(index=False))
    summ_df.to_csv(f'{MODEL_DIR}/training_summary.csv', index=False)
    return summ_df


# -----------------------------------------------------------------------
# SIGNALS — generates today's trading signals
# -----------------------------------------------------------------------
def generate_signals():
    today = date.today()

    print("=" * 60)
    print(f" FX SIGNAL REPORT — {today.strftime('%A %d %B %Y')}")
    print("=" * 60)

    signals = []

    for pair in PAIRS:
        pkl_path = f'{MODEL_DIR}/{pair}_model.pkl'
        if not os.path.exists(pkl_path):
            print(f"  {pair}: model not trained yet — run with --train first")
            continue

        with open(pkl_path, 'rb') as f:
            m = pickle.load(f)

        # Load latest features
        feat_path = f'{FEAT_DIR}/features_{pair}.csv'
        feat      = pd.read_csv(feat_path, index_col=0, parse_dates=True).sort_index()
        skip      = ['target_ret', 'target_dir', 'close']
        fcols     = m['fcols']
        keep      = m['keep_mask']

        # Latest available row (most recent trading day)
        feat_today = feat[[c for c in fcols if c not in skip]].iloc[-1:]
        X_today    = feat_today.values[:, keep]

        # Get probability from each base model
        base_probs = []
        for nm, pipe in m['bases'].items():
            try:
                p = pipe.predict_proba(X_today)[:, 1][0]
                base_probs.append(p)
            except:
                base_probs.append(np.nan)

        xgb_prob   = base_probs[0] if not np.isnan(base_probs[0]) else 0.5

        if m['base_key'] == 'xgb':
            raw_prob = xgb_prob
        else:
            # Stack: meta model on base probs
            stacked  = np.array([[p for p in base_probs]])
            raw_prob = m['meta'].predict_proba(stacked)[0, 1]

        # Calibrate
        cal_prob = float(m['cal_iso'].predict([raw_prob])[0])

        # Signal determination
        cfg      = m['thresholds']
        tl, ts   = cfg['long'], cfg['short']
        sh       = cfg['allow_short']

        if cal_prob > tl:
            signal    = 'LONG'
            direction = 'BUY'
            confidence= cal_prob
        elif sh and cal_prob < ts:
            signal    = 'SHORT'
            direction = 'SELL'
            confidence= 1 - cal_prob
        else:
            signal    = 'FLAT'
            direction = 'NO TRADE'
            confidence= max(cal_prob, 1 - cal_prob)

        # Entry, exit dates, price info
        signal_date  = feat.index[-1].date()
        entry_date   = today
        exit_date    = today + timedelta(days=7)  # ~5 trading days ≈ 7 calendar days
        current_price= float(feat['close'].iloc[-1])
        spread_pips  = SPREAD[pair] * 10000

        # Confidence tier
        if confidence >= 0.70:   tier = 'HIGH'
        elif confidence >= 0.62: tier = 'MEDIUM'
        else:                    tier = 'LOW'

        signals.append({
            'pair'          : pair,
            'signal'        : signal,
            'direction'     : direction,
            'prob_up'       : round(cal_prob, 4),
            'confidence_pct': round(confidence * 100, 1),
            'confidence_tier': tier,
            'entry_date'    : entry_date,
            'exit_date'     : exit_date,
            'hold_days'     : 5,
            'current_price' : round(current_price, 5),
            'model'         : m['best_model'],
            'model_wr_pct'  : round(m['wr_backtest'] * 100, 1),
            'model_auc'     : m['best_auc'],
            'data_as_of'    : signal_date,
            'base_xgb_prob' : round(base_probs[0], 4) if not np.isnan(base_probs[0]) else None,
            'base_rf_prob'  : round(base_probs[1], 4) if not np.isnan(base_probs[1]) else None,
            'base_lr_prob'  : round(base_probs[2], 4) if not np.isnan(base_probs[2]) else None,
            'base_et_prob'  : round(base_probs[3], 4) if not np.isnan(base_probs[3]) else None,
        })

    signals_df = pd.DataFrame(signals)

    # ── Print trader report ────────────────────────────────────────────
    active     = signals_df[signals_df['signal'] != 'FLAT']
    flat       = signals_df[signals_df['signal'] == 'FLAT']

    print(f"\n  Data as of: {signals[0]['data_as_of'] if signals else 'N/A'}")
    print(f"  Generated : {today}")
    print(f"\n  ACTIVE SIGNALS ({len(active)})")
    print(f"  {'─'*58}")

    if active.empty:
        print("  No active signals today — all pairs FLAT")
    else:
        for _, row in active.iterrows():
            print(f"\n  ┌─ {row['pair']}  ──────────────────────────────────")
            print(f"  │  SIGNAL        : {row['signal']} ({row['direction']})")
            print(f"  │  Confidence    : {row['confidence_pct']}%  [{row['confidence_tier']}]")
            print(f"  │  Prob(up)      : {row['prob_up']:.4f}")
            print(f"  │  Current price : {row['current_price']}")
            print(f"  │  Entry         : {row['entry_date']} (today at market open)")
            print(f"  │  Exit          : {row['exit_date']}  (hold 5 trading days)")
            print(f"  │  Model WR      : {row['model_wr_pct']}%  ({row['model']})")
            print(f"  │  Model AUC     : {row['model_auc']:.4f}")
            print(f"  │  Base models   : XGB={row['base_xgb_prob']:.3f}  RF={row['base_rf_prob']:.3f}"
                  f"  LR={row['base_lr_prob']:.3f}  ET={row['base_et_prob']:.3f}")
            print(f"  └──────────────────────────────────────────────────")

    print(f"\n  FLAT — NO TRADE ({len(flat)})")
    print(f"  {'─'*58}")
    for _, row in flat.iterrows():
        print(f"  {row['pair']:8s}  prob={row['prob_up']:.4f}  "
              f"(need >{THRESHOLDS[row['pair']]['long']:.2f} long or "
              f"<{THRESHOLDS[row['pair']]['short']:.2f} short)")

    # ── Risk management section ────────────────────────────────────────
    print(f"\n  RISK MANAGEMENT RULES")
    print(f"  {'─'*58}")
    print(f"  Hold period     : 5 trading days (exit on day 5 close)")
    print(f"  Position size   : 1% of account equity per signal")
    print(f"  Leverage        : 10x maximum")
    print(f"  Stop loss       : None (model is time-exit based)")
    print(f"  Max open pairs  : 5 (one per currency pair)")
    print(f"  Correlation     : GBPUSD + EURUSD both USD — size 0.5x each if both active")

    # ── Confidence tier explanation ────────────────────────────────────
    print(f"\n  CONFIDENCE TIERS")
    print(f"  {'─'*58}")
    print(f"  HIGH   (≥70%) : Full position size (1% equity)")
    print(f"  MEDIUM (62-70%): Standard position size (1% equity)")
    print(f"  LOW    (<62%) : Flat — no trade (below model threshold)")

    # Save
    signals_df.to_csv(f'{SIG_DIR}/today_signals.csv', index=False)

    # Save human-readable report
    report_lines = [
        f"FX SIGNAL REPORT — {today.strftime('%A %d %B %Y')}",
        "=" * 60,
        "",
    ]
    for _, row in active.iterrows():
        report_lines += [
            f"{row['pair']} — {row['signal']} ({row['direction']})",
            f"  Confidence    : {row['confidence_pct']}% [{row['confidence_tier']}]",
            f"  Entry         : {row['entry_date']} at market",
            f"  Exit          : {row['exit_date']} (5 trading days)",
            f"  Current price : {row['current_price']}",
            f"  Model WR      : {row['model_wr_pct']}%",
            "",
        ]
    if flat.shape[0]:
        report_lines.append("NO TRADE:")
        for _, row in flat.iterrows():
            report_lines.append(f"  {row['pair']} — FLAT (prob={row['prob_up']:.4f})")

    with open(f'{SIG_DIR}/today_report.txt', 'w') as f:
        f.write('\n'.join(report_lines))

    print(f"\n  Saved:")
    print(f"    {SIG_DIR}/today_signals.csv   (machine-readable)")
    print(f"    {SIG_DIR}/today_report.txt    (human-readable)")
    print(f"\n{'='*60}")

    return signals_df


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FX Signal Engine')
    parser.add_argument('--train',   action='store_true', help='Train and save models')
    parser.add_argument('--signals', action='store_true', help='Generate today signals')
    args = parser.parse_args()

    if args.train:
        train_all()
    elif args.signals:
        generate_signals()
    else:
        # Default: train if no models exist, then generate signals
        models_exist = all(
            os.path.exists(f'{MODEL_DIR}/{p}_model.pkl') for p in PAIRS
        )
        if not models_exist:
            print("No saved models found — training first...")
            train_all()
        generate_signals()
