"""
╔══════════════════════════════════════════════════════════════════════╗
║         AAIM FX FORECASTING MODEL — FINAL GRAND SCRIPT              ║
║         TrailX Quantamental Decision Engine v7 (Production)         ║
╚══════════════════════════════════════════════════════════════════════╝

Single entry point for the complete AAIM pipeline.

USAGE:
    python3 AAIM_FINAL.py --full          # full pipeline (data → train → signals)
    python3 AAIM_FINAL.py --train         # retrain best models only
    python3 AAIM_FINAL.py --signals       # generate today's signals only
    python3 AAIM_FINAL.py --refresh-data  # update all data sources only
    python3 AAIM_FINAL.py --backtest      # run intraday backtest

BEST MODEL PER PAIR (from AAIM standalone vs v6 comparison):
    GBPUSD : AAIM standalone  (AUC 0.5948 — wider HP grid wins)
    EURUSD : v6               (AUC 0.5892 — ECB real rate features win)
    USDJPY : AAIM standalone  (AUC 0.6601 — BoJ features + HP tuning)
    USDCAD : v6               (AUC 0.5279 — EIA oil features win)
    EURJPY : AAIM standalone  (AUC 0.5865 — wider HP grid + WR 63.7%)

5 PAIRS — INDEPENDENT MODELS — NO PORTFOLIO OPTIMISATION
"""

import argparse
import os
import sys
import warnings
import pickle
import subprocess
from datetime import date, timedelta

import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

PAIRS = ['GBPUSD', 'EURUSD', 'USDJPY', 'USDCAD', 'EURJPY']

FEAT_DIR   = './data/features_v6'
MODEL_DIR  = './models/final_v7'
SIG_DIR    = './signals'
RESULT_DIR = './results'

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(SIG_DIR,    exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_FRAC = 0.70
N_SPLITS   = 5
HORIZON    = 5

# Best-model config per pair (winner from comparison)
PAIR_CONFIG = {
    'GBPUSD': dict(
        model_type='aaim',   # wider HP grid wins
        long=0.63, short=0.37, allow_short=True,
        note='AAIM standalone — AUC 0.5948'
    ),
    'EURUSD': dict(
        model_type='v6',     # ECB real rate features win
        long=0.53, short=0.47, allow_short=True,
        note='v6 — ECB real rate features, AUC 0.5892'
    ),
    'USDJPY': dict(
        model_type='aaim',   # HP tuning + BoJ features win
        long=0.57, short=0.43, allow_short=False,
        note='AAIM standalone — AUC 0.6601, WR 63.4%'
    ),
    'USDCAD': dict(
        model_type='v6',     # EIA oil features win
        long=0.55, short=0.43, allow_short=True,
        note='v6 — EIA oil features, AUC 0.5279'
    ),
    'EURJPY': dict(
        model_type='aaim',   # wider HP grid, WR 63.7%
        long=0.58, short=0.42, allow_short=False,
        note='AAIM standalone — AUC 0.5861, WR 63.7%'
    ),
}

SPREAD = {
    'GBPUSD': 0.0001, 'EURUSD': 0.00008,
    'USDJPY': 0.012,  'USDCAD': 0.00015, 'EURJPY': 0.018,
}

PAIR_DESC = {
    'GBPUSD': 'British Pound / US Dollar',
    'EURUSD': 'Euro / US Dollar',
    'USDJPY': 'US Dollar / Japanese Yen',
    'USDCAD': 'US Dollar / Canadian Dollar',
    'EURJPY': 'Euro / Japanese Yen',
}


# ═══════════════════════════════════════════════════════════════════════
# STEP 1 — DATA REFRESH
# ═══════════════════════════════════════════════════════════════════════

def refresh_data():
    print("\n" + "═"*62)
    print("  STEP 1 — REFRESHING ALL DATA SOURCES")
    print("═"*62)

    scripts = [
        ('FX prices (yfinance)',    'fetch_dukascopy.py'),
        ('FRED macro data',         'fetch_fred.py'),
        ('CFTC COT positioning',    'fetch_cot.py'),
        ('Fed H.15 yield curve',    'fetch_h15.py'),
        ('EIA oil weekly',          'fetch_eia.py'),
    ]

    for name, script in scripts:
        if os.path.exists(script):
            print(f"  {name}...", end=' ', flush=True)
            r = subprocess.run([sys.executable, script],
                               capture_output=True, text=True, timeout=300)
            if r.returncode == 0:
                print("✓")
            else:
                print(f"WARNING: {r.stderr[-100:] if r.stderr else 'unknown error'}")
        else:
            print(f"  {name}: script not found ({script})")

    print("\n  Rebuilding v6 features...")
    r = subprocess.run([sys.executable, 'feature_engineering_v6.py'],
                       capture_output=True, text=True, timeout=300)
    print("  Features rebuilt ✓" if r.returncode == 0 else f"  WARNING: {r.stderr[-100:]}")


# ═══════════════════════════════════════════════════════════════════════
# STEP 2 — TRAIN ALL 5 MODELS
# ═══════════════════════════════════════════════════════════════════════

def train_all():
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

    def make_pipe(clf):
        return Pipeline([('imp', SimpleImputer(strategy='median')),
                         ('scl', StandardScaler()), ('clf', clf)])

    def calibrate(pf, yf, pa):
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(pf, yf)
        return iso, iso.predict(pa)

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
        return (wins / total if total else 0), total

    # HP grids — AAIM pairs get wider grid
    AAIM_XGB_GRID = {
        'clf__n_estimators'    : [200, 400, 600],
        'clf__max_depth'       : [2, 3, 4],
        'clf__learning_rate'   : [0.01, 0.03, 0.05],
        'clf__min_child_weight': [3, 5, 10],
        'clf__subsample'       : [0.8],
        'clf__colsample_bytree': [0.7],
    }
    V6_XGB_PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.7, min_child_weight=5)

    print("\n" + "═"*62)
    print("  STEP 2 — TRAINING FINAL v7 MODELS")
    print("═"*62)

    summary = []

    for pair in PAIRS:
        cfg  = PAIR_CONFIG[pair]
        mtype= cfg['model_type']
        print(f"\n  {pair}  [{mtype.upper()} — {cfg['note']}]")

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

        # Feature selection
        fs = make_pipe(RandomForestClassifier(n_estimators=100, max_depth=4,
                       min_samples_leaf=20, random_state=42, n_jobs=-1))
        fs.fit(X_tr, y_tr)
        perm  = permutation_importance(fs, X_te, y_te, n_repeats=5,
                                       random_state=42, n_jobs=-1)
        keep  = perm.importances_mean > 0
        top50 = np.argsort(perm.importances_mean)[::-1][:50]
        keep[top50] = True
        fcols_sel = [fcols[i] for i, k in enumerate(keep) if k]
        X_tr_s    = X_tr[:, keep]
        X_te_s    = X_te[:, keep]
        print(f"    Features: {len(fcols)} → {len(fcols_sel)} selected")

        # Base learners
        if mtype == 'aaim':
            # Tuned XGB
            xgb_base = make_pipe(XGBClassifier(
                objective='binary:logistic', eval_metric='logloss',
                use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0))
            gs = GridSearchCV(xgb_base, AAIM_XGB_GRID, cv=tscv,
                              scoring='roc_auc', n_jobs=-1, verbose=0, refit=True)
            gs.fit(X_tr_s, y_tr)
            xgb_pipe = gs.best_estimator_
            print(f"    XGB tuned: {gs.best_params_}  CV AUC={gs.best_score_:.4f}")
        else:
            xgb_pipe = make_pipe(XGBClassifier(
                **V6_XGB_PARAMS, objective='binary:logistic', eval_metric='logloss',
                use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0))
            xgb_pipe.fit(X_tr_s, y_tr)

        rf_pipe = make_pipe(RandomForestClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=15,
            random_state=42, n_jobs=-1))
        lr_pipe = make_pipe(LogisticRegression(
            C=0.05, max_iter=1000, random_state=42, n_jobs=-1))
        et_pipe = make_pipe(ExtraTreesClassifier(
            n_estimators=400, max_depth=6, min_samples_leaf=15,
            random_state=42, n_jobs=-1))

        bases = [xgb_pipe, rf_pipe, lr_pipe, et_pipe]

        # OOF stack
        oof  = np.zeros((split, 4))
        te_p = np.zeros((len(y_te), 4))
        for j, pipe in enumerate(bases):
            oof_j = np.full(split, np.nan)
            for tr_i, val_i in tscv.split(X_tr_s):
                pipe.fit(X_tr_s[tr_i], y_tr[tr_i])
                oof_j[val_i] = pipe.predict_proba(X_tr_s[val_i])[:, 1]
            oof[:, j] = np.where(np.isnan(oof_j), 0.5, oof_j)
            pipe.fit(X_tr_s, y_tr)
            te_p[:, j] = pipe.predict_proba(X_te_s)[:, 1]

        meta  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        meta.fit(oof, y_tr)
        stack = meta.predict_proba(te_p)[:, 1]

        # Calibration — pick best
        half      = len(y_te) // 2
        xgb_iso, xgb_cal = calibrate(te_p[:half, 0], y_te[:half], te_p[:, 0])
        stk_iso, stk_cal = calibrate(stack[:half],    y_te[:half], stack)
        auc_xgb = roc_auc_score(y_te[half:], xgb_cal[half:])
        auc_stk = roc_auc_score(y_te[half:], stk_cal[half:])
        best_cal = xgb_cal if auc_xgb >= auc_stk else stk_cal
        best_iso = xgb_iso if auc_xgb >= auc_stk else stk_iso
        best_key = 'XGB-cal' if auc_xgb >= auc_stk else 'Stack-cal'
        best_auc = max(auc_xgb, auc_stk)
        best_acc = accuracy_score(y_te[half:], (best_cal[half:] > 0.5).astype(int))
        wr, n_trades = backtest_wr(best_cal, r_te,
                                   cfg['long'], cfg['short'], cfg['allow_short'])

        print(f"    {best_key}  AUC={best_auc:.4f}  Acc={best_acc:.1%}  WR={wr:.1%}  n={n_trades}")

        model_obj = {
            'pair'       : pair,
            'model_type' : mtype,
            'fcols'      : fcols,
            'keep_mask'  : keep,
            'fcols_sel'  : fcols_sel,
            'bases'      : bases,
            'meta'       : meta,
            'cal_iso'    : best_iso,
            'best_key'   : best_key,
            'best_auc'   : best_auc,
            'wr_backtest': wr,
            'n_trades'   : n_trades,
            'accuracy'   : best_acc,
            'thresholds' : cfg,
        }
        with open(f'{MODEL_DIR}/{pair}_model.pkl', 'wb') as f:
            pickle.dump(model_obj, f)

        summary.append({'pair':pair,'model_type':mtype,'best_model':best_key,
                        'auc':round(best_auc,4),'accuracy':round(best_acc,4),
                        'win_rate':round(wr,4),'n_trades':n_trades,
                        'trained_on':str(feat.index[split-1].date())})

    pd.DataFrame(summary).to_csv(f'{MODEL_DIR}/training_summary.csv', index=False)
    print(f"\n  All 5 models saved → {MODEL_DIR}/")
    return pd.DataFrame(summary)


# ═══════════════════════════════════════════════════════════════════════
# STEP 3 — GENERATE TODAY'S SIGNALS
# ═══════════════════════════════════════════════════════════════════════

def generate_signals():
    print("\n" + "═"*62)
    print(f"  STEP 3 — TODAY'S SIGNALS  [{date.today().strftime('%A %d %B %Y')}]")
    print("═"*62)

    signals = []

    for pair in PAIRS:
        pkl = f'{MODEL_DIR}/{pair}_model.pkl'
        if not os.path.exists(pkl):
            print(f"  {pair}: no model found — run --train first")
            continue

        with open(pkl, 'rb') as f:
            m = pickle.load(f)

        feat  = pd.read_csv(f'{FEAT_DIR}/features_{pair}.csv',
                            index_col=0, parse_dates=True).sort_index()
        skip  = ['target_ret', 'target_dir', 'close']
        fcols = m['fcols']
        keep  = m['keep_mask']

        row    = feat[[c for c in fcols if c not in skip]].iloc[-1:]
        X_now  = row.values[:, keep]

        base_probs = []
        for pipe in m['bases']:
            try:
                base_probs.append(float(pipe.predict_proba(X_now)[:, 1][0]))
            except:
                base_probs.append(0.5)

        if m['best_key'].startswith('XGB'):
            raw = base_probs[0]
        else:
            stk = m['meta'].predict_proba(np.array([base_probs]))[0, 1]
            raw = stk

        cal_prob = float(m['cal_iso'].predict([raw])[0])

        cfg  = m['thresholds']
        tl, ts, sh = cfg['long'], cfg['short'], cfg['allow_short']

        if cal_prob > tl:
            signal = 'LONG';  direction = 'BUY';      conf = cal_prob
        elif sh and cal_prob < ts:
            signal = 'SHORT'; direction = 'SELL';     conf = 1 - cal_prob
        else:
            signal = 'FLAT';  direction = 'NO TRADE'; conf = max(cal_prob, 1-cal_prob)

        tier = 'HIGH' if conf >= 0.70 else ('MEDIUM' if conf >= 0.62 else 'LOW')

        entry_date = date.today()
        # Calculate exact exit (5 trading days)
        exit_date  = entry_date
        td_count   = 0
        d          = entry_date
        while td_count < 5:
            d += timedelta(days=1)
            if d.weekday() < 5:
                td_count += 1
        exit_date = d

        signals.append({
            'pair'            : pair,
            'description'     : PAIR_DESC[pair],
            'signal'          : signal,
            'direction'       : direction,
            'prob_up'         : round(cal_prob, 4),
            'confidence_pct'  : round(conf * 100, 1),
            'confidence_tier' : tier,
            'entry_date'      : str(entry_date),
            'exit_date'       : str(exit_date),
            'hold_days'       : 5,
            'current_price'   : round(float(feat['close'].iloc[-1]), 5),
            'model'           : m['best_key'],
            'model_type'      : m['model_type'],
            'model_wr_pct'    : round(m['wr_backtest'] * 100, 1),
            'model_auc'       : round(m['best_auc'], 4),
            'data_as_of'      : str(feat.index[-1].date()),
            'base_xgb_prob'   : round(base_probs[0], 4) if base_probs else None,
            'base_rf_prob'    : round(base_probs[1], 4) if len(base_probs) > 1 else None,
            'base_lr_prob'    : round(base_probs[2], 4) if len(base_probs) > 2 else None,
            'base_et_prob'    : round(base_probs[3], 4) if len(base_probs) > 3 else None,
        })

    df = pd.DataFrame(signals)
    df.to_csv(f'{SIG_DIR}/today_signals.csv', index=False)

    # Print report
    active = df[df['signal'] != 'FLAT']
    flat   = df[df['signal'] == 'FLAT']

    GREEN = '\033[92m'; RED = '\033[91m'; YELLOW = '\033[93m'
    BOLD  = '\033[1m';  DIM = '\033[2m';  RESET  = '\033[0m'

    print(f"\n  Data as of : {df['data_as_of'].iloc[0] if len(df) else '--'}")
    print(f"  Generated  : {date.today()}")

    if active.empty:
        print(f"\n  {DIM}No active signals today — all pairs FLAT{RESET}")
    else:
        print(f"\n  {'─'*58}")
        print(f"  ACTIVE SIGNALS ({len(active)})")
        print(f"  {'─'*58}")
        for _, s in active.iterrows():
            c = GREEN if s['signal']=='LONG' else RED
            arrow = '▲' if s['signal']=='LONG' else '▼'
            print(f"\n  {c}{BOLD}{arrow} {s['pair']:8s} {s['direction']}{RESET}")
            print(f"     Confidence : {s['confidence_pct']}% [{s['confidence_tier']}]")
            print(f"     Prob(up)   : {s['prob_up']:.4f}")
            print(f"     Price      : {s['current_price']}")
            print(f"     Entry      : {s['entry_date']}  →  Exit: {s['exit_date']}")
            print(f"     Model      : {s['model']} ({s['model_type'].upper()})  WR {s['model_wr_pct']}%  AUC {s['model_auc']:.4f}")
            print(f"     Sizing     : 1% equity × 10x leverage = $10,000 notional")

    print(f"\n  {'─'*58}")
    print(f"  FLAT — NO TRADE ({len(flat)})")
    for _, s in flat.iterrows():
        cfg = PAIR_CONFIG[s['pair']]
        need = f">{cfg['long']:.2f}"
        if cfg['allow_short']:
            need += f" or <{cfg['short']:.2f}"
        print(f"  {DIM}{s['pair']:8s}  prob={s['prob_up']:.4f}  need {need}{RESET}")

    print(f"\n  {'─'*58}")
    print(f"  RISK RULES: 1% equity | 10x leverage | 5-day hold | no SL")
    print(f"  GBPUSD+EURUSD both active → 0.5x each (correlation rule)")
    print(f"\n  Saved → {SIG_DIR}/today_signals.csv")

    return df


# ═══════════════════════════════════════════════════════════════════════
# STEP 4 — PRINT MODEL SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def print_model_summary():
    summ_path = f'{MODEL_DIR}/training_summary.csv'
    comp_path = './models/aaim_standalone/comparison.csv'

    print("\n" + "═"*62)
    print("  FINAL v7 MODEL SUMMARY")
    print("═"*62)

    if os.path.exists(summ_path):
        df = pd.read_csv(summ_path)
        print(f"\n  {'Pair':8s}  {'Type':6s}  {'Model':12s}  {'AUC':>7}  "
              f"{'WR':>7}  {'Accuracy':>9}  {'Trades':>7}")
        print(f"  {'─'*8}  {'─'*6}  {'─'*12}  {'─'*7}  "
              f"{'─'*7}  {'─'*9}  {'─'*7}")
        for _, r in df.iterrows():
            print(f"  {r['pair']:8s}  {str(r['model_type']):6s}  "
                  f"{str(r['best_model']):12s}  {r['auc']:>7.4f}  "
                  f"{r['win_rate']:>7.1%}  {r['accuracy']:>9.1%}  {r['n_trades']:>7}")

    if os.path.exists(comp_path):
        comp = pd.read_csv(comp_path)
        print(f"\n  {'─'*62}")
        print(f"  AAIM STANDALONE vs v6 — Head to Head")
        print(f"  {'─'*62}")
        print(f"  {'Pair':8s}  {'AAIM AUC':>9}  {'v6 AUC':>8}  "
              f"{'Δ AUC':>7}  {'AAIM WR':>8}  {'v6 WR':>7}  Verdict")
        print(f"  {'─'*8}  {'─'*9}  {'─'*8}  {'─'*7}  {'─'*8}  {'─'*7}  {'─'*15}")
        for _, r in comp.iterrows():
            print(f"  {r['pair']:8s}  {r['aaim_auc']:>9.4f}  {r['v6_auc']:>8.4f}  "
                  f"{r['delta_auc']:>+7.4f}  {r['aaim_win_rate']:>8.1%}  "
                  f"{r['v6_win_rate']:>7.1%}  {r['verdict']}")


# ═══════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "╔" + "═"*60 + "╗")
    print("║" + "  AAIM FX FORECASTING MODEL — v7 Production".center(60) + "║")
    print("║" + "  TrailX Quantamental Decision Engine".center(60) + "║")
    print("╚" + "═"*60 + "╝")

    parser = argparse.ArgumentParser(description='AAIM FX Model — Final Script')
    parser.add_argument('--full',         action='store_true', help='Full pipeline: data → train → signals')
    parser.add_argument('--train',        action='store_true', help='Train all 5 models')
    parser.add_argument('--signals',      action='store_true', help='Generate today signals')
    parser.add_argument('--refresh-data', action='store_true', help='Refresh all data sources')
    parser.add_argument('--summary',      action='store_true', help='Print model summary')
    parser.add_argument('--backtest',     action='store_true', help='Run intraday backtest')
    args = parser.parse_args()

    # Default: if no flags, run signals (requires trained models)
    if not any(vars(args).values()):
        args.signals = True

    if args.full:
        refresh_data()
        train_all()
        generate_signals()
        print_model_summary()

    elif args.refresh_data:
        refresh_data()

    elif args.train:
        train_all()
        print_model_summary()

    elif args.signals:
        # Check models exist
        models_exist = all(
            os.path.exists(f'{MODEL_DIR}/{p}_model.pkl') for p in PAIRS
        )
        if not models_exist:
            print("\n  Models not found. Training first...")
            train_all()
        generate_signals()

    elif args.summary:
        print_model_summary()

    elif args.backtest:
        print("\n  Running intraday backtest (this takes ~10 min)...")
        r = subprocess.run([sys.executable, 'intraday_backtest.py'],
                           timeout=3600)
        if r.returncode == 0:
            print("  Backtest complete → ./backtests/")

    print("\n" + "═"*62 + "\n")


if __name__ == '__main__':
    main()
