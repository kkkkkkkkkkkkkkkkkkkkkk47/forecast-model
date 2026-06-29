"""
Compare v1 vs v2 features — retrain ensemble on both, report metrics
"""
import pandas as pd
import numpy as np
import warnings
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

PAIRS      = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
TRAIN_FRAC = 0.70
N_SPLITS   = 5
HORIZON    = 5
INIT_EQ    = 100_000
RISK, LEV  = 0.01, 10

SPREAD = {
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


def make_pipe(clf):
    return Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', StandardScaler()),
        ('clf', clf),
    ])


def calibrate(pf, yf, pa):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(pf, yf)
    return iso.predict(pa)


def backtest(probs, ret, spread, tl, ts, short):
    eq, trades, i = INIT_EQ, [], 0
    while i < len(probs) - HORIZON:
        p = probs[i]
        if p > tl:
            d = 1
        elif short and p < ts:
            d = -1
        else:
            i += 1
            continue
        r   = d * ret[i] - spread
        pnl = eq * RISK * LEV * (np.exp(r) - 1)
        eq += pnl
        trades.append({'pnl': pnl, 'net_ret': r})
        i += HORIZON
    if not trades:
        return {}
    t  = pd.DataFrame(trades)
    wr = (t['pnl'] > 0).mean()
    pf_val = (t[t['pnl'] > 0]['pnl'].sum() / abs(t[t['pnl'] <= 0]['pnl'].sum())
              if (t['pnl'] <= 0).any() else np.inf)
    sh = (t['net_ret'].mean() / t['net_ret'].std() * np.sqrt(252 / HORIZON)
          if t['net_ret'].std() > 0 else 0)
    return dict(n=len(t), wr=round(wr, 3), pf=round(pf_val, 3), sharpe=round(sh, 3))


def run_pair(pair, feat_dir):
    feat = pd.read_csv(
        f'{feat_dir}/features_{pair}.csv', index_col=0, parse_dates=True
    ).sort_index()

    skip  = ['target_ret', 'target_dir', 'close']
    fcols = [c for c in feat.columns if c not in skip]
    X     = feat[fcols].values
    y     = feat['target_dir'].values
    ret   = feat['target_ret'].values

    n     = len(feat)
    split = int(n * TRAIN_FRAC)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    ret_te     = ret[split:]

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    base = {
        'xgb': make_pipe(XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective='binary:logistic', eval_metric='logloss',
            use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0
        )),
        'rf': make_pipe(RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        )),
        'lr': make_pipe(LogisticRegression(
            C=0.1, max_iter=1000, random_state=42, n_jobs=-1
        )),
        'et': make_pipe(ExtraTreesClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        )),
    }

    oof  = np.zeros((split, len(base)))
    te_p = np.zeros((len(y_te), len(base)))

    for j, (name, pipe) in enumerate(base.items()):
        oof_p = np.full(split, np.nan)
        for tr_i, val_i in tscv.split(X_tr):
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            oof_p[val_i] = pipe.predict_proba(X_tr[val_i])[:, 1]
        oof[:, j] = np.where(np.isnan(oof_p), 0.5, oof_p)
        pipe.fit(X_tr, y_tr)
        te_p[:, j] = pipe.predict_proba(X_te)[:, 1]

    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(oof, y_tr)
    stack = meta.predict_proba(te_p)[:, 1]

    half      = len(y_te) // 2
    stack_cal = calibrate(stack[:half],  y_te[:half], stack)
    xgb_cal   = calibrate(te_p[:half,0], y_te[:half], te_p[:, 0])

    auc_xgb = roc_auc_score(y_te[half:], xgb_cal[half:])
    auc_stk = roc_auc_score(y_te[half:], stack_cal[half:])
    best_prob = xgb_cal if auc_xgb >= auc_stk else stack_cal
    best_auc  = max(auc_xgb, auc_stk)
    best_model= 'XGB' if auc_xgb >= auc_stk else 'Stack'

    s = STRATEGY[pair]
    m = backtest(best_prob, ret_te, SPREAD[pair], s['tl'], s['ts'], s['short'])
    return dict(auc=best_auc, model=best_model, n_feat=len(fcols), **m)


# -----------------------------------------------------------------------
# Run comparison
# -----------------------------------------------------------------------
print("Retraining ensemble on v1 and v2 features — this takes a few minutes...")
print()

rows = []
for pair in PAIRS:
    print(f"  {pair}...", end=' ', flush=True)
    r1 = run_pair(pair, './data/features')
    print("v1 done...", end=' ', flush=True)
    r2 = run_pair(pair, './data/features_v2')
    print("v2 done")
    rows.append({'pair': pair, **{f'v1_{k}': v for k, v in r1.items()},
                                 **{f'v2_{k}': v for k, v in r2.items()}})

df = pd.DataFrame(rows)
df.to_csv('./results/v1_v2_comparison.csv', index=False)

# -----------------------------------------------------------------------
# Print table
# -----------------------------------------------------------------------
print()
print("=" * 72)
print(" v1 (original) vs v2 (+ EIA oil + Forex Factory calendar)")
print("=" * 72)
hdr = "{:8s} | {:>6} {:>6} | {:>7} {:>7} | {:>6} {:>6} | {:>6} {:>6} | {}"
print(hdr.format("Pair","v1AUC","v2AUC","v1Shrp","v2Shrp","v1PF","v2PF","v1WR","v2WR","v1/v2 model"))
print("-" * 72)
row_fmt = "{:8s} | {:>6.4f} {:>6.4f} | {:>7.3f} {:>7.3f} | {:>6.3f} {:>6.3f} | {:>6.3f} {:>6.3f} | {}/{}"
for _, r in df.iterrows():
    print(row_fmt.format(
        r['pair'],
        r['v1_auc'], r['v2_auc'],
        r['v1_sharpe'], r['v2_sharpe'],
        r['v1_pf'], r['v2_pf'],
        r['v1_wr'], r['v2_wr'],
        r['v1_model'], r['v2_model'],
    ))

print()
print("Improvement summary (v2 - v1):")
for _, r in df.iterrows():
    dauc = r['v2_auc'] - r['v1_auc']
    dsh  = r['v2_sharpe'] - r['v1_sharpe']
    dpf  = r['v2_pf'] - r['v1_pf']
    tag  = "BETTER" if (dauc > 0 or dsh > 0) else "no change"
    print(f"  {r['pair']:8s}: AUC {dauc:+.4f}  Sharpe {dsh:+.3f}  PF {dpf:+.3f}  [{tag}]")

print()
print("Saved -> ./results/v1_v2_comparison.csv")
