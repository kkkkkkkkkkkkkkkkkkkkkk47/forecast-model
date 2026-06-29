"""
FX Forecast Model — Train & Evaluate
======================================
Trains one XGBoost classifier per pair to predict the 5-day forward
direction (up=1 / down=0).

Pipeline per pair:
  1. Load feature file
  2. Median-impute NaN values
  3. Walk-forward validation
       - Train on oldest 70% of data
       - Test on remaining 30% (pure out-of-sample, no data leakage)
  4. Hyperparameter tuning on training fold via TimeSeriesSplit cross-val
  5. Evaluate on test fold:
       - Accuracy, precision, recall, F1 (direction classification)
       - AUC-ROC
       - Feature importances
  6. Save model + results

Outputs:
  ./models/<PAIR>_model.json         — trained XGBoost model
  ./models/<PAIR>_feature_imp.csv    — feature importance ranking
  ./results/eval_summary.csv         — test metrics for all pairs
  ./results/<PAIR>_test_predictions.csv
"""

import pandas as pd
import numpy as np
import os, json, warnings
warnings.filterwarnings('ignore')

from sklearn.impute          import SimpleImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics         import (accuracy_score, roc_auc_score,
                                     classification_report, confusion_matrix)
from xgboost                 import XGBClassifier

PAIRS       = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
FEAT_DIR    = './data/features'
MODEL_DIR   = './models'
RESULT_DIR  = './results'
TRAIN_FRAC  = 0.70    # 70/30 walk-forward split
N_CV_SPLITS = 5       # inner cross-val folds for HP tuning

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# -------------------------------------------------------------------
# Hyperparameter grid (kept small for speed; expand if you have time)
# -------------------------------------------------------------------
PARAM_GRID = {
    'clf__n_estimators'  : [200, 400],
    'clf__max_depth'     : [3, 5],
    'clf__learning_rate' : [0.05, 0.01],
    'clf__subsample'     : [0.8],
    'clf__colsample_bytree': [0.8],
    'clf__min_child_weight': [3, 10],
}

all_results = []

for pair in PAIRS:
    print(f"\n{'='*60}")
    print(f"Pair: {pair}")
    print('='*60)

    # ----------------------------------------------------------------
    # 1. Load
    # ----------------------------------------------------------------
    fpath = os.path.join(FEAT_DIR, f'features_{pair}.csv')
    df = pd.read_csv(fpath, index_col=0, parse_dates=True).sort_index()

    target_cols = ['target_ret', 'target_dir']
    ref_cols    = ['close']
    skip        = target_cols + ref_cols
    feat_cols   = [c for c in df.columns if c not in skip]

    X = df[feat_cols].copy()
    y = df['target_dir'].copy()
    dates = df.index

    print(f"  Rows: {len(df):,}  |  Features: {len(feat_cols)}")
    print(f"  Range: {dates.min().date()} → {dates.max().date()}")

    # ----------------------------------------------------------------
    # 2. Walk-forward split (time-ordered, no shuffle)
    # ----------------------------------------------------------------
    split_idx = int(len(df) * TRAIN_FRAC)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test      = dates[split_idx:]

    print(f"  Train: {len(X_train):,} rows ({dates.min().date()} → {dates[split_idx-1].date()})")
    print(f"  Test : {len(X_test):,}  rows ({dates[split_idx].date()} → {dates.max().date()})")

    # ----------------------------------------------------------------
    # 3. Pipeline: impute → scale → XGBoost
    # ----------------------------------------------------------------
    pipe = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', StandardScaler()),
        ('clf', XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ))
    ])

    # ----------------------------------------------------------------
    # 4. Hyperparameter tuning (time-series CV on training data)
    # ----------------------------------------------------------------
    print(f"  Tuning hyperparameters (TimeSeriesSplit, {N_CV_SPLITS} folds)...")

    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    gs = GridSearchCV(
        pipe, PARAM_GRID,
        cv=tscv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_

    print(f"  Best params: {gs.best_params_}")
    print(f"  CV AUC (train): {gs.best_score_:.4f}")

    # ----------------------------------------------------------------
    # 5. Evaluate on test set
    # ----------------------------------------------------------------
    y_pred      = best_pipe.predict(X_test)
    y_prob      = best_pipe.predict_proba(X_test)[:, 1]

    acc   = accuracy_score(y_test, y_pred)
    auc   = roc_auc_score(y_test, y_prob)
    cr    = classification_report(y_test, y_pred, output_dict=True)
    cm    = confusion_matrix(y_test, y_pred)

    print(f"\n  ── Test Results ──────────────────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  Precision (up) : {cr['1.0']['precision']:.4f}")
    print(f"  Recall    (up) : {cr['1.0']['recall']:.4f}")
    print(f"  F1        (up) : {cr['1.0']['f1-score']:.4f}")
    print(f"  Confusion matrix:\n    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}\n    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")

    # ----------------------------------------------------------------
    # 6. Feature importances
    # ----------------------------------------------------------------
    xgb_model = best_pipe.named_steps['clf']
    imp = pd.Series(
        xgb_model.feature_importances_,
        index=feat_cols,
        name='importance'
    ).sort_values(ascending=False)

    print(f"\n  Top 15 features:")
    for fname, fval in imp.head(15).items():
        print(f"    {fname:30s}  {fval:.4f}")

    imp.to_csv(os.path.join(MODEL_DIR, f'{pair}_feature_imp.csv'), header=True)

    # ----------------------------------------------------------------
    # 7. Save model
    # ----------------------------------------------------------------
    model_path = os.path.join(MODEL_DIR, f'{pair}_model.json')
    xgb_model.save_model(model_path)

    # ----------------------------------------------------------------
    # 8. Save test predictions
    # ----------------------------------------------------------------
    preds_df = pd.DataFrame({
        'date'      : dates_test,
        'close'     : df['close'].iloc[split_idx:].values,
        'actual_dir': y_test.values,
        'pred_dir'  : y_pred,
        'prob_up'   : y_prob,
        'actual_ret': df['target_ret'].iloc[split_idx:].values,
        'correct'   : (y_test.values == y_pred).astype(int),
    }).set_index('date')

    pred_path = os.path.join(RESULT_DIR, f'{pair}_test_predictions.csv')
    preds_df.to_csv(pred_path)

    # ----------------------------------------------------------------
    # 9. Collect summary
    # ----------------------------------------------------------------
    all_results.append({
        'pair'         : pair,
        'train_rows'   : len(X_train),
        'test_rows'    : len(X_test),
        'test_start'   : dates[split_idx].date(),
        'test_end'     : dates.max().date(),
        'accuracy'     : round(acc, 4),
        'auc_roc'      : round(auc, 4),
        'precision_up' : round(cr['1.0']['precision'], 4),
        'recall_up'    : round(cr['1.0']['recall'], 4),
        'f1_up'        : round(cr['1.0']['f1-score'], 4),
        'cv_auc'       : round(gs.best_score_, 4),
        'best_params'  : str(gs.best_params_),
        'top_feature'  : imp.index[0],
    })

# -------------------------------------------------------------------
# Final summary table
# -------------------------------------------------------------------
summary = pd.DataFrame(all_results)
summary_path = os.path.join(RESULT_DIR, 'eval_summary.csv')
summary.to_csv(summary_path, index=False)

print(f"\n\n{'='*60}")
print("ALL PAIRS — TEST SET SUMMARY")
print('='*60)
print(summary[['pair','accuracy','auc_roc','f1_up','top_feature']].to_string(index=False))
print(f"\nFull summary saved -> {summary_path}")
print(f"Models saved       -> {MODEL_DIR}/")
print(f"Predictions saved  -> {RESULT_DIR}/")
