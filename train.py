"""
train.py
--------
Standalone CLI training script for:
  Course: Machine Learning (10672311) — An-Najah National University (Fall 2026)
  Project: Interactive Machine Learning System using Multiple Models

What this script does:
  1. Loads (or automatically downloads) the Titanic CSV to data/titanic.csv.
  2. Performs a stratified 70% training / 30% testing split (random_state=42).
  3. Trains, runs 5-fold stratified CV on, and GridSearchCV-tunes ALL 5 models:
       - Naive Bayes (GaussianNB)
       - Decision Tree (DecisionTreeClassifier)
       - Random Forest (RandomForestClassifier)
       - XGBoost (XGBClassifier)
       - Support Vector Machine (SVC with probability=True)
  4. Evaluates each tuned model ONCE on the untouched 30% test set.
  5. Saves every fitted Pipeline to models/<model_slug>.joblib.
  6. Saves all metrics, ROC coordinates, confusion matrices, best parameters,
     feature importances, and best-model justification to models/results.json.
  7. Prints a clean side-by-side comparison table to stdout.

Usage:
  python train.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from ml_utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    MODEL_DISPLAY_ORDER,
    N_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    TITANIC_DROP_COLS,
    TITANIC_TARGET,
    build_comparison_dataframe,
    build_split_and_cv,
    compute_eda_summary,
    load_titanic_dataset,
    prepare_features_and_target,
    save_model_pipeline,
    save_results_json,
    select_best_model,
    train_and_evaluate_model,
)


def main() -> None:
    print("=" * 78)
    print("Interactive Machine Learning System using Multiple Models")
    print("Machine Learning (10672311) — An-Najah National University (Fall 2026)")
    print("=" * 78)

    # 1. Load dataset (downloads automatically if missing)
    df = load_titanic_dataset(DEFAULT_DATA_PATH)
    eda = compute_eda_summary(df, TITANIC_TARGET)
    print(f"\n[1/4] Loaded dataset: {DEFAULT_DATA_PATH} ({eda['rows']} rows x {eda['columns']} cols)")
    print(f"      Target column : {TITANIC_TARGET}")
    print(f"      Dropped cols  : {', '.join(TITANIC_DROP_COLS)}")
    print(f"      Missing cells : {eda['total_missing_cells']}")

    # 2. Prepare features (NO scaling/encoding/imputation yet -> zero leakage!)
    X, y, label_encoder, numeric_cols, categorical_cols = prepare_features_and_target(
        df, target_col=TITANIC_TARGET, drop_cols=TITANIC_DROP_COLS
    )
    class_labels = [str(c) for c in label_encoder.classes_]

    # 3. Stratified 70/30 split + shared 5-fold StratifiedKFold
    X_train, X_test, y_train, y_test, cv = build_split_and_cv(X, y)
    print(
        f"\n[2/4] Stratified split (random_state={RANDOM_STATE}): "
        f"Train = {len(X_train)} rows ({int((1 - TEST_SIZE) * 100)}%) | "
        f"Test = {len(X_test)} rows ({int(TEST_SIZE * 100)}%)"
    )
    print(f"      Numeric features     : {numeric_cols}")
    print(f"      Categorical features : {categorical_cols}")
    print(f"      Cross-validation     : {N_SPLITS}-fold StratifiedKFold on train set only")

    # 4. Train, tune, evaluate, and save all 5 models
    print("\n[3/4] Training and tuning all 5 classifiers...\n")
    models_results: Dict[str, Dict[str, Any]] = {}

    for idx, model_name in enumerate(MODEL_DISPLAY_ORDER, start=1):
        print(f"  ({idx}/5) {model_name} ...")
        pipeline, metrics = train_and_evaluate_model(
            model_name=model_name,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            cv=cv,
            class_labels=class_labels,
        )
        saved_path = save_model_pipeline(pipeline, model_name, DEFAULT_MODELS_DIR)
        models_results[model_name] = metrics

        print(
            f"        Best params : {json.dumps(metrics['best_params'])}\n"
            f"        5-Fold CV   : Acc = {metrics['tuned_cv']['accuracy_mean']:.4f} ± {metrics['tuned_cv']['accuracy_std']:.4f} | "
            f"F1 = {metrics['tuned_cv']['f1_mean']:.4f} ± {metrics['tuned_cv']['f1_std']:.4f}\n"
            f"        30% Test    : Acc = {metrics['test']['accuracy']:.4f} | "
            f"F1 = {metrics['test']['f1']:.4f} | AUC = {metrics['test']['auc']}\n"
            f"        Saved to    : {saved_path}"
        )

    best_summary = select_best_model(models_results)

    # Record schema defaults for Real-Time Prediction UI
    feature_schema: Dict[str, Any] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        feature_schema[col] = {
            "type": "numeric",
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "is_int": bool(series.dtype.kind in ("i", "u")),
        }
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        feature_schema[col] = {
            "type": "categorical",
            "options": sorted(series.unique().tolist()),
            "mode": str(series.mode().iloc[0]) if not series.mode().empty else "",
        }

    payload: Dict[str, Any] = {
        "dataset": {
            "name": "Titanic (Survival Classification)",
            "source": str(DEFAULT_DATA_PATH),
            "target_col": TITANIC_TARGET,
            "class_labels": class_labels,
            "class_display": {"0": "Did Not Survive (Drowned)", "1": "Survived"},
            "dropped_cols": TITANIC_DROP_COLS,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "n_rows": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": TEST_SIZE,
            "cv_folds": N_SPLITS,
            "random_state": RANDOM_STATE,
            "feature_schema": feature_schema,
        },
        "models": models_results,
        "best_model": best_summary,
    }

    results_path = save_results_json(payload, DEFAULT_MODELS_DIR)

    # 5. Print side-by-side comparison table
    print("\n[4/4] Side-by-Side Model Comparison")
    print("-" * 78)
    comp_df = build_comparison_dataframe(models_results)
    print(comp_df.to_string(index=False))
    print("-" * 78)
    print(f"\nBEST MODEL : {best_summary['model_name']}")
    print(f"JUSTIFY    : {best_summary['justification']}")
    print(f"ARTIFACTS  : {results_path}")
    print("=" * 78)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
