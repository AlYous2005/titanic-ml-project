"""
ml_utils.py
-----------
Reusable Machine Learning pipeline, evaluation, feature importance, and
persistence utilities for:

  Course: Machine Learning (10672311) — An-Najah National University (Fall 2026)
  Project: Interactive Machine Learning System using Multiple Models

Key guarantees enforced by this module:
  1. Zero data leakage: ALL imputation, scaling, and one-hot encoding live
     inside a scikit-learn ColumnTransformer + Pipeline that is fit ONLY on the
     training fold / 70% training split.
  2. Strict evaluation protocol:
       - 70% training / 30% testing split, stratified by class, random_state=42
       - 5-fold StratifiedKFold (shuffle=True, random_state=42) on 70% train only
       - GridSearchCV using the EXACT same 5-fold CV object
       - Untouched 30% test set evaluated exactly ONCE per tuned model
  3. Complete artifact persistence via joblib (pipelines) and JSON (metrics,
     ROC curves, confusion matrices, best hyperparameters, feature importances).
"""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "xgboost is required. Install dependencies with: pip install -r requirements.txt"
    ) from exc


# ------------------------------------------------------------------------------
# Constants & Configuration
# ------------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.30
N_SPLITS: int = 5

TITANIC_URL: str = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)
DEFAULT_DATA_PATH: Path = Path("data") / "titanic.csv"
DEFAULT_MODELS_DIR: Path = Path("models")
RESULTS_FILENAME: str = "results.json"

TITANIC_TARGET: str = "Survived"
TITANIC_DROP_COLS: List[str] = ["PassengerId", "Name", "Ticket", "Cabin"]

TITANIC_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "Pclass": "Passenger ticket class (1 = First/Upper, 2 = Second/Middle, 3 = Third/Lower). Proxy for socioeconomic status and cabin deck proximity to lifeboats.",
    "Sex": "Passenger biological sex (male / female). Strongest predictor due to the 'women and children first' evacuation protocol.",
    "Age": "Passenger age in years (fractional for infants < 1). Children had higher priority during evacuation.",
    "SibSp": "Number of siblings or spouses traveling aboard the Titanic.",
    "Parch": "Number of parents or children traveling aboard the Titanic.",
    "Fare": "Ticket fare paid in British pounds (£). Strongly correlated with Pclass and cabin location.",
    "Embarked": "Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton).",
    "Survived": "Target label (0 = Did Not Survive / Drowned, 1 = Survived).",
    "PassengerId": "Unique row identifier (dropped before training — zero predictive signal).",
    "Name": "Full passenger name (dropped by default to avoid high-cardinality text leakage).",
    "Ticket": "Alphanumeric ticket number (dropped by default).",
    "Cabin": "Cabin identifier (~77% missing; dropped by default).",
}

MODEL_DISPLAY_ORDER: List[str] = [
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "SVM",
]


def model_slug(model_name: str) -> str:
    """Convert a display model name into a filesystem-safe filename slug."""
    return (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


# ------------------------------------------------------------------------------
# Dataset Loading & Schema Inspection
# ------------------------------------------------------------------------------
def load_titanic_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Load the Titanic CSV from disk, downloading it automatically from GitHub
    if no local copy exists at ``data/titanic.csv``.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TITANIC_URL, str(data_path))
    return pd.read_csv(data_path)


def infer_column_types(
    df: pd.DataFrame, target_col: str, drop_cols: Optional[List[str]] = None
) -> Tuple[List[str], List[str]]:
    """
    Infer numeric and categorical feature columns excluding the target and
    any explicitly dropped identifier/text columns.
    """
    drop_set = set(drop_cols or [])
    drop_set.add(target_col)
    feature_cols = [c for c in df.columns if c not in drop_set]

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            # Treat low-cardinality integer codes like 'Pclass' carefully:
            # keeping Pclass numeric preserves its natural ordinal ranking (1 < 2 < 3).
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def compute_eda_summary(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    """Return structured EDA metrics: shape, missing counts, dtypes, class balance."""
    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(n_rows, 1) * 100.0).round(2)

    missing_summary = [
        {
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(missing_counts[col]),
            "missing_pct": float(missing_pct[col]),
            "unique_values": int(df[col].nunique(dropna=True)),
        }
        for col in df.columns
    ]

    valid_target = df[target_col].dropna()
    value_counts = valid_target.value_counts().sort_index()
    total_valid = int(value_counts.sum())
    class_balance = [
        {
            "class": str(cls),
            "count": int(cnt),
            "percentage": round(float(cnt) / max(total_valid, 1) * 100.0, 2),
        }
        for cls, cnt in value_counts.items()
    ]

    return {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "target_col": target_col,
        "total_missing_cells": int(missing_counts.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_summary": missing_summary,
        "class_balance": class_balance,
    }


def prepare_features_and_target(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray, LabelEncoder, List[str], List[str]]:
    """
    Separate X and y, drop rows where target is missing, and encode target
    labels to 0..K-1 via LabelEncoder. Note: NO imputation, scaling, or OHE
    happens here so zero leakage is guaranteed.
    """
    clean_df = df.dropna(subset=[target_col]).copy()
    numeric_cols, categorical_cols = infer_column_types(
        clean_df, target_col=target_col, drop_cols=drop_cols
    )
    if not numeric_cols and not categorical_cols:
        raise ValueError("No feature columns remain after dropping selected columns.")

    X = clean_df[numeric_cols + categorical_cols].copy()
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(clean_df[target_col].astype(str))

    if len(label_encoder.classes_) < 2:
        raise ValueError(
            f"Target column '{target_col}' must have at least 2 classes for classification."
        )

    return X, y, label_encoder, numeric_cols, categorical_cols


# ------------------------------------------------------------------------------
# Zero-Leakage Preprocessing Pipeline
# ------------------------------------------------------------------------------
def build_preprocessor(
    numeric_cols: List[str], categorical_cols: List[str]
) -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer that:
      - Numeric: median imputation -> StandardScaler
      - Categorical: most_frequent imputation -> OneHotEncoder(handle_unknown='ignore')

    IMPORTANT: sparse_output=False ensures dense float arrays, which are
    required by GaussianNB while working cleanly for all other 4 classifiers.
    """
    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ------------------------------------------------------------------------------
# Model Registry & Hyperparameter Grids (ALL 5 Required Classifiers)
# ------------------------------------------------------------------------------
def get_model_configs(n_classes: int = 2) -> Dict[str, Dict[str, Any]]:
    """
    Return the estimator instance and GridSearchCV hyperparameter grid for each
    of the five required classifiers. Every parameter is prefixed with 'clf__'
    because it lives inside the Pipeline step named 'clf'.
    """
    xgb_objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    xgb_eval_metric = "logloss" if n_classes == 2 else "mlogloss"

    return {
        "Naive Bayes": {
            "estimator": GaussianNB(),
            "param_grid": {
                "clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 1e-2],
            },
            "family": "Probabilistic",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [3, 5, 7, 10, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
            },
            "family": "Tree-Based",
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [5, 8, 12, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2],
            },
            "family": "Bagging Ensemble",
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric=xgb_eval_metric,
                objective=xgb_objective,
                n_jobs=-1,
            ),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
            "family": "Boosting Ensemble",
        },
        "SVM": {
            "estimator": SVC(probability=True, random_state=RANDOM_STATE),
            "param_grid": {
                "clf__C": [0.1, 1.0, 5.0, 10.0],
                "clf__kernel": ["rbf", "linear"],
                "clf__gamma": ["scale", "auto"],
            },
            "family": "Kernel Margin",
        },
    }


def build_split_and_cv(
    X: pd.DataFrame, y: np.ndarray
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, StratifiedKFold]:
    """
    Execute the mandatory 70/30 stratified split and construct the shared
    5-fold StratifiedKFold splitter used by BOTH CV reporting and GridSearchCV.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return X_train, X_test, y_train, y_test, cv


# ------------------------------------------------------------------------------
# Feature Importance Extraction (Native + Permutation Fallback)
# ------------------------------------------------------------------------------
def _get_transformed_feature_names(
    preprocessor: ColumnTransformer,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> List[str]:
    """Extract clean human-readable feature names after OneHotEncoding."""
    names: List[str] = []
    try:
        raw_names = preprocessor.get_feature_names_out()
        for raw in raw_names:
            cleaned = str(raw).replace("num__", "").replace("cat__", "")
            names.append(cleaned)
        return names
    except Exception:
        return list(numeric_cols) + list(categorical_cols)


def explain_titanic_feature(feature_name: str) -> str:
    """Return a concise Titanic-domain explanation for a raw or one-hot feature."""
    base = feature_name.split("_")[0]
    if feature_name.startswith("Sex_"):
        sex_val = feature_name.split("_", 1)[1]
        return f"Indicator for sex = '{sex_val}'. Reflects evacuation priority ('women and children first')."
    if feature_name.startswith("Embarked_"):
        port_map = {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}
        code = feature_name.split("_", 1)[1]
        port = port_map.get(code, code)
        return f"Indicator for embarking at {port} ({code}); correlates with ticket class and fare."
    if base in TITANIC_FEATURE_DESCRIPTIONS:
        return TITANIC_FEATURE_DESCRIPTIONS[base]
    return f"Feature '{feature_name}' contributed to class separation."


def compute_feature_importance(
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    numeric_cols: List[str],
    categorical_cols: List[str],
    scoring: str = "f1",
) -> Dict[str, Any]:
    """
    Extract feature importance for any fitted Pipeline:
      - Tree models (DT, RF, XGBoost): native `feature_importances_`
      - Linear SVM: absolute coefficient magnitudes `abs(coef_)`
      - GaussianNB / RBF SVM: Permutation Importance on the test set
        (clearly labeled as 'Permutation Importance' so there is no ambiguity).
    """
    preprocessor: ColumnTransformer = best_pipeline.named_steps["prep"]
    clf = best_pipeline.named_steps["clf"]
    feature_names = _get_transformed_feature_names(
        preprocessor, numeric_cols, categorical_cols
    )

    method = ""
    importances: Optional[np.ndarray] = None

    if hasattr(clf, "feature_importances_"):
        method = "Native Feature Importance (Impurity / Gain)"
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_") and clf.coef_ is not None:
        method = "Linear Coefficient Magnitude (|coef_|)"
        coef = np.asarray(clf.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        method = f"Permutation Importance (scoring={scoring}, n_repeats=15)"
        perm = permutation_importance(
            best_pipeline,
            X_test,
            y_test,
            scoring=scoring,
            n_repeats=15,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        # Permutation operates on original input columns
        feature_names = list(X_test.columns)
        importances = np.maximum(perm.importances_mean, 0.0)

    total = float(np.sum(importances))
    normalized = importances / total if total > 0 else importances

    items = [
        {
            "feature": str(name),
            "importance": round(float(val), 4),
            "raw_importance": round(float(raw), 4),
            "explanation": explain_titanic_feature(str(name)),
        }
        for name, val, raw in zip(feature_names, normalized, importances)
    ]
    items.sort(key=lambda d: d["importance"], reverse=True)

    return {
        "method": method,
        "features": items[:15],
    }


# ------------------------------------------------------------------------------
# Single-Model Training, CV, Tuning & Untouched Test Evaluation
# ------------------------------------------------------------------------------
def train_and_evaluate_model(
    model_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    numeric_cols: List[str],
    categorical_cols: List[str],
    cv: StratifiedKFold,
    class_labels: List[str],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Full protocol for ONE model:
      1. Build zero-leakage Pipeline(prep -> clf)
      2. Run baseline 5-fold stratified CV on 70% training set (Accuracy & F1)
      3. Run GridSearchCV on 70% training set using the exact same 5-fold CV
      4. Record tuned 5-fold CV mean ± std (Accuracy & F1) from cv_results_
      5. Evaluate the tuned best estimator ONCE on the untouched 30% test set
      6. Extract Confusion Matrix, ROC curve + AUC, and Feature Importance
    """
    n_classes = len(class_labels)
    is_binary = n_classes == 2
    f1_scoring = "f1" if is_binary else "f1_macro"
    avg_mode = "binary" if is_binary else "macro"

    configs = get_model_configs(n_classes=n_classes)
    if model_name not in configs:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(configs)}")

    cfg = configs[model_name]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    pipeline = Pipeline(steps=[("prep", preprocessor), ("clf", cfg["estimator"])])

    # Step 2: Baseline 5-fold Stratified CV (default hyperparameters)
    baseline_cv = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1": f1_scoring},
        n_jobs=-1,
    )

    # Step 3: Hyperparameter tuning via GridSearchCV (same 5-fold CV)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=cfg["param_grid"],
        cv=cv,
        scoring={"accuracy": "accuracy", "f1": f1_scoring},
        refit="f1",
        n_jobs=-1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)

    best_idx = int(search.best_index_)
    best_pipeline: Pipeline = search.best_estimator_

    # Tuned CV metrics from the best hyperparameter combination
    tuned_cv_acc_mean = float(search.cv_results_["mean_test_accuracy"][best_idx])
    tuned_cv_acc_std = float(search.cv_results_["std_test_accuracy"][best_idx])
    tuned_cv_f1_mean = float(search.cv_results_["mean_test_f1"][best_idx])
    tuned_cv_f1_std = float(search.cv_results_["std_test_f1"][best_idx])

    # Clean parameter names for display (strip 'clf__' prefix)
    clean_best_params = {
        k.replace("clf__", ""): v for k, v in search.best_params_.items()
    }

    # Step 4: Final single evaluation on the untouched 30% test set
    y_pred = best_pipeline.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_prec = float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0))
    test_rec = float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Step 5: ROC Curve & AUC
    roc_data: Dict[str, Any] = {"fpr": [], "tpr": [], "auc": None}
    if hasattr(best_pipeline, "predict_proba"):
        probs = best_pipeline.predict_proba(X_test)
        if is_binary:
            y_score = probs[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_score)
            auc_val = float(roc_auc_score(y_test, y_score))
            roc_data = {
                "fpr": [round(float(x), 4) for x in fpr],
                "tpr": [round(float(y), 4) for y in tpr],
                "auc": round(auc_val, 4),
            }
        else:
            auc_val = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
            roc_data = {"fpr": [], "tpr": [], "auc": round(auc_val, 4)}

    # Step 6: Feature Importance
    fi_data = compute_feature_importance(
        best_pipeline, X_test, y_test, numeric_cols, categorical_cols, scoring=f1_scoring
    )

    metrics = {
        "model_name": model_name,
        "slug": model_slug(model_name),
        "family": cfg["family"],
        "best_params": clean_best_params,
        "baseline_cv": {
            "accuracy_mean": round(float(np.mean(baseline_cv["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(baseline_cv["test_accuracy"])), 4),
            "f1_mean": round(float(np.mean(baseline_cv["test_f1"])), 4),
            "f1_std": round(float(np.std(baseline_cv["test_f1"])), 4),
        },
        "tuned_cv": {
            "accuracy_mean": round(tuned_cv_acc_mean, 4),
            "accuracy_std": round(tuned_cv_acc_std, 4),
            "f1_mean": round(tuned_cv_f1_mean, 4),
            "f1_std": round(tuned_cv_f1_std, 4),
        },
        "test": {
            "accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "f1": round(test_f1, 4),
            "auc": roc_data["auc"],
        },
        "confusion_matrix": cm,
        "roc_curve": roc_data,
        "feature_importance": fi_data,
        "generalization_gap_f1": round(tuned_cv_f1_mean - test_f1, 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    return best_pipeline, metrics


# ------------------------------------------------------------------------------
# Best Model Selection with Overfitting Check
# ------------------------------------------------------------------------------
def select_best_model(models_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Automatically pick the best model primarily by Test F1-score, breaking ties
    by ROC-AUC and smaller CV-vs-Test generalization gap.
    """
    if not models_results:
        return {}

    def score_key(entry: Dict[str, Any]) -> Tuple[float, float, float]:
        test_f1 = float(entry["test"]["f1"])
        auc = float(entry["test"]["auc"] or 0.0)
        stability = -abs(float(entry.get("generalization_gap_f1", 0.0)))
        return (test_f1, auc, stability)

    best_name, best_entry = max(models_results.items(), key=lambda kv: score_key(kv[1]))
    gap = float(best_entry.get("generalization_gap_f1", 0.0))

    if abs(gap) <= 0.04:
        consistency = (
            f"Its CV F1 ({best_entry['tuned_cv']['f1_mean']:.3f} ± {best_entry['tuned_cv']['f1_std']:.3f}) "
            f"closely matches its Test F1 ({best_entry['test']['f1']:.3f}), indicating strong generalization with minimal overfitting."
        )
    elif gap > 0.04:
        consistency = (
            f"Notice a +{gap:.3f} gap between CV F1 ({best_entry['tuned_cv']['f1_mean']:.3f}) and "
            f"Test F1 ({best_entry['test']['f1']:.3f}); mild overfitting may be present and additional regularization could help."
        )
    else:
        consistency = (
            f"Test F1 ({best_entry['test']['f1']:.3f}) slightly exceeded CV F1 ({best_entry['tuned_cv']['f1_mean']:.3f}), "
            f"consistent with normal fold variance on this sample size."
        )

    auc_text = (
        f" and ROC-AUC of {best_entry['test']['auc']:.3f}"
        if best_entry["test"]["auc"] is not None
        else ""
    )

    justification = (
        f"{best_name} achieved the highest untouched 30% Test F1-score "
        f"({best_entry['test']['f1']:.3f}){auc_text}. {consistency}"
    )

    return {
        "model_name": best_name,
        "test_f1": best_entry["test"]["f1"],
        "test_accuracy": best_entry["test"]["accuracy"],
        "test_auc": best_entry["test"]["auc"],
        "cv_f1_mean": best_entry["tuned_cv"]["f1_mean"],
        "cv_f1_std": best_entry["tuned_cv"]["f1_std"],
        "justification": justification,
    }


# ------------------------------------------------------------------------------
# Persistence: Save / Load Pipelines (.joblib) & Results (results.json)
# ------------------------------------------------------------------------------
def save_model_pipeline(
    pipeline: Pipeline, model_name: str, models_dir: Path = DEFAULT_MODELS_DIR
) -> Path:
    """Save the complete fitted Pipeline (preprocessor + tuned classifier)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{model_slug(model_name)}.joblib"
    joblib.dump(pipeline, path)
    return path


def load_model_pipeline(
    model_name: str, models_dir: Path = DEFAULT_MODELS_DIR
) -> Optional[Pipeline]:
    """Load a saved Pipeline from disk without retraining."""
    path = Path(models_dir) / f"{model_slug(model_name)}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def save_results_json(
    payload: Dict[str, Any], models_dir: Path = DEFAULT_MODELS_DIR
) -> Path:
    """Persist evaluation metrics, ROC curves, confusion matrices, and metadata."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / RESULTS_FILENAME
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return out_path


def load_results_json(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load saved evaluation results JSON if available."""
    path = Path(models_dir) / RESULTS_FILENAME
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def list_saved_model_names(models_dir: Path = DEFAULT_MODELS_DIR) -> List[str]:
    """Return display names of all models that currently have a .joblib file."""
    models_dir = Path(models_dir)
    if not models_dir.exists():
        return []
    found: List[str] = []
    for name in MODEL_DISPLAY_ORDER:
        if (models_dir / f"{model_slug(name)}.joblib").exists():
            found.append(name)
    return found


def build_comparison_dataframe(
    models_results: Dict[str, Dict[str, Any]]
) -> pd.DataFrame:
    """Create a clean side-by-side CV vs. Test comparison DataFrame."""
    rows = []
    for name in MODEL_DISPLAY_ORDER:
        if name not in models_results:
            continue
        m = models_results[name]
        rows.append(
            {
                "Model": name,
                "Family": m["family"],
                "CV Accuracy (mean ± std)": (
                    f"{m['tuned_cv']['accuracy_mean']:.4f} ± {m['tuned_cv']['accuracy_std']:.4f}"
                ),
                "CV F1 (mean ± std)": (
                    f"{m['tuned_cv']['f1_mean']:.4f} ± {m['tuned_cv']['f1_std']:.4f}"
                ),
                "Test Accuracy": m["test"]["accuracy"],
                "Test Precision": m["test"]["precision"],
                "Test Recall": m["test"]["recall"],
                "Test F1": m["test"]["f1"],
                "ROC-AUC": m["test"]["auc"],
                "CV−Test F1 Gap": m["generalization_gap_f1"],
            }
        )
    return pd.DataFrame(rows)
