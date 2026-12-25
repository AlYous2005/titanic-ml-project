"""
app.py
------
Interactive Machine Learning System using Multiple Models (Streamlit Web App)
Course: Machine Learning (10672311) — An-Najah National University (Fall 2026)
Instructor: Nadeem Zaid Kilani

Pages (Sidebar Navigation):
  1. Dataset Selection & EDA
  2. Train or Load Models
  3. Evaluation & Comparison
  4. Real-Time Prediction

Run locally:
  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from ml_utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    MODEL_DISPLAY_ORDER,
    N_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    TITANIC_DROP_COLS,
    TITANIC_FEATURE_DESCRIPTIONS,
    TITANIC_TARGET,
    build_comparison_dataframe,
    build_split_and_cv,
    compute_eda_summary,
    list_saved_model_names,
    load_model_pipeline,
    load_results_json,
    load_titanic_dataset,
    prepare_features_and_target,
    save_model_pipeline,
    save_results_json,
    select_best_model,
    train_and_evaluate_model,
)

# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Interactive ML System — Multiple Models",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
      div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
      h1, h2, h3 { color: #13294b; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_titanic() -> pd.DataFrame:
    return load_titanic_dataset(DEFAULT_DATA_PATH)


def _extract_feature_schema(
    df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]
) -> Dict[str, Any]:
    schema: Dict[str, Any] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        schema[col] = {
            "type": "numeric",
            "min": float(series.min()) if len(series) else 0.0,
            "max": float(series.max()) if len(series) else 100.0,
            "median": float(series.median()) if len(series) else 0.0,
            "mean": float(series.mean()) if len(series) else 0.0,
            "is_int": bool(series.dtype.kind in ("i", "u")),
        }
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        schema[col] = {
            "type": "categorical",
            "options": sorted(series.unique().tolist()) or ["Unknown"],
            "mode": str(series.mode().iloc[0]) if not series.mode().empty else "Unknown",
        }
    return schema


def _get_active_results() -> Dict[str, Any]:
    """Prefer session-trained results, falling back to models/results.json on disk."""
    if "results_payload" in st.session_state and st.session_state["results_payload"]:
        return st.session_state["results_payload"]
    disk = load_results_json(DEFAULT_MODELS_DIR)
    if disk:
        st.session_state["results_payload"] = disk
        return disk
    return {}


# ------------------------------------------------------------------------------
# Sidebar: Dataset Selector & Page Navigation
# ------------------------------------------------------------------------------
st.sidebar.title("Interactive ML System")
st.sidebar.caption(
    "Machine Learning (10672311)\nAn-Najah National University · Fall 2026"
)
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Dataset Selection & EDA",
        "2. Train or Load Models",
        "3. Evaluation & Comparison",
        "4. Real-Time Prediction",
    ],
)

st.sidebar.divider()
dataset_mode = st.sidebar.radio(
    "Dataset Source",
    ["Default: Titanic CSV", "Upload Custom CSV"],
)

is_titanic = dataset_mode == "Default: Titanic CSV"
df: pd.DataFrame | None = None
target_col: str = TITANIC_TARGET
drop_cols: List[str] = TITANIC_DROP_COLS.copy()
dataset_name = "Titanic (Survival Classification)"

if is_titanic:
    try:
        df = _cached_titanic()
    except Exception as exc:
        st.error(f"Could not load Titanic dataset: {exc}")
        st.stop()
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        dataset_name = f"Custom: {uploaded_file.name}"
        target_col = st.sidebar.selectbox(
            "Target Column (classification label)",
            options=list(df.columns),
            index=len(df.columns) - 1,
        )
        candidate_drops = [c for c in df.columns if c != target_col]
        drop_cols = st.sidebar.multiselect(
            "Columns to drop (e.g., IDs / free text)",
            options=candidate_drops,
            default=[],
        )
    else:
        st.sidebar.info("Upload a tabular classification CSV to begin.")

saved_on_disk = list_saved_model_names(DEFAULT_MODELS_DIR)
st.sidebar.divider()
st.sidebar.caption(f"Saved pipelines on disk: {len(saved_on_disk)} / 5")


# ------------------------------------------------------------------------------
# Page 1: Dataset Selection & EDA
# ------------------------------------------------------------------------------
if page == "1. Dataset Selection & EDA":
    st.title("Dataset Selection & Exploratory Data Analysis")
    if df is None:
        st.info("Select the default Titanic dataset or upload a CSV file from the sidebar.")
        st.stop()

    eda = compute_eda_summary(df, target_col)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{eda['rows']:,}")
    col2.metric("Columns", f"{eda['columns']}")
    col3.metric("Missing Cells", f"{eda['total_missing_cells']:,}")
    col4.metric("Target Classes", f"{len(eda['class_balance'])}")

    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Column Schema & Missing Values")
    schema_df = pd.DataFrame(eda["missing_summary"])
    if is_titanic:
        schema_df["description"] = schema_df["column"].map(
            lambda c: TITANIC_FEATURE_DESCRIPTIONS.get(c, "")
        )
    st.dataframe(schema_df, use_container_width=True)

    st.subheader("Class Balance")
    cb_col1, cb_col2 = st.columns([1, 2])
    cb_df = pd.DataFrame(eda["class_balance"])
    with cb_col1:
        st.dataframe(cb_df, use_container_width=True, hide_index=True)
    with cb_col2:
        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(cb_df["class"], cb_df["count"], color=["#1b365d", "#d97706"][: len(cb_df)])
        ax.set_xlabel(f"Target: {target_col}")
        ax.set_ylabel("Count")
        ax.set_title("Target Class Distribution")
        for bar, pct in zip(bars, cb_df["percentage"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(cb_df["count"]) * 0.02,
                f"{int(bar.get_height())} ({pct}%)",
                ha="center",
                fontsize=9,
            )
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    if is_titanic:
        st.subheader("Key Titanic Visualizations")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.barplot(
                data=df, x="Sex", y="Survived", palette=["#1b365d", "#d97706"], ax=ax, errorbar=None
            )
            ax.set_title("Survival Rate by Sex")
            ax.set_ylabel("Survival Rate")
            ax.set_ylim(0, 1)
            for p in ax.patches:
                ax.annotate(
                    f"{p.get_height()*100:.1f}%",
                    (p.get_x() + p.get_width() / 2.0, p.get_height() + 0.02),
                    ha="center",
                    fontsize=9,
                )
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.barplot(
                data=df, x="Pclass", y="Survived", palette="Blues_d", ax=ax, errorbar=None
            )
            ax.set_title("Survival Rate by Passenger Class (Pclass)")
            ax.set_xlabel("Ticket Class (1 = First, 3 = Third)")
            ax.set_ylabel("Survival Rate")
            ax.set_ylim(0, 1)
            for p in ax.patches:
                ax.annotate(
                    f"{p.get_height()*100:.1f}%",
                    (p.get_x() + p.get_width() / 2.0, p.get_height() + 0.02),
                    ha="center",
                    fontsize=9,
                )
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        c3, c4 = st.columns(2)
        with c3:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.histplot(
                data=df.dropna(subset=["Age"]),
                x="Age",
                hue="Survived",
                bins=25,
                kde=True,
                palette=["#1b365d", "#d97706"],
                ax=ax,
            )
            ax.set_title("Age Distribution by Survival Status")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        with c4:
            numeric_df = df.select_dtypes(include=[np.number]).drop(
                columns=["PassengerId"], errors="ignore"
            )
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.heatmap(
                numeric_df.corr(),
                annot=True,
                fmt=".2f",
                cmap="Blues",
                square=True,
                ax=ax,
                cbar_kws={"shrink": 0.8},
            )
            ax.set_title("Numeric Feature Correlation Heatmap")
            st.pyplot(fig)
            plt.close(fig)
    else:
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] >= 2:
            st.subheader("Numeric Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="Blues", ax=ax)
            st.pyplot(fig)
            plt.close(fig)


# ------------------------------------------------------------------------------
# Page 2: Train or Load Models
# ------------------------------------------------------------------------------
elif page == "2. Train or Load Models":
    st.title("Train or Load Models")
    st.write(
        "Follows the strict evaluation protocol: **70% train / 30% test stratified split** "
        f"(`random_state={RANDOM_STATE}`), preprocessing fit **on the training set only**, "
        f"**{N_SPLITS}-fold stratified CV** on the training set, and **GridSearchCV** tuning."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Option A: Load Saved Models (No Retraining)")
        if saved_on_disk:
            st.success(f"Found {len(saved_on_disk)} saved model(s) in `models/`: {', '.join(saved_on_disk)}")
            if st.button("Load Saved Models & Results from Disk", type="primary"):
                loaded = load_results_json(DEFAULT_MODELS_DIR)
                if loaded:
                    st.session_state["results_payload"] = loaded
                    st.success("Loaded saved metrics and ready-to-predict pipelines without retraining.")
                else:
                    st.warning("`models/results.json` not found. Run `python train.py` or train live below.")
        else:
            st.info("No saved models found in `models/`. Run `python train.py` or train live using Option B.")

    with col_right:
        st.subheader("Option B: Train Live from UI")
        if df is None:
            st.warning("Upload a CSV dataset in the sidebar first.")
        else:
            selection = st.multiselect(
                "Choose model(s) to train & tune",
                options=MODEL_DISPLAY_ORDER,
                default=MODEL_DISPLAY_ORDER,
            )
            if st.button("Run Training, 5-Fold CV & Tuning", disabled=len(selection) == 0):
                try:
                    X, y, label_encoder, numeric_cols, categorical_cols = prepare_features_and_target(
                        df, target_col=target_col, drop_cols=drop_cols
                    )
                    class_labels = [str(c) for c in label_encoder.classes_]
                    X_train, X_test, y_train, y_test, cv = build_split_and_cv(X, y)

                    existing = _get_active_results()
                    models_results: Dict[str, Any] = dict(existing.get("models", {}))
                    # Reset previous results if switching dataset name
                    if existing.get("dataset", {}).get("name") != dataset_name:
                        models_results = {}

                    progress = st.progress(0)
                    status = st.empty()

                    for idx, name in enumerate(selection):
                        status.info(f"Training & tuning **{name}** ({idx + 1}/{len(selection)}) ...")
                        pipeline, metrics = train_and_evaluate_model(
                            model_name=name,
                            X_train=X_train,
                            X_test=X_test,
                            y_train=y_train,
                            y_test=y_test,
                            numeric_cols=numeric_cols,
                            categorical_cols=categorical_cols,
                            cv=cv,
                            class_labels=class_labels,
                        )
                        save_model_pipeline(pipeline, name, DEFAULT_MODELS_DIR)
                        models_results[name] = metrics
                        progress.progress((idx + 1) / len(selection))

                    best_summary = select_best_model(models_results)
                    class_display = (
                        {"0": "Did Not Survive (Drowned)", "1": "Survived"}
                        if is_titanic
                        else {str(c): str(c) for c in class_labels}
                    )
                    payload = {
                        "dataset": {
                            "name": dataset_name,
                            "source": str(DEFAULT_DATA_PATH) if is_titanic else "uploaded_csv",
                            "target_col": target_col,
                            "class_labels": class_labels,
                            "class_display": class_display,
                            "dropped_cols": drop_cols,
                            "numeric_cols": numeric_cols,
                            "categorical_cols": categorical_cols,
                            "n_rows": int(len(X)),
                            "n_train": int(len(X_train)),
                            "n_test": int(len(X_test)),
                            "test_size": TEST_SIZE,
                            "cv_folds": N_SPLITS,
                            "random_state": RANDOM_STATE,
                            "feature_schema": _extract_feature_schema(df, numeric_cols, categorical_cols),
                        },
                        "models": models_results,
                        "best_model": best_summary,
                    }
                    save_results_json(payload, DEFAULT_MODELS_DIR)
                    st.session_state["results_payload"] = payload
                    status.success(f"Completed training {len(selection)} model(s) and saved to `models/`.")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    # Display active model status & best hyperparameters
    active = _get_active_results()
    if active and active.get("models"):
        st.divider()
        st.subheader("Active Models & Best Hyperparameters")
        for name in MODEL_DISPLAY_ORDER:
            if name not in active["models"]:
                continue
            m = active["models"][name]
            with st.expander(
                f"{name}  —  Test F1: {m['test']['f1']:.4f}  |  CV F1: {m['tuned_cv']['f1_mean']:.4f} ± {m['tuned_cv']['f1_std']:.4f}",
                expanded=False,
            ):
                st.json(m["best_params"])
                st.caption(f"Trained at: {m.get('trained_at', 'n/a')} · Family: {m['family']}")


# ------------------------------------------------------------------------------
# Page 3: Evaluation & Comparison
# ------------------------------------------------------------------------------
elif page == "3. Evaluation & Comparison":
    st.title("Evaluation & Model Comparison")
    active = _get_active_results()
    if not active or not active.get("models"):
        st.info("No evaluated models yet. Go to **Train or Load Models** to load saved models or train live.")
        st.stop()

    models_results = active["models"]
    best = active["best_model"]
    ds_meta = active["dataset"]

    st.success(
        f"**Best Model: {best['model_name']}** — {best['justification']}"
    )
    st.caption(
        f"Dataset: {ds_meta['name']} · Train: {ds_meta['n_train']} rows (70%) · "
        f"Test: {ds_meta['n_test']} rows (30%) · {ds_meta['cv_folds']}-fold Stratified CV · Seed: {ds_meta['random_state']}"
    )

    st.subheader("CV vs. Test Side-by-Side Table")
    comp_df = build_comparison_dataframe(models_results)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("CV F1 vs. Test F1 Comparison Chart")
    chart_names = [n for n in MODEL_DISPLAY_ORDER if n in models_results]
    cv_f1 = [models_results[n]["tuned_cv"]["f1_mean"] for n in chart_names]
    cv_err = [models_results[n]["tuned_cv"]["f1_std"] for n in chart_names]
    test_f1 = [models_results[n]["test"]["f1"] for n in chart_names]

    x = np.arange(len(chart_names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w / 2, cv_f1, width=w, yerr=cv_err, capsize=4, label="5-Fold CV F1 (mean ± std)", color="#1b365d")
    ax.bar(x + w / 2, test_f1, width=w, label="Untouched 30% Test F1", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(chart_names, rotation=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-Score")
    ax.set_title("Cross-Validation vs. Test F1-Score Across All Models")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("ROC Curves (All Models Overlaid)")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    has_roc = False
    for name in chart_names:
        roc = models_results[name]["roc_curve"]
        if roc.get("fpr") and roc.get("tpr"):
            has_roc = True
            ax.plot(roc["fpr"], roc["tpr"], lw=2, label=f"{name} (AUC = {roc['auc']:.3f})")
    if has_roc:
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Chance (0.500)")
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        ax.set_title("ROC Curve Comparison on Untouched 30% Test Set")
        ax.legend(loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
    else:
        st.info("ROC curve overlay is displayed for binary classification datasets.")
    plt.close(fig)

    st.subheader("Per-Model Confusion Matrix & Feature Importance")
    inspect_name = st.selectbox(
        "Inspect model",
        options=chart_names,
        index=chart_names.index(best["model_name"]) if best["model_name"] in chart_names else 0,
    )
    inspected = models_results[inspect_name]
    cm_col, fi_col = st.columns(2)

    with cm_col:
        cm = np.array(inspected["confusion_matrix"])
        labels = ds_meta["class_labels"]
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix — {inspect_name}")
        st.pyplot(fig)
        plt.close(fig)

    with fi_col:
        fi = inspected["feature_importance"]
        fi_df = pd.DataFrame(fi["features"]).head(10)
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.barh(fi_df["feature"][::-1], fi_df["importance"][::-1], color="#1b365d")
        ax.set_xlabel("Normalized Importance")
        ax.set_title(f"{inspect_name}\n({fi['method']})")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Feature Explanations**")
    st.dataframe(
        pd.DataFrame(fi["features"])[["feature", "importance", "explanation"]],
        use_container_width=True,
        hide_index=True,
    )


# ------------------------------------------------------------------------------
# Page 4: Real-Time Prediction
# ------------------------------------------------------------------------------
elif page == "4. Real-Time Prediction":
    st.title("Real-Time Prediction")
    active = _get_active_results()
    available_models = list_saved_model_names(DEFAULT_MODELS_DIR)

    if not active or not available_models:
        st.info("Train or load at least one model first on the **Train or Load Models** page.")
        st.stop()

    ds_meta = active["dataset"]
    best_name = active.get("best_model", {}).get("model_name", available_models[0])
    default_idx = available_models.index(best_name) if best_name in available_models else 0

    selected_model = st.selectbox("Select saved model (loaded without retraining)", available_models, index=default_idx)
    pipeline = load_model_pipeline(selected_model, DEFAULT_MODELS_DIR)
    if pipeline is None:
        st.error(f"Could not find saved pipeline for {selected_model}.")
        st.stop()

    schema = ds_meta["feature_schema"]
    feature_order = ds_meta["numeric_cols"] + ds_meta["categorical_cols"]

    st.subheader("Passenger / Sample Feature Inputs")
    with st.form("prediction_form"):
        cols = st.columns(2)
        user_inputs: Dict[str, Any] = {}
        for i, feat in enumerate(feature_order):
            meta = schema[feat]
            with cols[i % 2]:
                if meta["type"] == "numeric":
                    min_v = float(meta["min"])
                    max_v = float(meta["max"])
                    med_v = float(meta["median"])
                    if meta.get("is_int"):
                        user_inputs[feat] = st.number_input(
                            feat, min_value=int(min_v), max_value=int(max_v), value=int(round(med_v)), step=1
                        )
                    else:
                        user_inputs[feat] = st.number_input(
                            feat, min_value=min_v, max_value=max_v, value=round(med_v, 2), step=0.5
                        )
                else:
                    options = meta["options"]
                    default_opt = meta["mode"]
                    opt_idx = options.index(default_opt) if default_opt in options else 0
                    user_inputs[feat] = st.selectbox(feat, options=options, index=opt_idx)

        submitted = st.form_submit_button("Predict Outcome", type="primary")

    if submitted:
        input_df = pd.DataFrame([user_inputs])
        pred_idx = int(pipeline.predict(input_df)[0])
        class_labels = ds_meta["class_labels"]
        class_display = ds_meta.get("class_display", {})
        pred_raw = str(class_labels[pred_idx])
        pred_label = class_display.get(pred_raw, pred_raw)

        st.divider()
        res_col1, res_col2 = st.columns([1, 1.3])
        with res_col1:
            st.metric("Predicted Class", pred_label)
            if hasattr(pipeline, "predict_proba"):
                probs = pipeline.predict_proba(input_df)[0]
                for lbl, p in zip(class_labels, probs):
                    pretty = class_display.get(str(lbl), str(lbl))
                    st.write(f"- **{pretty}:** {p * 100:.2f}%")

        with res_col2:
            if hasattr(pipeline, "predict_proba"):
                probs = pipeline.predict_proba(input_df)[0]
                labels_pretty = [class_display.get(str(l), str(l)) for l in class_labels]
                fig, ax = plt.subplots(figsize=(5.5, 2.8))
                colors = ["#dc2626", "#16a34a"] if len(probs) == 2 else "#1b365d"
                bars = ax.barh(labels_pretty, probs * 100.0, color=colors)
                ax.set_xlim(0, 100)
                ax.set_xlabel("Probability (%)")
                ax.set_title(f"Class Probabilities ({selected_model})")
                for bar, p in zip(bars, probs):
                    ax.text(
                        min(p * 100.0 + 2, 85),
                        bar.get_y() + bar.get_height() / 2,
                        f"{p * 100:.1f}%",
                        va="center",
                        fontsize=10,
                    )
                ax.spines[["top", "right"]].set_visible(False)
                st.pyplot(fig)
                plt.close(fig)
