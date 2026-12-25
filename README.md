# Interactive Machine Learning System — Titanic Survival Prediction

An interactive web-based Machine Learning system built with **Streamlit** for the **Machine Learning (10672311)** course at An-Najah National University (Fall 2026).

## Live Demo
- **Deployed App:** `[https://titanic-ml-project-bna5swxbpxgc5hkynzrykb.streamlit.app]`

## Features
- **Dataset Selection & EDA:** Use the built-in Titanic dataset (`data/titanic.csv`, 891 rows x 12 columns) or upload any custom CSV file. Inspect missing values, class balance, and visualizations.
- **Train or Load Models:** Load all 5 pre-trained pipelines from `models/` without retraining, or retrain interactively.
- **Evaluation & Comparison:** Compare all 5 models side-by-side (5-fold Stratified CV vs. 30% Test set), inspect Confusion Matrix, ROC Curve (AUC), and Feature Importance.
- **Real-Time Prediction:** Enter passenger details and get instant survival predictions and class probabilities.

## Models Compared
1. Naive Bayes (`GaussianNB`)
2. Decision Tree (`DecisionTreeClassifier`)
3. Random Forest (`RandomForestClassifier`)
4. XGBoost (`XGBClassifier`)
5. Support Vector Machine (`SVC`)

## Evaluation Protocol
- **Split:** 70% Training (623 rows) / 30% Testing (268 rows), stratified by class (`random_state=42`).
- **Preprocessing:** Missing value imputation, `StandardScaler` (numeric), and `OneHotEncoder` (categorical) inside a `ColumnTransformer` + `Pipeline` fit on the training set only.
- **Cross-Validation & Tuning:** 5-fold Stratified CV with hyperparameter tuning on the training set only.
- **Saved Results (30% Test Set):**

| Model | CV Accuracy (mean ± std) | CV F1 (mean ± std) | Test Accuracy | Test F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Bayes | 0.7866 ± 0.0383 | 0.7213 ± 0.0491 | 0.8060 | 0.7451 | 0.8336 |
| Decision Tree | 0.8073 ± 0.0151 | 0.7362 ± 0.0255 | 0.7799 | 0.6911 | 0.7675 |
| Random Forest | 0.8363 ± 0.0269 | 0.7670 ± 0.0391 | 0.8097 | 0.7213 | 0.8634 |
| XGBoost | 0.8299 ± 0.0247 | 0.7644 ± 0.0343 | 0.8097 | 0.7330 | 0.8355 |
| SVM | 0.8379 ± 0.0265 | 0.7703 ± 0.0415 | 0.8060 | 0.7292 | 0.8391 |

## How to Run Locally (Python 3.12 recommended)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train.py
streamlit run app.py
