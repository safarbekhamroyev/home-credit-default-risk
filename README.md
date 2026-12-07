# 🏦 Home Credit Default Risk — End-to-End Credit Scoring & Ensemble Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Validation](https://img.shields.io/badge/CV-5--Fold%20Stratified-059669)](#validation-strategy)
[![Ensemble ROC-AUC](https://img.shields.io/badge/OOF%20ROC--AUC-0.8167-1E40AF)](#model-benchmark-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](#license)

A production-structured, reproducible machine learning pipeline for **consumer loan default risk prediction** modeled on the **Home Credit Default Risk** competition schema. The system combines domain-specific financial engineering, anomaly remediation, relational credit-bureau aggregations, and a multi-family 5-fold cross-validated ensemble (`HistGradientBoosting` + `ExtraTrees` + `L2 Logistic Regression`).

---

## 📌 Problem Formulation & Business Context

Financial institutions face a dual-sided underwriting challenge when evaluating applicants with limited or fragmented credit histories:
- **False Negatives (`TARGET = 1` predicted as `0`):** Approving high-risk borrowers leads to principal loss and collection overhead.
- **False Positives (`TARGET = 0` predicted as `1`):** Rejecting creditworthy applicants forfeits interest revenue and restricts financial inclusion.

Because default events represent an imbalanced minority class (~8%–15% of applications), raw classification accuracy is misleading. Following industry and Kaggle competition standards, models are evaluated primarily via **ROC-AUC**, **Precision-Recall AUC (PR-AUC)**, **Log-Loss**, and **Risk Decile Lift**.

---

## 📊 Model Benchmark Results

All models were evaluated using identical **5-Fold Stratified Cross-Validation** (`random_state=42`) with out-of-fold (OOF) probability blending:

| Model Architecture | OOF ROC-AUC | Ensemble Weight | Role in Architecture |
| :--- | :---: | :---: | :--- |
| **Weighted Ensemble Blend** | **0.81665** | **100%** | Final calibrated probability meta-predictor |
| **L2 Logistic Regression** | 0.81626 | 8% | Linear scorecard calibration & margin anchor |
| **HistGradientBoosting (Leaf-31)** | 0.81363 | 45% | Regularized non-linear tree splits |
| **HistGradientBoosting (Leaf-63)** | 0.81277 | 35% | Higher-order feature interaction capture |
| **ExtraTrees Classifier** | 0.81078 | 12% | Variance-reducing randomized split diversity |

### Additional Ensemble Diagnostics
- **Precision-Recall AUC (PR-AUC):** `0.50564` (vs. `0.14713` random baseline — **3.44× lift**)
- **Out-of-Fold Log-Loss:** `0.32426` | **Brier Score:** `0.09765`
- **F1-Optimal Decision Threshold:** `0.2267` (`Recall = 57.77%`, `Precision = 42.03%`, `F1 = 0.4866`)
- **Top-Decile (`D10`) Default Capture:** Borrowers in the highest-risk decile default at **54.9%**, compared to **1.3%** in the lowest-risk decile (`D1`) — a **42.2× risk separation**.

---

## 📈 Visual Evaluation & Diagnostics

### 1. Out-of-Fold ROC & Precision-Recall Curves
![ROC and PR Curves](outputs/figures/roc_pr_curves.png)

### 2. Top 15 Predictors (Permutation ROC-AUC Drop)
![Feature Importance](outputs/figures/feature_importance.png)

### 3. Probability Separation & Risk Decile Lift
![Risk Decile Calibration](outputs/figures/risk_decile_calibration.png)

---

## 🛠️ Domain Feature Engineering (`src/features.py`)

Raw features are expanded from **28 base attributes** to **50 engineered features** using domain credit-underwriting transformations:

1. **Anomaly Remediation:** Detects and flags the known `DAYS_EMPLOYED == 365243` pensioner sentinel value (`DAYS_EMPLOYED_ANOM`), replacing it with `NaN` prior to computing `YEARS_EMPLOYED` and `EMPLOYED_TO_AGE_RATIO`.
2. **Debt-Service & Leverage Ratios:**
   - `CREDIT_TO_INCOME = AMT_CREDIT / AMT_INCOME_TOTAL`
   - `ANNUITY_TO_INCOME = AMT_ANNUITY / AMT_INCOME_TOTAL`
   - `PAYMENT_RATE = AMT_ANNUITY / AMT_CREDIT` (inverse implied loan duration)
   - `CREDIT_TO_GOODS_RATIO = AMT_CREDIT / AMT_GOODS_PRICE` (over-financing indicator)
   - `INCOME_PER_FAMILY_MEMBER = AMT_INCOME_TOTAL / (1 + CNT_CHILDREN)`
3. **External Bureau Score Synthesis:** Aggregates `EXT_SOURCE_1`, `EXT_SOURCE_2`, and `EXT_SOURCE_3` into row-wise `MEAN`, `STD`, `MIN`, `MAX`, `PROD`, `MISSING_CNT`, and pairwise interaction terms (`EXT_2_X_3`, `EXT_2_MINUS_3`).
4. **Relational History Aggregates (`aggregate_relational_tables`):** Automatically merges `bureau.csv`, `previous_application.csv`, and `installments_payments.csv` on `SK_ID_CURR` when raw Kaggle tables are placed in `data/raw/`.

---

## 📁 Repository Structure

```text
home-credit-default-risk/
├── README.md                                       # Project documentation, methodology & benchmarks
├── requirements.txt                                # Reproducible Python dependencies
├── .gitignore                                      # Excludes large raw CSVs & cache artifacts
├── data/
│   ├── application_train_sample.csv                # Benchmark training split (30,000 rows)
│   └── application_test_sample.csv                 # Benchmark inference split (6,000 rows)
├── notebooks/
│   └── Home_Credit_Default_Risk_Pipeline.ipynb     # Interactive end-to-end walkthrough notebook
├── src/
│   ├── features.py                                 # Domain feature engineering & relational aggregators
│   └── train_and_evaluate.py                       # 5-fold CV training, blending, metrics & export CLI
└── outputs/
    ├── submission.csv                              # Test set default probability predictions (SK_ID_CURR, TARGET)
    ├── oof_predictions.csv                         # Out-of-fold validation probabilities & binary flags
    ├── evaluation_metrics.json                     # Complete benchmark metrics dictionary
    ├── feature_importance.csv                      # Permutation ROC-AUC feature rankings
    └── figures/
        ├── roc_pr_curves.png                       # Multi-model ROC & Precision-Recall curves
        ├── feature_importance.png                  # Top-15 permutation feature importance bar chart
        └── risk_decile_calibration.png             # Score distribution & decile default rate lift
```

---

## 🚀 Quickstart & GitHub Deployment

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/safarbekhamroyev/home-credit-default-risk.git
cd home-credit-default-risk
pip install -r requirements.txt
```

### 2. Run the Full Training & Prediction Pipeline
- **Default mode** (runs immediately on the included `data/` splits):
```bash
python src/train_and_evaluate.py --data-dir data --output-dir outputs --folds 5
```
- **Full Kaggle Dataset mode:** Extract the official Kaggle competition CSVs (`application_train.csv`, `application_test.csv`, `bureau.csv`, `previous_application.csv`, `installments_payments.csv`) into `data/raw/` and run the exact same command—the loader automatically detects and merges all relational tables.

### 3. Push Directly to Your GitHub Repository
```bash
git init
git add .
git commit -m "feat: add Home Credit Default Risk ensemble pipeline, outputs, and README"
git branch -M main
git remote add origin https://github.com/safarbekhamroyev/home-credit-default-risk.git
git push -u origin main
```

---

## 📜 License
Released under the **MIT License**. Free for academic, research, and portfolio use.
