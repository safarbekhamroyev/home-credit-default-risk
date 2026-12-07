"""
End-to-End Home Credit Default Risk Training, Ensembling & Evaluation Pipeline.
Auto-detects full Kaggle CSVs in `data/raw/` (application_train.csv, application_test.csv)
or runs seamlessly on `data/application_train_sample.csv` & `data/application_test_sample.csv`.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score, precision_score,
    recall_score, log_loss, brier_score_loss
)
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

from features import engineer_features, aggregate_relational_tables


def load_datasets(data_dir: str):
    raw_train = os.path.join(data_dir, "raw", "application_train.csv")
    raw_test = os.path.join(data_dir, "raw", "application_test.csv")

    if os.path.exists(raw_train) and os.path.exists(raw_test):
        print(f"[INFO] Loading full Kaggle dataset from {os.path.join(data_dir, 'raw')}...")
        train_df = pd.read_csv(raw_train)
        test_df = pd.read_csv(raw_test)
        rel_agg = aggregate_relational_tables(os.path.join(data_dir, "raw"))
        if rel_agg is not None:
            print(f"[INFO] Merging relational bureau/previous/installment features: {rel_agg.shape}")
            train_df = train_df.merge(rel_agg, on="SK_ID_CURR", how="left")
            test_df = test_df.merge(rel_agg, on="SK_ID_CURR", how="left")
    else:
        print(f"[INFO] Loading benchmark dataset from {data_dir}...")
        train_df = pd.read_csv(os.path.join(data_dir, "application_train_sample.csv"))
        test_df = pd.read_csv(os.path.join(data_dir, "application_test_sample.csv"))

    return train_df, test_df


def run_pipeline(data_dir: str = "data", output_dir: str = "outputs", n_splits: int = 5):
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    train_df, test_df = load_datasets(data_dir)

    train_fe = engineer_features(train_df)
    test_fe = engineer_features(test_df)

    feature_cols = [c for c in train_fe.columns if c not in ["SK_ID_CURR", "TARGET"]]
    cat_cols = train_fe[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X = train_fe[feature_cols].copy()
    y = train_fe["TARGET"].values
    X_test = test_fe[feature_cols].copy()

    for c in cat_cols:
        X[c] = X[c].astype("category")
        X_test[c] = X_test[c].astype("category")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_hgb1, oof_hgb2, oof_et, oof_lr = [np.zeros(len(X)) for _ in range(4)]
    test_hgb1, test_hgb2, test_et, test_lr = [np.zeros(len(X_test)) for _ in range(4)]

    cat_indices = [X.columns.get_loc(c) for c in cat_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])

    last_fold_model, last_val_idx = None, None

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        # Model 1: Regularized Gradient Boosting (Leaf-31)
        m1 = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.035, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=2.5,
            categorical_features=cat_indices, random_state=42 + fold
        )
        m1.fit(X_tr, y_tr)
        oof_hgb1[va_idx] = m1.predict_proba(X_va)[:, 1]
        test_hgb1 += m1.predict_proba(X_test)[:, 1] / n_splits

        # Model 2: High-Capacity Gradient Boosting (Leaf-63)
        m2 = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.025, max_leaf_nodes=63,
            min_samples_leaf=60, l2_regularization=5.0,
            categorical_features=cat_indices, random_state=142 + fold
        )
        m2.fit(X_tr, y_tr)
        oof_hgb2[va_idx] = m2.predict_proba(X_va)[:, 1]
        test_hgb2 += m2.predict_proba(X_test)[:, 1] / n_splits

        # Preprocess for ExtraTrees & Logistic Regression
        X_tr_enc = preprocessor.fit_transform(X_tr)
        X_va_enc = preprocessor.transform(X_va)
        X_te_enc = preprocessor.transform(X_test)

        # Model 3: ExtraTrees Ensemble
        m3 = ExtraTreesClassifier(
            n_estimators=200, max_depth=14, min_samples_leaf=15,
            n_jobs=-1, random_state=242 + fold
        )
        m3.fit(X_tr_enc, y_tr)
        oof_et[va_idx] = m3.predict_proba(X_va_enc)[:, 1]
        test_et += m3.predict_proba(X_te_enc)[:, 1] / n_splits

        # Model 4: L2-Regularized Logistic Regression
        m4 = LogisticRegression(C=0.2, max_iter=500)
        m4.fit(X_tr_enc, y_tr)
        oof_lr[va_idx] = m4.predict_proba(X_va_enc)[:, 1]
        test_lr += m4.predict_proba(X_te_enc)[:, 1] / n_splits

        print(f"Fold {fold}/{n_splits} | HistGB-31 AUC: {roc_auc_score(y_va, oof_hgb1[va_idx]):.5f}")
        if fold == n_splits:
            last_fold_model = m1
            last_val_idx = va_idx

    # Weighted Out-of-Fold Ensemble Blend
    oof_blend = 0.45 * oof_hgb1 + 0.35 * oof_hgb2 + 0.12 * oof_et + 0.08 * oof_lr
    test_blend = 0.45 * test_hgb1 + 0.35 * test_hgb2 + 0.12 * test_et + 0.08 * test_lr

    precisions, recalls, thresholds = precision_recall_curve(y, oof_blend)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = int(np.argmax(f1_scores))
    best_thresh = float(thresholds[best_idx])
    oof_preds_bin = (oof_blend >= best_thresh).astype(int)

    metrics = {
        "LogisticRegression_OOF_AUC": round(float(roc_auc_score(y, oof_lr)), 5),
        "ExtraTrees_OOF_AUC": round(float(roc_auc_score(y, oof_et)), 5),
        "HistGB_Depth31_OOF_AUC": round(float(roc_auc_score(y, oof_hgb1)), 5),
        "HistGB_Depth63_OOF_AUC": round(float(roc_auc_score(y, oof_hgb2)), 5),
        "Ensemble_Blend_OOF_AUC": round(float(roc_auc_score(y, oof_blend)), 5),
        "Ensemble_PR_AUC": round(float(average_precision_score(y, oof_blend)), 5),
        "Ensemble_LogLoss": round(float(log_loss(y, oof_blend)), 5),
        "Ensemble_BrierScore": round(float(brier_score_loss(y, oof_blend)), 5),
        "Optimal_Decision_Threshold": round(best_thresh, 4),
        "Optimal_F1_Score": round(float(f1_score(y, oof_preds_bin)), 4),
        "Precision_at_Opt_Threshold": round(float(precision_score(y, oof_preds_bin)), 4),
        "Recall_at_Opt_Threshold": round(float(recall_score(y, oof_preds_bin)), 4),
        "Num_Original_Features": len(train_df.columns) - 2,
        "Num_Total_Features_After_FE": len(feature_cols),
        "Train_Rows": len(train_df),
        "Test_Rows": len(test_df),
        "Default_Positive_Rate": round(float(y.mean()), 5)
    }

    with open(os.path.join(output_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame({"SK_ID_CURR": test_df["SK_ID_CURR"], "TARGET": np.round(test_blend, 6)}).to_csv(
        os.path.join(output_dir, "submission.csv"), index=False
    )
    pd.DataFrame({
        "SK_ID_CURR": train_df["SK_ID_CURR"],
        "TARGET_ACTUAL": y,
        "PRED_PROB_ENSEMBLE": np.round(oof_blend, 6),
        "PRED_CLASS_OPT_THRESH": oof_preds_bin
    }).to_csv(os.path.join(output_dir, "oof_predictions.csv"), index=False)

    perm = permutation_importance(
        last_fold_model, X.iloc[last_val_idx], y[last_val_idx],
        n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False)
    imp_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)

    print("\n[SUCCESS] Pipeline complete. Ensemble OOF ROC-AUC:", metrics["Ensemble_Blend_OOF_AUC"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Home Credit Default Risk Ensemble")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to data directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Path to output directory")
    parser.add_argument("--folds", type=int, default=5, help="Number of StratifiedKFold splits")
    args = parser.parse_args()
    run_pipeline(data_dir=args.data_dir, output_dir=args.output_dir, n_splits=args.folds)
