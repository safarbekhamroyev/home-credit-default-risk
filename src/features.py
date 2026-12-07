"""
Domain-Driven Feature Engineering for Home Credit Default Risk.
Handles anomaly repair (DAYS_EMPLOYED = 365243), debt-to-income ratios,
annuity burden, external credit bureau aggregations, and relational table ratios.
"""

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific credit risk features from raw application & relational data."""
    d = df.copy()

    # 1. Employment & Demographic Age Features (Fix 365243 Pensioner Anomaly)
    if "DAYS_EMPLOYED" in d.columns:
        d["DAYS_EMPLOYED_ANOM"] = (d["DAYS_EMPLOYED"] == 365243).astype(int)
        d["DAYS_EMPLOYED_CLEAN"] = d["DAYS_EMPLOYED"].replace(365243, np.nan)
        d["YEARS_EMPLOYED"] = -d["DAYS_EMPLOYED_CLEAN"] / 365.25

    if "DAYS_BIRTH" in d.columns:
        d["AGE_YEARS"] = -d["DAYS_BIRTH"] / 365.25
        if "YEARS_EMPLOYED" in d.columns:
            d["EMPLOYED_TO_AGE_RATIO"] = d["YEARS_EMPLOYED"] / (d["AGE_YEARS"] + 1e-5)

    # 2. Financial Leverage & Debt-Service Ratios
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(d.columns):
        d["CREDIT_TO_INCOME"] = d["AMT_CREDIT"] / (d["AMT_INCOME_TOTAL"] + 1.0)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(d.columns):
        d["ANNUITY_TO_INCOME"] = d["AMT_ANNUITY"] / (d["AMT_INCOME_TOTAL"] + 1.0)
    if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(d.columns):
        d["PAYMENT_RATE"] = d["AMT_ANNUITY"] / (d["AMT_CREDIT"] + 1.0)
        d["ESTIMATED_LOAN_TERM_MONTHS"] = d["AMT_CREDIT"] / (d["AMT_ANNUITY"] + 1.0)
    if {"AMT_CREDIT", "AMT_GOODS_PRICE"}.issubset(d.columns):
        d["CREDIT_TO_GOODS_RATIO"] = d["AMT_CREDIT"] / (d["AMT_GOODS_PRICE"] + 1.0)
        d["GOODS_PRICE_DIFF"] = d["AMT_CREDIT"] - d["AMT_GOODS_PRICE"]
    if {"AMT_INCOME_TOTAL", "CNT_CHILDREN"}.issubset(d.columns):
        d["INCOME_PER_FAMILY_MEMBER"] = d["AMT_INCOME_TOTAL"] / (1.0 + d["CNT_CHILDREN"])

    # 3. External Credit Bureau Aggregations & Non-Linear Interactions
    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in d.columns]
    if len(ext_cols) >= 2:
        d["EXT_SOURCES_MEAN"] = d[ext_cols].mean(axis=1)
        d["EXT_SOURCES_STD"] = d[ext_cols].std(axis=1)
        d["EXT_SOURCES_MIN"] = d[ext_cols].min(axis=1)
        d["EXT_SOURCES_MAX"] = d[ext_cols].max(axis=1)
        d["EXT_SOURCES_PROD"] = d[ext_cols].fillna(0.5).prod(axis=1)
        d["EXT_SOURCES_MISSING_CNT"] = d[ext_cols].isna().sum(axis=1)
        if {"EXT_SOURCE_2", "EXT_SOURCE_3"}.issubset(d.columns):
            d["EXT_2_X_3"] = d["EXT_SOURCE_2"] * d["EXT_SOURCE_3"]
            d["EXT_2_MINUS_3"] = d["EXT_SOURCE_2"] - d["EXT_SOURCE_3"]

    # 4. Relational Credit Bureau & Previous Application Ratios
    if {"BUREAU_ACTIVE_COUNT", "BUREAU_LOAN_COUNT"}.issubset(d.columns):
        d["BUREAU_ACTIVE_RATIO"] = d["BUREAU_ACTIVE_COUNT"] / (d["BUREAU_LOAN_COUNT"] + 1.0)
    if {"PREV_REFUSED_COUNT", "PREV_APP_COUNT"}.issubset(d.columns):
        d["PREV_REFUSAL_RATIO"] = d["PREV_REFUSED_COUNT"] / (d["PREV_APP_COUNT"] + 1.0)

    return d


def aggregate_relational_tables(data_dir: str) -> pd.DataFrame | None:
    """
    If full Kaggle relational CSVs (bureau.csv, previous_application.csv,
    installments_payments.csv) exist in `data_dir`, aggregate them by SK_ID_CURR.
    """
    import os
    bureau_path = os.path.join(data_dir, "bureau.csv")
    prev_path = os.path.join(data_dir, "previous_application.csv")
    inst_path = os.path.join(data_dir, "installments_payments.csv")

    agg_frames = []
    if os.path.exists(bureau_path):
        b = pd.read_csv(bureau_path)
        b_agg = b.groupby("SK_ID_CURR").agg(
            BUREAU_LOAN_COUNT=("SK_ID_BUREAU", "count"),
            BUREAU_ACTIVE_COUNT=("CREDIT_ACTIVE", lambda s: (s == "Active").sum()),
            BUREAU_OVERDUE_DAYS_MAX=("CREDIT_DAY_OVERDUE", "max"),
            BUREAU_AMT_CREDIT_SUM=("AMT_CREDIT_SUM", "sum"),
            BUREAU_AMT_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
        ).reset_index()
        agg_frames.append(b_agg)

    if os.path.exists(prev_path):
        p = pd.read_csv(prev_path)
        p_agg = p.groupby("SK_ID_CURR").agg(
            PREV_APP_COUNT=("SK_ID_PREV", "count"),
            PREV_REFUSED_COUNT=("NAME_CONTRACT_STATUS", lambda s: (s == "Refused").sum()),
            PREV_APPROVED_COUNT=("NAME_CONTRACT_STATUS", lambda s: (s == "Approved").sum()),
            PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        ).reset_index()
        agg_frames.append(p_agg)

    if os.path.exists(inst_path):
        ins = pd.read_csv(inst_path)
        ins["IS_LATE"] = (ins["DAYS_ENTRY_PAYMENT"] > ins["DAYS_INSTALMENT"]).astype(int)
        ins_agg = ins.groupby("SK_ID_CURR").agg(
            INSTALLMENT_LATE_RATIO=("IS_LATE", "mean"),
            INSTALLMENT_COUNT=("NUM_INSTALMENT_NUMBER", "count"),
        ).reset_index()
        agg_frames.append(ins_agg)

    if not agg_frames:
        return None

    merged = agg_frames[0]
    for df_next in agg_frames[1:]:
        merged = merged.merge(df_next, on="SK_ID_CURR", how="outer")
    return merged
