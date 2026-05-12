"""
model.py — Model training pipeline for the Financial Fraud Detection System.

Usage:
    python backend/model.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, fbeta_score,
)
from xgboost import XGBClassifier

from preprocess import FraudPreprocessor

RANDOM_SEED = 42
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "paysim_synthetic_fraud_dataset.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "backend", "fraud_model.joblib")
PREPROCESSOR_PATH = os.path.join(PROJECT_ROOT, "backend", "fraud_preprocessor.joblib")
METRICS_PATH = os.path.join(PROJECT_ROOT, "backend", "model_metrics.json")


def load_dataset(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at '{filepath}'.")
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df):,} rows | columns: {list(df.columns)}")
    print(f"  Fraud_Label distribution: {df['Fraud_Label'].value_counts().to_dict()}")
    return df


def train_models(df: pd.DataFrame, preprocessor: FraudPreprocessor):
    print("\n[2/4] Splitting data BEFORE preprocessing (no leakage) ...")
    df_train, df_test = train_test_split(
        df, test_size=0.20, stratify=df["Fraud_Label"], random_state=RANDOM_SEED
    )
    print(f"  Train: {len(df_train):,} | Test: {len(df_test):,}")

    print("\n[3/4] Fitting preprocessor on train set only ...")
    preprocessor.fit(df_train)
    X_train, y_train = preprocessor.transform_df(df_train)
    X_test, y_test   = preprocessor.transform_df(df_test)

    # Class weight ratio for XGBoost
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12,
            random_state=RANDOM_SEED, n_jobs=-1, class_weight="balanced"
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            random_state=RANDOM_SEED, eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
        ),
    }

    metrics = {}
    trained_models = {}

    print("\n[4/4] Training & evaluating models ...\n")
    print("=" * 65)

    for name, clf in classifiers.items():
        print(f"\n- {name}")
        clf.fit(X_train, y_train)

        y_proba = clf.predict_proba(X_test)[:, 1]

        # Find threshold that maximises F2 (recall-weighted)
        best_f2, best_t = 0.0, 0.5
        for t in np.arange(0.02, 0.98, 0.02):
            score = fbeta_score(y_test, (y_proba >= t).astype(int), beta=2, average="binary", zero_division=0)
            if score > best_f2:
                best_f2 = score
                best_t  = t

        y_pred = (y_proba >= best_t).astype(int)
        f1  = f1_score(y_test, y_pred, average="binary", zero_division=0)
        f2  = best_f2
        auc = roc_auc_score(y_test, y_proba)

        metrics[name] = {
            "f1": round(f1, 4), "f2": round(f2, 4),
            "auc": round(auc, 4), "best_thresh": round(float(best_t), 4)
        }
        trained_models[name] = clf

        print(f"  F1-Score : {f1:.4f} (at threshold {best_t:.2f})")
        print(f"  F2-Score : {f2:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
        print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    print("\n" + "=" * 65)
    print(f"{'Model':<25} {'F1-Score':>10} {'F2-Score':>10} {'ROC-AUC':>10}")
    print("-" * 55)
    for name, m in metrics.items():
        print(f"{name:<25} {m['f1']:>10.4f} {m['f2']:>10.4f} {m['auc']:>10.4f}")
    print("=" * 65)

    best_name = max(metrics, key=lambda n: metrics[n]["auc"])
    print(f"\n[BEST] Best model: {best_name}  (AUC={metrics[best_name]['auc']:.4f})")

    return trained_models[best_name], metrics


def save_artifacts(model, preprocessor, metrics):
    joblib.dump(model, MODEL_PATH)
    print(f"\n  Model saved        -> {MODEL_PATH}")
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"  Preprocessor saved -> {PREPROCESSOR_PATH}")
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved      -> {METRICS_PATH}")


if __name__ == "__main__":
    print("=" * 65)
    print("  Financial Fraud Detection — Model Training Pipeline v3")
    print("=" * 65)

    print("\n[1/4] Loading dataset ...")
    df = load_dataset(DATA_PATH)

    preprocessor = FraudPreprocessor()
    best_model, metrics = train_models(df, preprocessor)

    print("\nSaving artifacts ...")
    save_artifacts(best_model, preprocessor, metrics)

    print("\n[DONE] Pipeline complete.")
