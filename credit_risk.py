"""Shared code for training and serving the credit risk model.

Everything that turns a raw applicant row into a prediction lives in one sklearn
Pipeline built here, so the training script and the Streamlit app can't drift apart.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             fbeta_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "german_credit_data.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "credit_pipeline.pkl"
META_PATH = MODELS_DIR / "model_meta.json"

NUMERIC = ["Age", "Job", "Credit amount", "Duration"]
CATEGORICAL = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Risk"  # 1 = bad (positive class), 0 = good
RANDOM_STATE = 42


def load_data(path=DATA_PATH):
    """Return (X, y). Missing account info becomes its own 'Unknown' category."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    for col in ["Saving accounts", "Checking account"]:
        df[col] = df[col].fillna("Unknown")
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip()
    y = df[TARGET].str.strip().map({"good": 0, "bad": 1})
    keep = y.notna()
    return df.loc[keep, FEATURES], y[keep].astype(int)


def make_preprocessor(scale=False):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def make_models(pos_weight):
    """Candidate pipelines. All take the raw feature DataFrame."""
    def pipe(clf, scale=False):
        return Pipeline([("prep", make_preprocessor(scale)), ("clf", clf)])

    return {
        "Dummy (prior)": pipe(DummyClassifier(strategy="prior")),
        "Logistic Regression": pipe(
            LogisticRegression(solver="liblinear", class_weight="balanced"), scale=True),
        "Decision Tree": pipe(DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": pipe(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=RANDOM_STATE)),
        "XGBoost": pipe(XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", scale_pos_weight=pos_weight,
            random_state=RANDOM_STATE)),
    }


def ks_statistic(y_true, scores):
    """Max gap between the cumulative score distributions of bad and good."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.max(tpr - fpr))


def best_f2_threshold(y_true, scores):
    """Threshold on P(bad) that maximises F2 (recall-weighted)."""
    grid = np.linspace(0.05, 0.95, 91)
    f2 = [fbeta_score(y_true, scores >= t, beta=2) for t in grid]
    return float(grid[int(np.argmax(f2))])


def evaluate(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    auc = roc_auc_score(y_true, scores)
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(auc), 4),
        "gini": round(2 * float(auc) - 1, 4),
        "ks": round(ks_statistic(y_true, scores), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "f1": round(float(fbeta_score(y_true, pred, beta=1)), 4),
        "f2": round(float(fbeta_score(y_true, pred, beta=2)), 4),
        "recall_bad": round(tp / (tp + fn), 4),
        "precision_bad": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
