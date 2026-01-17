import json
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

FILES = {
    # Mapping des fichiers parquet vers leurs étiquettes d'attaque.
    "Benign-Monday-no-metadata.parquet": "BENIGN",
    "DoS-Wednesday-no-metadata.parquet": "DoS",
    "DDoS-Friday-no-metadata.parquet": "DDoS",
    "Portscan-Friday-no-metadata.parquet": "PortScan",
    "Bruteforce-Tuesday-no-metadata.parquet": "BruteForce",
    "Botnet-Friday-no-metadata.parquet": "Botnet",
    "Infiltration-Thursday-no-metadata.parquet": "Infiltration",
    "WebAttacks-Thursday-no-metadata.parquet": "WebAttack",
}


def load_data():
    dfs = []
    for file, label in FILES.items():
        df_part = pd.read_parquet(file)
        df_part["Attack_Type"] = label
        dfs.append(df_part)

    df = pd.concat(dfs, ignore_index=True)
    logging.info("Total shape: %s", df.shape)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df["Label"] = df["Attack_Type"].apply(lambda x: 0 if x == "BENIGN" else 1)

    X = df.drop(columns=["Attack_Type", "Label"])
    X = X.select_dtypes(include=[np.number])
    y = df["Label"]

    class_counts = y.value_counts().to_dict()
    logging.info("Class balance (0=benign, 1=attack): %s", class_counts)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, scaler, class_counts


def evaluate_model(name, model, X_train, X_test, y_train, y_test, scaler, class_counts, sample_weight=None):
    """Train, evaluate, and persist model artifacts and metrics."""
    name_slug = name.lower().replace(" ", "_")
    logging.info(
        "Training %s on %d samples (%d features)",
        name,
        X_train.shape[0],
        X_train.shape[1],
    )

    train_start = time.perf_counter()
    if sample_weight is not None:
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train)
    train_duration = time.perf_counter() - train_start
    logging.info("%s training finished in %.2f seconds. Evaluating...", name, train_duration)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_scores = model.decision_function(X_test)
    else:
        y_scores = y_pred

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_scores)
    avg_precision = average_precision_score(y_test, y_scores)

    logging.info(
        "%s | Accuracy: %.4f | F1: %.4f | ROC AUC: %.4f | AP: %.4f",
        name,
        acc,
        f1,
        roc_auc,
        avg_precision,
    )
    logging.info("%s | Confusion matrix:\n%s", name, cm)
    logging.info("%s | Classification report:\n%s", name, classification_report(y_test, y_pred))

    RocCurveDisplay.from_predictions(y_test, y_scores)
    plt.title(f"ROC - {name}")
    plt.savefig(f"roc_curve_{name_slug}.png", dpi=150, bbox_inches="tight")
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, y_scores)
    plt.title(f"Precision-Recall - {name}")
    plt.savefig(f"pr_curve_{name_slug}.png", dpi=150, bbox_inches="tight")
    plt.close()

    metrics = {
        "accuracy": acc,
        "f1": f1,
        "roc_auc": roc_auc,
        "average_precision": avg_precision,
        "confusion_matrix": cm.tolist(),
        "class_balance": class_counts,
        "train_seconds": train_duration,
    }

    with open(f"metrics_{name_slug}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    dump(model, f"model_{name_slug}.joblib")
    dump(scaler, f"scaler_{name_slug}.joblib")
    logging.info(
        "%s saved: model_%s.joblib, scaler_%s.joblib, metrics_%s.json, roc_curve_%s.png, pr_curve_%s.png",
        name,
        name_slug,
        name_slug,
        name_slug,
        name_slug,
        name_slug,
    )

    return metrics


def evaluate_anomaly_model(name, model, X_train, X_test, y_test, scaler, class_counts):
    """Train an anomaly model on X_train (supposé bénin) et évaluer sur X_test."""
    name_slug = name.lower().replace(" ", "_")
    logging.info(
        "Training %s on %d benign samples (%d features)",
        name,
        X_train.shape[0],
        X_train.shape[1],
    )

    train_start = time.perf_counter()
    model.fit(X_train)
    train_duration = time.perf_counter() - train_start
    logging.info("%s training finished in %.2f seconds. Evaluating...", name, train_duration)

    pred_raw = model.predict(X_test)  # 1 inlier, -1 outlier
    y_pred = np.where(pred_raw == -1, 1, 0)

    if hasattr(model, "decision_function"):
        y_scores = -model.decision_function(X_test)  # inversion: plus grand = plus anormal
    else:
        y_scores = y_pred

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_scores)
    avg_precision = average_precision_score(y_test, y_scores)

    logging.info(
        "%s | Accuracy: %.4f | F1: %.4f | ROC AUC: %.4f | AP: %.4f",
        name,
        acc,
        f1,
        roc_auc,
        avg_precision,
    )
    logging.info("%s | Confusion matrix:\n%s", name, cm)
    logging.info("%s | Classification report:\n%s", name, classification_report(y_test, y_pred))

    RocCurveDisplay.from_predictions(y_test, y_scores)
    plt.title(f"ROC - {name}")
    plt.savefig(f"roc_curve_{name_slug}.png", dpi=150, bbox_inches="tight")
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, y_scores)
    plt.title(f"Precision-Recall - {name}")
    plt.savefig(f"pr_curve_{name_slug}.png", dpi=150, bbox_inches="tight")
    plt.close()

    metrics = {
        "accuracy": acc,
        "f1": f1,
        "roc_auc": roc_auc,
        "average_precision": avg_precision,
        "confusion_matrix": cm.tolist(),
        "class_balance": class_counts,
        "train_seconds": train_duration,
    }

    with open(f"metrics_{name_slug}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    dump(model, f"model_{name_slug}.joblib")
    dump(scaler, f"scaler_{name_slug}.joblib")
    logging.info(
        "%s saved: model_%s.joblib, scaler_%s.joblib, metrics_%s.json, roc_curve_%s.png, pr_curve_%s.png",
        name,
        name_slug,
        name_slug,
        name_slug,
        name_slug,
        name_slug,
    )

    return metrics
