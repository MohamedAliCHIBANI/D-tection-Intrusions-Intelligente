import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


def load_features(parquet_path: Path):
    df = pd.read_parquet(parquet_path)
    # If Attack_Type/Label exist, keep a copy of label, but drop them from features
    y = None
    if "Label" in df.columns:
        y = df["Label"].values
        df = df.drop(columns=["Label"], errors="ignore")
    if "Attack_Type" in df.columns:
        df = df.drop(columns=["Attack_Type"], errors="ignore")
    # Keep only numeric
    X = df.select_dtypes(include=[np.number])
    return X, y


def evaluate_scenario(model_path, scaler_path, parquet_path, output_prefix, provided_label=None):
    model = load(model_path)
    scaler = load(scaler_path)

    X, y = load_features(Path(parquet_path))
    X_scaled = scaler.transform(X)

    y_true = provided_label
    if y_true is None and y is not None:
        y_true = y
    elif y_true is not None:
        # broadcast scalar label to array of same length as X
        y_true = np.full(shape=(len(X_scaled),), fill_value=y_true, dtype=int)

    y_pred = model.predict(X_scaled)
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_scaled)[:, 1]
    elif hasattr(model, "decision_function"):
        y_scores = model.decision_function(X_scaled)
    else:
        y_scores = y_pred

    metrics = {}
    if y_true is not None:
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        cm = confusion_matrix(y_true, y_pred).tolist()
        report = classification_report(y_true, y_pred, output_dict=True)
        metrics.update(
            {
                "accuracy": acc,
                "f1": f1,
                "roc_auc": roc_auc,
                "average_precision": ap,
                "confusion_matrix": cm,
                "classification_report": report,
                "n_samples": int(len(y_true)),
            }
        )
    else:
        metrics["n_samples"] = int(len(y_pred))
        metrics["note"] = "No ground-truth labels provided; only predictions saved."

    # Save predictions with scores
    preds_df = pd.DataFrame({"score": y_scores, "pred": y_pred})
    preds_csv = f"{output_prefix}_preds.csv"
    preds_df.to_csv(preds_csv, index=False)

    metrics_path = f"{output_prefix}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logging.info("Saved predictions to %s and metrics to %s", preds_csv, metrics_path)
    return metrics


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a scenario parquet with a trained model.")
    p.add_argument("--model", required=True, help="Path to model_*.joblib")
    p.add_argument("--scaler", required=True, help="Path to scaler_*.joblib")
    p.add_argument("--parquet", required=True, help="Path to scenario parquet file")
    p.add_argument("--output-prefix", default="scenario", help="Prefix for outputs (CSV, JSON)")
    p.add_argument("--label", type=int, choices=[0, 1], default=None, help="Force label if ground truth not in file (0=benign,1=attack)")
    return p.parse_args()


def main():
    args = parse_args()
    evaluate_scenario(
        model_path=args.model,
        scaler_path=args.scaler,
        parquet_path=args.parquet,
        output_prefix=args.output_prefix,
        provided_label=args.label,
    )


if __name__ == "__main__":
    main()
