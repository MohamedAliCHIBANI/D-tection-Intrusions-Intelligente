import argparse
import json
import logging
import numpy as np
from joblib import load

from train_utils import load_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def sweep_thresholds(model_path, scaler_path, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 9)

    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()
    model = load(model_path)
    # load_data retourne déjà des matrices normalisées (StandardScaler appliqué),
    # donc on réutilise X_test tel quel pour éviter un double scaling.
    X_scaled = X_test

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_scaled)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_scaled)
    else:
        raise ValueError("Model must expose predict_proba or decision_function for threshold sweep")

    results = []
    for thr in thresholds:
        y_pred = (scores >= thr).astype(int)
        tp = int(((y_pred == 1) & (y_test == 1)).sum())
        fp = int(((y_pred == 1) & (y_test == 0)).sum())
        fn = int(((y_pred == 0) & (y_test == 1)).sum())
        tn = int(((y_pred == 0) & (y_test == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        results.append(
            {
                "threshold": float(thr),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

    return {"thresholds": results}


def parse_args():
    p = argparse.ArgumentParser(description="Sweep decision thresholds for a trained model")
    p.add_argument("--model", required=True, help="Path to model_*.joblib")
    p.add_argument("--scaler", required=True, help="Path to scaler_*.joblib")
    p.add_argument("--output", default="threshold_sweep.json", help="Output JSON file")
    p.add_argument("--thresholds", nargs="*", type=float, default=None, help="List of thresholds (e.g., 0.3 0.5 0.7)")
    return p.parse_args()


def main():
    args = parse_args()
    res = sweep_thresholds(args.model, args.scaler, args.thresholds)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    logging.info("Saved threshold sweep to %s", args.output)


if __name__ == "__main__":
    main()
