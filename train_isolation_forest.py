import numpy as np
from sklearn.ensemble import IsolationForest

from train_utils import load_data, evaluate_anomaly_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Anomaly detector is trained uniquement sur le trafic bénin.
    benign_mask = (y_train == 0)
    X_train_benign = X_train[benign_mask]

    iso_model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    evaluate_anomaly_model(
        "IsolationForest",
        iso_model,
        X_train_benign,
        X_test,
        y_test,
        scaler,
        class_counts,
    )


if __name__ == "__main__":
    main()
