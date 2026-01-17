from sklearn.ensemble import RandomForestClassifier

from train_utils import load_data, evaluate_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Baseline RandomForest tuned for speed/accuracy trade-off.
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        n_jobs=-1,
        random_state=42,
    )

    evaluate_model("RandomForest", rf_model, X_train, X_test, y_train, y_test, scaler, class_counts)


if __name__ == "__main__":
    main()
