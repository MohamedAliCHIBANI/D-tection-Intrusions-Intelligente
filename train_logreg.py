from sklearn.linear_model import LogisticRegression

from train_utils import load_data, evaluate_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Elastic LBFGS with balanced classes for a strong linear baseline.
    logreg_model = LogisticRegression(
        max_iter=200,
        n_jobs=-1,
        class_weight="balanced",
        solver="lbfgs",
    )

    evaluate_model("LogisticRegression", logreg_model, X_train, X_test, y_train, y_test, scaler, class_counts)


if __name__ == "__main__":
    main()
