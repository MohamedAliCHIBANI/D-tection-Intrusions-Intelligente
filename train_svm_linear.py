from sklearn.svm import LinearSVC

from train_utils import load_data, evaluate_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Linear SVM keeps inference fast on high-dimensional sparse-ish features.
    svm_linear_model = LinearSVC(
        class_weight="balanced",
        random_state=42,
    )

    evaluate_model("LinearSVC", svm_linear_model, X_train, X_test, y_train, y_test, scaler, class_counts)


if __name__ == "__main__":
    main()
