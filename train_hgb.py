from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from train_utils import load_data, evaluate_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Balance les attaques rares avant d'alimenter l'histogramme.
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    # Profondeur limitée pour éviter le sur-apprentissage sur des features corrélées.
    hgb_model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=16,
        max_iter=200,
        random_state=42,
    )

    evaluate_model(
        "HistGradientBoosting",
        hgb_model,
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        class_counts,
        sample_weight=sample_weight,
    )


if __name__ == "__main__":
    main()
