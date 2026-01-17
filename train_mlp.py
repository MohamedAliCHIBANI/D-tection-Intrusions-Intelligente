from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

from train_utils import load_data, evaluate_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Poids d'échantillons pour atténuer le déséquilibre.
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    # Deux couches cachées pour garder le modèle léger mais expressif.
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        batch_size=256,
        max_iter=20,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=42,
        learning_rate_init=0.001,
    )

    evaluate_model(
        "MLPClassifier",
        mlp_model,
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
