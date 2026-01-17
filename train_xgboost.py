from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from train_utils import load_data, evaluate_model


def main():
    X_train, X_test, y_train, y_test, scaler, class_counts = load_data()

    # Rebalance training with per-sample weights.
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    # Conservative tree depth to limit overfitting on high-dimensional features.
    xgb_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    evaluate_model(
        "XGBoost",
        xgb_model,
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
