import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.config import APP_OUT, DATA_PROCESSED
from src.models.features import prepare_features
from src.models.train_utils import (
    TARGET_COLS,
    generate_insight_row,
    save_training_artifacts,
    spatial_split,
    spatial_stress_split,
    summarize_stress_metrics,
    summarize_target_metrics,
)
from src.utils_dirs import ensure_dirs


MODEL_NAME = "rf"
MODEL_LABEL = "Random Forest"


def build_model():
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def build_importance_df(model, feature_cols, target_col):
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
        "target": target_col,
        "model": MODEL_NAME,
    }).sort_values("importance", ascending=False)

    return imp_df


def train_for_target(df, feature_cols, target_col):
    train, test, threshold = spatial_split(df)

    X_train = train[feature_cols].values
    y_train = train[target_col].values

    X_test = test[feature_cols].values
    y_test = test[target_col].values

    print("\n" + "=" * 60)
    print(f"Target: {target_col}")
    print("Train size:", len(train))
    print("Test size:", len(test))
    print("Spatial threshold (cx):", threshold)

    model = build_model()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics = summarize_target_metrics(
        model_name=MODEL_NAME,
        target_col=target_col,
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_test=y_test,
        y_test_pred=y_test_pred,
    )

    print(f"\n=== {MODEL_LABEL} ({target_col}) ===")
    print("Train MAE:", metrics["train_mae"])
    print("Test  MAE:", metrics["test_mae"])
    print("Train R2 :", metrics["train_r2"])
    print("Test  R2 :", metrics["test_r2"])
    print("Sign accuracy (test):", metrics["test_sign_accuracy"])
    print("False positive rate (test):", metrics["test_false_positive_rate"])
    print("False negative rate (test):", metrics["test_false_negative_rate"])

    imp_df = build_importance_df(model, feature_cols, target_col)

    print("\nTop feature importances:")
    print(imp_df.head(10))

    return metrics, imp_df


def stress_test_for_target(df, feature_cols, target_col):
    train, middle, stress, q_train, q_stress = spatial_stress_split(df)

    X_train = train[feature_cols].values
    y_train = train[target_col].values

    X_stress = stress[feature_cols].values
    y_stress = stress[target_col].values

    model = build_model()
    model.fit(X_train, y_train)

    y_stress_pred = model.predict(X_stress)

    metrics = summarize_stress_metrics(
        model_name=MODEL_NAME,
        target_col=target_col,
        y_stress=y_stress,
        y_stress_pred=y_stress_pred,
    )

    print("\n" + "-" * 60)
    print(f"STRESS TEST: {target_col}")
    print("Train size:", len(train))
    print("Middle gap size:", len(middle))
    print("Stress size:", len(stress))
    print("Train threshold (cx):", q_train)
    print("Stress threshold (cx):", q_stress)
    print("Stress MAE:", metrics["stress_mae"])
    print("Stress R2 :", metrics["stress_r2"])
    print("Stress sign accuracy:", metrics["stress_sign_accuracy"])

    return metrics


def main():
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df, feature_cols = prepare_features(df)
    df = df.dropna(subset=feature_cols + TARGET_COLS)

    print("Rows after dropna:", len(df))
    print("Number of features:", len(feature_cols))

    all_metrics = []
    all_importances = []
    all_insights = []

    for target_col in TARGET_COLS:
        test_metrics, imp_df = train_for_target(df, feature_cols, target_col)
        stress_metrics = stress_test_for_target(df, feature_cols, target_col)

        merged_metrics = {}
        merged_metrics.update(test_metrics)
        merged_metrics.update(stress_metrics)

        insight_row = generate_insight_row(
            model_name=MODEL_NAME,
            target_col=target_col,
            test_metrics=test_metrics,
            stress_metrics=stress_metrics,
        )

        all_metrics.append(merged_metrics)
        all_importances.append(imp_df)
        all_insights.append(insight_row)

    save_training_artifacts(
        app_out=APP_OUT,
        model_name=MODEL_NAME,
        metrics_rows=all_metrics,
        importance_frames=all_importances,
        insight_rows=all_insights,
    )


if __name__ == "__main__":
    main()
    