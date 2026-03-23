import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline

from src.config import DATA_PROCESSED
from src.models.features import prepare_features
from src.models.train_utils import spatial_split, spatial_stress_split, sign_accuracy


def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 20)))
    ])


def compute_metrics(y_true, y_pred, prefix):
    return {
        f"{prefix}_mae": mean_absolute_error(y_true, y_pred),
        f"{prefix}_r2": r2_score(y_true, y_pred),
        f"{prefix}_sign_accuracy": sign_accuracy(y_true, y_pred),
    }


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

    metrics = {"target": target_col}
    metrics.update(compute_metrics(y_train, y_train_pred, "train"))
    metrics.update(compute_metrics(y_test, y_test_pred, "test"))

    print(f"\n=== Ridge Regression ({target_col}) ===")
    print("Train MAE:", metrics["train_mae"])
    print("Test  MAE:", metrics["test_mae"])
    print("Train R2 :", metrics["train_r2"])
    print("Test  R2 :", metrics["test_r2"])
    print("Sign accuracy (test):", metrics["test_sign_accuracy"])

    ridge = model.named_steps["ridge"]

    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "coef": ridge.coef_
    })
    coef_df["abs"] = coef_df["coef"].abs()

    print("\nTop coefficients:")
    print(coef_df.sort_values("abs", ascending=False).head(10)[["feature", "coef"]])

    return model, metrics, coef_df


def stress_test_for_target(df, feature_cols, target_col):
    train, middle, stress, q_train, q_stress = spatial_stress_split(df)

    X_train = train[feature_cols].values
    y_train = train[target_col].values

    X_stress = stress[feature_cols].values
    y_stress = stress[target_col].values

    model = build_model()
    model.fit(X_train, y_train)

    y_stress_pred = model.predict(X_stress)

    metrics = {"target": target_col}
    metrics.update(compute_metrics(y_stress, y_stress_pred, "stress"))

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
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df, feature_cols = prepare_features(df)

    target_cols = ["d_built", "d_veg", "d_water"]
    df = df.dropna(subset=feature_cols + target_cols)

    print("Rows after dropna:", len(df))
    print("Number of features:", len(feature_cols))

    for target_col in target_cols:
        train_for_target(df, feature_cols, target_col)
        stress_test_for_target(df, feature_cols, target_col)


if __name__ == "__main__":
    main()