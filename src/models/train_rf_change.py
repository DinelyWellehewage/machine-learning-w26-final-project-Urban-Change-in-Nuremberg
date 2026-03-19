import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import DATA_PROCESSED


def spatial_split(df, holdout_frac=0.25):
    """
    Split dataset spatially using centroid x coordinate.
    Rightmost fraction is test set.
    """
    threshold = df["cx"].quantile(1 - holdout_frac)
    train = df[df["cx"] < threshold].copy()
    test = df[df["cx"] >= threshold].copy()
    return train, test, threshold


def sign_accuracy(y_true, y_pred, tol=0.01):
    """
    Measure whether direction of change is predicted correctly.
    Small changes within tolerance are considered 'no change'.
    """
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    true_sign = np.vectorize(sign)(y_true)
    pred_sign = np.vectorize(sign)(y_pred)

    return np.mean(true_sign == pred_sign)


def train_for_target(df, feature_cols, target_col):
    # Spatial split
    train, test, threshold = spatial_split(df)

    X_train = train[feature_cols].values
    y_train = train[target_col].values

    X_test = test[feature_cols].values
    y_test = test[target_col].values

    print("\n" + "="*60)
    print(f"Target: {target_col}")
    print("Train size:", len(train))
    print("Test size:", len(test))
    print("Spatial threshold (cx):", threshold)

    # Random Forest
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Metrics
    print(f"\n=== Random Forest ({target_col}) ===")
    print("Train MAE:", mean_absolute_error(y_train, y_train_pred))
    print("Test  MAE:", mean_absolute_error(y_test, y_test_pred))
    print("Train R2 :", r2_score(y_train, y_train_pred))
    print("Test  R2 :", r2_score(y_test, y_test_pred))
    print("Sign accuracy (test):", sign_accuracy(y_test, y_test_pred))

    # Feature importance
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\nTop feature importances:")
    print(imp_df.head(10))

    return model, imp_df


def main():
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")

    # Drop rows with NaNs
    df = df.dropna()

    print("Rows after dropna:", len(df))

    # Sentinel-only features
    feature_cols = [
        c for c in df.columns
        if (c.startswith("B") or c.startswith("ND"))
        and (c.endswith("_2020") or c.endswith("_2021"))
    ]

    target_cols = ["d_built", "d_veg", "d_water"]

    for target_col in target_cols:
        train_for_target(df, feature_cols, target_col)


if __name__ == "__main__":
    main()