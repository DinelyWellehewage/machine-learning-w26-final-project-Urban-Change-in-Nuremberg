import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import DATA_PROCESSED


def spatial_split(df, holdout_frac=0.25):
    cx_thresh = df["cx"].quantile(1 - holdout_frac)
    cy_thresh = df["cy"].quantile(1 - holdout_frac)

    train = df[(df["cx"] < cx_thresh) | (df["cy"] < cy_thresh)].copy()
    test = df[(df["cx"] >= cx_thresh) & (df["cy"] >= cy_thresh)].copy()
    return train, test


def sign_accuracy(y_true, y_pred, tol=0.01):
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    return np.mean(np.vectorize(sign)(y_true) == np.vectorize(sign)(y_pred))


def false_change_rate(y_true, y_pred, tol=0.01):
    return np.mean((np.abs(y_true) < tol) & (np.abs(y_pred) >= tol))


def select_features(df, target):
    all_cols = set(df.columns)

    if target == "d_built":
        preferred = [
            "NDBI_med_2020", "NDBI_med_2021", "NDBI_med_diff",
            "NDWI_med_2020", "NDWI_med_2021", "NDWI_med_diff",
            "B02_med_diff", "B03_med_diff", "B04_med_diff",
            "B08_med_diff", "B11_med_diff",
            "dist_center",
            "NDVI_NDBI_ratio_2020", "NDVI_NDBI_ratio_2021", "NDVI_NDBI_ratio_diff",
        ]
    elif target == "d_veg":
        preferred = [
            "NDVI_med_2020", "NDVI_med_2021", "NDVI_med_diff",
            "NDWI_med_2020", "NDWI_med_2021", "NDWI_med_diff",
            "B08_med_2020", "B08_med_2021", "B08_med_diff",
            "B11_med_2020", "B11_med_2021", "B11_med_diff",
            "dist_center",
            "NDVI_NDBI_ratio_2020", "NDVI_NDBI_ratio_2021", "NDVI_NDBI_ratio_diff",
        ]
    else:
        preferred = []

    return [c for c in preferred if c in all_cols]


def bootstrap_uncertainty(X_train, y_train, X_test, n_runs=20):
    preds = []

    for seed in range(n_runs):
        idx = np.random.choice(len(X_train), len(X_train), replace=True)

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1
        )

        model.fit(X_train[idx], y_train[idx])
        preds.append(model.predict(X_test))

    preds = np.array(preds)
    return preds.std(axis=0).mean()


def main():
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df = df.dropna()

    print("Rows:", len(df))

    train, test = spatial_split(df)
    print("Train:", len(train), "Test:", len(test))

    targets = ["d_built", "d_veg"]

    for target in targets:
        feature_cols = select_features(df, target)

        print("\n====================================")
        print(f"=== RF TARGET-SPECIFIC ({target}) ===")
        print("====================================")
        print("Using features:", feature_cols)

        X_train = train[feature_cols].values
        y_train = train[target].values
        X_test = test[feature_cols].values
        y_test = test[target].values

        if target == "d_veg":
            mask = np.abs(y_train) > 0.005
            X_train = X_train[mask]
            y_train = y_train[mask]

        weights = 1 + 4 * np.abs(y_train)

        model = RandomForestRegressor(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=5,
            min_samples_split=10,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train, sample_weight=weights)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        print("Train MAE:", mean_absolute_error(y_train, y_train_pred))
        print("Test  MAE:", mean_absolute_error(y_test, y_test_pred))
        print("Train R2 :", r2_score(y_train, y_train_pred))
        print("Test  R2 :", r2_score(y_test, y_test_pred))
        print("Sign accuracy:", sign_accuracy(y_test, y_test_pred))
        print("False change rate:", false_change_rate(y_test, y_test_pred))

        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)

        print("\nTop features:")
        print(importance_df.head(5))

        out_dir = Path("outputs/app")
        out_dir.mkdir(parents=True, exist_ok=True)
        importance_df.to_csv(out_dir / f"rf_feature_importance_{target}.csv", index=False)

        print("\nRunning bootstrap...")
        unc = bootstrap_uncertainty(X_train, y_train, X_test)
        print("Mean uncertainty:", unc)

        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        joblib.dump(model, model_dir / f"rf_model_{target}.joblib")

    print("\nRF target-specific training complete.")


if __name__ == "__main__":
    main()