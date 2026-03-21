import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import DATA_PROCESSED


# =====================================================
# Spatial Split
# =====================================================
def spatial_split(df, holdout_frac=0.25):
    cx_thresh = df["cx"].quantile(1 - holdout_frac)
    cy_thresh = df["cy"].quantile(1 - holdout_frac)

    train = df[(df["cx"] < cx_thresh) | (df["cy"] < cy_thresh)].copy()
    test = df[(df["cx"] >= cx_thresh) & (df["cy"] >= cy_thresh)].copy()

    return train, test


# =====================================================
# Metrics
# =====================================================
def sign_accuracy(y_true, y_pred, tol=0.01):
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    return np.mean(np.vectorize(sign)(y_true) == np.vectorize(sign)(y_pred))


def false_change_rate(y_true, y_pred, tol=0.01):
    return np.mean((np.abs(y_true) < tol) & (np.abs(y_pred) >= tol))


# =====================================================
# ✅ CLEAN FEATURE SELECTION (LESS NOISE)
# =====================================================
def select_features(df):
    base_features = [
        c for c in df.columns
        if any(k in c for k in [
            "NDVI_med",
            "NDBI_med",
            "NDWI_med",
            "_diff"
        ])
    ]

    # keep ONLY meaningful spatial info
    spatial_features = ["dist_center"]

    return base_features + spatial_features


# =====================================================
# Bootstrap Uncertainty
# =====================================================
def bootstrap_uncertainty(X_train, y_train, X_test, n_runs=20):
    preds = []

    for _ in range(n_runs):
        idx = np.random.choice(len(X_train), len(X_train), replace=True)

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1
        )

        model.fit(X_train[idx], y_train[idx])
        preds.append(model.predict(X_test))

    return np.std(preds, axis=0).mean()


# =====================================================
# MAIN
# =====================================================
def main():

    # -------------------------------------------------
    # Load data
    # -------------------------------------------------
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df = df.dropna()

    print("Rows:", len(df))

    # -------------------------------------------------
    # Features
    # -------------------------------------------------
    feature_cols = select_features(df)
    print("Using features:", len(feature_cols))

    # -------------------------------------------------
    # Split
    # -------------------------------------------------
    train, test = spatial_split(df)
    print("Train:", len(train), "Test:", len(test))

    # -------------------------------------------------
    # Targets
    # -------------------------------------------------
    targets = ["d_built", "d_veg"]

    for target in targets:

        print("\n====================================")
        print(f"=== RF IMPROVED ({target}) ===")
        print("====================================")

        X_train = train[feature_cols].values
        y_train = train[target].values

        X_test = test[feature_cols].values
        y_test = test[target].values

        # -------------------------------------------------
        # Special handling for vegetation (remove noise)
        # -------------------------------------------------
        if target == "d_veg":
            mask = np.abs(y_train) > 0.01
            X_train = X_train[mask]
            y_train = y_train[mask]

        # -------------------------------------------------
        # Sample weights (moderate)
        # -------------------------------------------------
        weights = 1 + 5 * np.abs(y_train)

        # -------------------------------------------------
        # SIMPLER + STRONG RF
        # -------------------------------------------------
        model = RandomForestRegressor(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train, sample_weight=weights)

        # -------------------------------------------------
        # Predictions
        # -------------------------------------------------
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------
        print("Train MAE:", mean_absolute_error(y_train, y_train_pred))
        print("Test  MAE:", mean_absolute_error(y_test, y_test_pred))
        print("Train R2 :", r2_score(y_train, y_train_pred))
        print("Test  R2 :", r2_score(y_test, y_test_pred))
        print("Sign accuracy:", sign_accuracy(y_test, y_test_pred))
        print("False change rate:", false_change_rate(y_test, y_test_pred))

        # -------------------------------------------------
        # Feature importance
        # -------------------------------------------------
        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)

        print("\nTop features:")
        print(importance_df.head(5))

        out_dir = Path("outputs/app")
        out_dir.mkdir(parents=True, exist_ok=True)

        importance_df.to_csv(
            out_dir / f"rf_feature_importance_{target}.csv",
            index=False
        )

        # -------------------------------------------------
        # Uncertainty
        # -------------------------------------------------
        print("\nRunning bootstrap...")
        unc = bootstrap_uncertainty(X_train, y_train, X_test)
        print("Mean uncertainty:", unc)

        # -------------------------------------------------
        # Save model
        # -------------------------------------------------
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)

        joblib.dump(model, model_dir / f"rf_model_{target}.joblib")

    print("\n✅ RF IMPROVED complete")


if __name__ == "__main__":
    main()