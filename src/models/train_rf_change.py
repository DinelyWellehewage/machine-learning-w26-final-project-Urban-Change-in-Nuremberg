import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import DATA_PROCESSED


# =====================================================
# Spatial Block Split (top-right block as test)
# =====================================================
def spatial_split(df, holdout_frac=0.25):
    """
    Spatial holdout using centroid coordinates.
    The top-right block (based on quantiles of cx, cy)
    is used as the test set.
    """
    cx_thresh = df["cx"].quantile(1 - holdout_frac)
    cy_thresh = df["cy"].quantile(1 - holdout_frac)

    train = df[(df["cx"] < cx_thresh) | (df["cy"] < cy_thresh)].copy()
    test = df[(df["cx"] >= cx_thresh) & (df["cy"] >= cy_thresh)].copy()

    return train, test, (cx_thresh, cy_thresh)


# =====================================================
# Sign Accuracy
# =====================================================
def sign_accuracy(y_true, y_pred, tol=0.01):
    """
    Measures whether direction of change is predicted correctly.
    Small changes within tolerance are treated as no-change.
    """
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    true_sign = np.vectorize(sign)(y_true)
    pred_sign = np.vectorize(sign)(y_pred)

    return np.mean(true_sign == pred_sign)


# =====================================================
# False Change Rate
# =====================================================
def false_change_rate(y_true, y_pred, tol=0.01):
    """
    Percentage of cells predicted as changing
    when true change is below tolerance.
    """
    false_change = (np.abs(y_true) < tol) & (np.abs(y_pred) >= tol)
    return np.mean(false_change)


# =====================================================
# Bootstrap Uncertainty
# =====================================================
def bootstrap_uncertainty(X_train, y_train, X_test, n_runs=50):
    """
    Train multiple RF models on bootstrap samples
    and compute mean standard deviation of predictions.
    """
    preds = []

    for _ in range(n_runs):
        idx = np.random.choice(len(X_train), len(X_train), replace=True)

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            random_state=None,
            n_jobs=-1
        )

        model.fit(X_train[idx], y_train[idx])
        preds.append(model.predict(X_test))

    preds = np.array(preds)
    std = preds.std(axis=0)

    return std.mean()


# =====================================================
# Main Training Routine
# =====================================================
def main():

    # -------------------------------------------------
    # Load dataset
    # -------------------------------------------------
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df = df.dropna()

    print("Rows after dropna:", len(df))

    # -------------------------------------------------
    # Feature selection
    # -------------------------------------------------
    feature_cols = [c for c in df.columns if c.startswith(("B", "ND"))]

    # -------------------------------------------------
    # Spatial Split
    # -------------------------------------------------
    train, test, thresholds = spatial_split(df)

    print("Train size:", len(train))
    print("Test size:", len(test))
    print("Spatial thresholds (cx, cy):", thresholds)

    # -------------------------------------------------
    # Targets to train
    # -------------------------------------------------
    targets = ["d_built", "d_veg", "d_water"]

    for target in targets:

        print("\n====================================")
        print(f"=== Random Forest ({target}) ===")
        print("====================================")

        X_train = train[feature_cols].values
        y_train = train[target].values

        X_test = test[feature_cols].values
        y_test = test[target].values

        # -------------------------------------------------
        # Baseline (predict zero change)
        # -------------------------------------------------
        baseline_pred = np.zeros_like(y_test)
        baseline_mae = mean_absolute_error(y_test, baseline_pred)

        print("Baseline MAE (predict 0):", baseline_mae)

        # -------------------------------------------------
        # Train Random Forest
        # -------------------------------------------------
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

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
        print("Sign accuracy (test):", sign_accuracy(y_test, y_test_pred))
        print("False change rate (test):", false_change_rate(y_test, y_test_pred))

        # -------------------------------------------------
        # Feature Importance
        # -------------------------------------------------
        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)

        print("\nTop 5 feature importances:")
        print(importance_df.head(5))

        # Save feature importance
        output_dir = Path("outputs/app")
        output_dir.mkdir(parents=True, exist_ok=True)
        importance_df.to_csv(
            output_dir / f"rf_feature_importance_{target}.csv",
            index=False
        )

        # -------------------------------------------------
        # Bootstrap Uncertainty
        # -------------------------------------------------
        print("\nRunning bootstrap (50 runs)...")
        mean_uncertainty = bootstrap_uncertainty(
            X_train, y_train, X_test, n_runs=50
        )
        print("Mean test uncertainty:", mean_uncertainty)

        # -------------------------------------------------
        # Save Model
        # -------------------------------------------------
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)

        joblib.dump(model, model_dir / f"rf_model_{target}.joblib")

    print("\nAll Random Forest models trained and saved.")


if __name__ == "__main__":
    main()