import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
    false_change = (np.abs(y_true) < tol) & (np.abs(y_pred) >= tol)
    return np.mean(false_change)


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

    # Features
    feature_cols = [c for c in df.columns 
                if c.startswith(("B", "ND"))]
    X = df[feature_cols].values

    # Target
    y = df["d_built"].values

    # Spatial split
    train, test, threshold = spatial_split(df)

    X_train = train[feature_cols].values
    y_train = train["d_built"].values

    # -------------------------------------------------
    # Spatial Split
    # -------------------------------------------------
    train, test, thresholds = spatial_split(df)

    print("Train size:", len(train))
    print("Test size:", len(test))
    print("Spatial thresholds (cx, cy):", thresholds)

    # -------------------------------------------------
    # Targets
    # -------------------------------------------------
    targets = ["d_built", "d_veg", "d_water"]

    for target in targets:

        print("\n====================================")
        print(f"=== Linear Model ({target}) ===")
        print("====================================")

        X_train = train[feature_cols].values
        y_train = train[target].values

        X_test = test[feature_cols].values
        y_test = test[target].values

        # -------------------------------------------------
        # Baseline
        # -------------------------------------------------
        baseline_pred = np.zeros_like(y_test)
        baseline_mae = mean_absolute_error(y_test, baseline_pred)

        print("Baseline MAE (predict 0):", baseline_mae)

        # -------------------------------------------------
        # Ridge Regression (regularized linear model)
        # -------------------------------------------------
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0))
        ])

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
        # Extract Coefficients
        # -------------------------------------------------
        ridge_model = model.named_steps["ridge"]
        coefs = ridge_model.coef_

        coef_df = pd.DataFrame({
            "feature": feature_cols,
            "coef": coefs,
            "abs_coef": np.abs(coefs)
        }).sort_values("abs_coef", ascending=False)

        print("\nTop 5 coefficients (absolute value):")
        print(coef_df[["feature", "coef"]].head(5))

        # Save coefficients for Streamlit
        output_dir = Path("outputs/app")
        output_dir.mkdir(parents=True, exist_ok=True)
        coef_df.to_csv(
            output_dir / f"linear_coefficients_{target}.csv",
            index=False
        )

        # -------------------------------------------------
        # Save Model
        # -------------------------------------------------
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)

        joblib.dump(model, model_dir / f"linear_model_{target}.joblib")

    print("\nAll Linear models trained and saved.")


if __name__ == "__main__":
    main()