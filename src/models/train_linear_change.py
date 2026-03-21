import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import DATA_PROCESSED

# Spatial Split

def spatial_split(df, holdout_frac=0.25):
    cx_thresh = df["cx"].quantile(1 - holdout_frac)
    cy_thresh = df["cy"].quantile(1 - holdout_frac)

    train = df[(df["cx"] < cx_thresh) | (df["cy"] < cy_thresh)].copy()
    test = df[(df["cx"] >= cx_thresh) & (df["cy"] >= cy_thresh)].copy()

    return train, test

# Metrics
def sign_accuracy(y_true, y_pred, tol=0.01):
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    return np.mean(np.vectorize(sign)(y_true) == np.vectorize(sign)(y_pred))

def false_change_rate(y_true, y_pred, tol=0.01):
    return np.mean((np.abs(y_true) < tol) & (np.abs(y_pred) >= tol))

# Target-specific feature selection (same logic as RF)
def select_features(df, target):
    cols = set(df.columns)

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

    return [c for c in preferred if c in cols]

# MAIN
def main():
    # Load dataset
    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df = df.dropna()

    print("Rows:", len(df))
    # Split
    train, test = spatial_split(df)
    print("Train:", len(train), "Test:", len(test))
    # Targets
    targets = ["d_built", "d_veg"]
    for target in targets:
        print("\n====================================")
        print(f"=== Linear Model ({target}) ===")
        print("====================================")
        feature_cols = select_features(df, target)
        print("Using features:", feature_cols)
        X_train = train[feature_cols].values
        y_train = train[target].values
        X_test = test[feature_cols].values
        y_test = test[target].values
        # Try multiple alpha values (simple tuning)
        alphas = [0.1, 1.0, 5.0, 10.0]
        best_model = None
        best_score = -np.inf
        for alpha in alphas:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha))
            ])
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = r2_score(y_test, y_pred)
            print(f"Alpha {alpha} → Test R²: {score:.4f}")
            if score > best_score:
                best_score = score
                best_model = model
        # Final evaluation
        
        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)
        print("\nBest model results:")
        print("Train MAE:", mean_absolute_error(y_train, y_train_pred))
        print("Test  MAE:", mean_absolute_error(y_test, y_test_pred))
        print("Train R2 :", r2_score(y_train, y_train_pred))
        print("Test  R2 :", r2_score(y_test, y_test_pred))
        print("Sign accuracy:", sign_accuracy(y_test, y_test_pred))
        print("False change rate:", false_change_rate(y_test, y_test_pred))
        # Coefficients
        ridge = best_model.named_steps["ridge"]
        coef_df = pd.DataFrame({
            "feature": feature_cols,
            "coef": ridge.coef_,
            "abs_coef": np.abs(ridge.coef_)
        }).sort_values("abs_coef", ascending=False)
        print("\nTop coefficients:")
        print(coef_df.head(5))
        # Save coefficients
        out_dir = Path("outputs/app")
        out_dir.mkdir(parents=True, exist_ok=True)
        coef_df.to_csv(
            out_dir / f"linear_coefficients_{target}.csv",
            index=False
        )
        # Save model
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        joblib.dump(best_model, model_dir / f"linear_model_{target}.joblib")

    print("Linear model training complete")


if __name__ == "__main__":
    main()