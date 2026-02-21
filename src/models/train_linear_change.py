import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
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


def main():

    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")

    # Drop rows with any NaNs in labels or features
    df = df.dropna()

    print("Rows after dropna:", len(df))

    # --- Features ---
    feature_cols = [c for c in df.columns 
                if c.startswith(("B", "ND"))]
    X = df[feature_cols].values

    # --- Target ---
    y = df["d_built"].values

    # --- Spatial split ---
    train, test, threshold = spatial_split(df)

    X_train = train[feature_cols].values
    y_train = train["d_built"].values

    X_test = test[feature_cols].values
    y_test = test["d_built"].values

    print("Train size:", len(train))
    print("Test size:", len(test))
    print("Spatial threshold (cx):", threshold)

    # --- Train model ---
    model = LinearRegression()
    model.fit(X_train, y_train)

    # --- Predictions ---
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # --- Metrics ---
    print("\n=== Linear Regression (Δ built-up) ===")
    print("Train MAE:", mean_absolute_error(y_train, y_train_pred))
    print("Test  MAE:", mean_absolute_error(y_test, y_test_pred))
    print("Train R2 :", r2_score(y_train, y_train_pred))
    print("Test  R2 :", r2_score(y_test, y_test_pred))
    print("Sign accuracy (test):", sign_accuracy(y_test, y_test_pred))

    # --- Coefficients ---
    print("\nTop coefficients (absolute value):")
    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "coef": model.coef_
    })
    coef_df["abs"] = coef_df["coef"].abs()
    coef_df = coef_df.sort_values("abs", ascending=False).head(10)
    print(coef_df[["feature", "coef"]])


if __name__ == "__main__":
    main()