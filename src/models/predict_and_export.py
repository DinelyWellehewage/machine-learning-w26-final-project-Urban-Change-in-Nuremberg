import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from src.config import DATA_PROCESSED, APP_OUT
from src.utils_dirs import ensure_dirs

def spatial_threshold(df, holdout_frac=0.25):
    return df["cx"].quantile(1 - holdout_frac)

def get_s2_feature_cols(df):
    # Only Sentinel features (avoid leakage)
    return [c for c in df.columns if c.startswith(("B", "ND")) and (c.endswith("_2020") or c.endswith("_2021"))]

def main(model_name="linear"):
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df = df.dropna().copy()

    feature_cols = get_s2_feature_cols(df)
    X = df[feature_cols].values
    y = df["d_built"].values

    thr = spatial_threshold(df)
    train = df[df["cx"] < thr]
    test = df[df["cx"] >= thr]

    X_train = train[feature_cols].values
    y_train = train["d_built"].values

    if model_name == "linear":
        model = LinearRegression()
    elif model_name == "rf":
        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            max_depth=None
        )
    else:
        raise ValueError("model_name must be 'linear' or 'rf'")

    model.fit(X_train, y_train)

    # Predict for ALL rows (so map covers whole city)
    pred = model.predict(X)
    pred = np.clip(pred, -1, 1)

    out = df[["grid_id", "cx", "cy", "d_built", "built_up_prop_2020", "built_up_prop_2021"]].copy()
    out["model"] = model_name
    out["split"] = np.where(df["cx"] >= thr, "test", "train")
    out["d_built_pred"] = pred
    out["abs_error"] = np.abs(out["d_built_pred"] - out["d_built"])

    out_path = APP_OUT / f"preds_{model_name}.csv"
    out.to_csv(out_path, index=False)
    print("Saved:", out_path)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="linear", choices=["linear", "rf"])
    args = p.parse_args()
    main(args.model)