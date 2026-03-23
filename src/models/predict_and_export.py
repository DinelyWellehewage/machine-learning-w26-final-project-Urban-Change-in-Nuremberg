import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor

from src.config import DATA_PROCESSED, APP_OUT
from src.utils_dirs import ensure_dirs
from src.models.features import prepare_features


def spatial_threshold(df, holdout_frac=0.25):
    return df["cx"].quantile(1 - holdout_frac)


def build_model(model_name):
    if model_name == "linear":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 20)))
        ])
    elif model_name == "rf":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError("model_name must be 'linear' or 'rf'")


def main(model_name="linear", n_boot=50):
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df, feature_cols = prepare_features(df)

    targets = ["d_built", "d_veg", "d_water"]
    df = df.dropna(subset=feature_cols + targets).copy()

    thr = spatial_threshold(df)
    train = df[df["cx"] < thr].copy()

    X_all = df[feature_cols].values

    out = df[[
        "grid_id", "cx", "cy",
        "built_up_prop_2020", "built_up_prop_2021",
        "veg_prop_2020", "veg_prop_2021",
        "water_prop_2020", "water_prop_2021",
        "d_built", "d_veg", "d_water"
    ]].copy()

    out["split"] = np.where(df["cx"] >= thr, "test", "train")
    out["model"] = model_name

    for target in targets:
        preds_boot = []

        for i in range(n_boot):
            sample = train.sample(frac=1.0, replace=True, random_state=i)

            X_boot = sample[feature_cols].values
            y_boot = sample[target].values

            model = build_model(model_name)
            model.fit(X_boot, y_boot)

            pred_all = model.predict(X_all)
            pred_all = np.clip(pred_all, -1, 1)

            preds_boot.append(pred_all)

        preds_boot = np.vstack(preds_boot)

        pred_mean = preds_boot.mean(axis=0)
        pred_std = preds_boot.std(axis=0)

        out[f"{target}_pred"] = pred_mean
        out[f"{target}_uncertainty"] = pred_std
        out[f"{target}_abs_error"] = np.abs(pred_mean - out[target])

        # optional predicted 2021 composition
        if target == "d_built":
            out["built_up_prop_2021_pred"] = np.clip(out["built_up_prop_2020"] + pred_mean, 0, 1)
        elif target == "d_veg":
            out["veg_prop_2021_pred"] = np.clip(out["veg_prop_2020"] + pred_mean, 0, 1)
        elif target == "d_water":
            out["water_prop_2021_pred"] = np.clip(out["water_prop_2020"] + pred_mean, 0, 1)

    out_path = APP_OUT / f"preds_{model_name}.csv"
    out.to_csv(out_path, index=False)
    print("Saved:", out_path)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="linear", choices=["linear", "rf"])
    p.add_argument("--n_boot", type=int, default=50)
    args = p.parse_args()
    main(args.model, args.n_boot)
