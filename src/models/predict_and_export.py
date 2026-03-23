import argparse

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import APP_OUT, DATA_PROCESSED
from src.models.features import prepare_features
from src.models.train_utils import TARGET_COLS, spatial_split
from src.utils_dirs import ensure_dirs


BASELINE_TO_PREDICTED_2021 = {
    "d_built": ("built_up_prop_2020", "built_up_prop_2021_pred"),
    "d_veg": ("veg_prop_2020", "veg_prop_2021_pred"),
    "d_water": ("water_prop_2020", "water_prop_2021_pred"),
}


def build_model(model_name):
    if model_name == "linear":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 20))),
        ])
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError("model_name must be 'linear' or 'rf'")


def add_prediction_columns(out, target, pred_mean, pred_std):
    out[f"{target}_pred"] = pred_mean
    out[f"{target}_uncertainty"] = pred_std
    out[f"{target}_abs_error"] = np.abs(pred_mean - out[target])

    if target in BASELINE_TO_PREDICTED_2021:
        baseline_col, pred_2021_col = BASELINE_TO_PREDICTED_2021[target]
        out[pred_2021_col] = np.clip(out[baseline_col] + pred_mean, 0, 1)

    return out


def add_composition_diagnostics(out):
    required_cols = [
        "built_up_prop_2021_pred",
        "veg_prop_2021_pred",
        "water_prop_2021_pred",
    ]

    if all(col in out.columns for col in required_cols):
        out["composition_sum_2021_pred"] = out[required_cols].sum(axis=1)
        out["composition_residual_2021_pred"] = out["composition_sum_2021_pred"] - 1.0
        out["composition_invalid_2021_pred"] = (
            (out["composition_sum_2021_pred"] > 1.05) |
            (out["composition_sum_2021_pred"] < 0.95)
        ).astype(int)

        invalid_rate = out["composition_invalid_2021_pred"].mean()
        print("Predicted composition invalid rate:", invalid_rate)

    return out


def main(model_name="linear", n_boot=50):
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")
    df, feature_cols = prepare_features(df)
    df = df.dropna(subset=feature_cols + TARGET_COLS).copy()

    train, test, threshold = spatial_split(df)

    print("Rows after dropna:", len(df))
    print("Number of features:", len(feature_cols))
    print("Train size:", len(train))
    print("Test size:", len(test))
    print("Spatial threshold (cx):", threshold)

    X_all = df[feature_cols].values

    out = df[[
        "grid_id", "cx", "cy",
        "built_up_prop_2020", "built_up_prop_2021",
        "veg_prop_2020", "veg_prop_2021",
        "water_prop_2020", "water_prop_2021",
        "d_built", "d_veg", "d_water",
    ]].copy()

    out["split"] = np.where(df["cx"] >= threshold, "test", "train")
    out["model"] = model_name

    for target in TARGET_COLS:
        print("\n" + "=" * 60)
        print(f"Bootstrap prediction for target: {target}")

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

        out = add_prediction_columns(out, target, pred_mean, pred_std)

        print("Prediction mean min/max:", float(pred_mean.min()), float(pred_mean.max()))
        print("Prediction uncertainty mean:", float(pred_std.mean()))

    out = add_composition_diagnostics(out)

    out_path = APP_OUT / f"preds_{model_name}.csv"
    out.to_csv(out_path, index=False)
    print("Saved:", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="linear", choices=["linear", "rf"])
    parser.add_argument("--n_boot", type=int, default=50)
    args = parser.parse_args()
    main(args.model, args.n_boot)
    