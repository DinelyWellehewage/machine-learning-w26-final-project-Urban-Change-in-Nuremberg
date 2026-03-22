import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from src.config import DATA_PROCESSED, APP_OUT
from src.utils_dirs import ensure_dirs


# =========================================================
# HELPERS
# =========================================================
def spatial_threshold(df, holdout_frac=0.25):
    return df["cx"].quantile(1 - holdout_frac)


def get_s2_feature_cols(df):
    return [
        c for c in df.columns
        if (c.startswith("B") or c.startswith("ND"))
        and (c.endswith("_2020") or c.endswith("_2021"))
    ]


def build_model(model_name):
    if model_name == "linear":
        return LinearRegression()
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


# =========================================================
# MAIN
# =========================================================
def main(model_name="linear"):
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")

    # 🔥 IMPORTANT: keep only rows with all targets present
    required_targets = ["d_built", "d_veg", "d_water"]
    df = df.dropna(subset=required_targets).copy()

    # =====================================================
    # FEATURES
    # =====================================================
    feature_cols = get_s2_feature_cols(df)
    if len(feature_cols) == 0:
        raise ValueError("No Sentinel-2 feature columns found!")

    # =====================================================
    # SPLIT
    # =====================================================
    thr = spatial_threshold(df)

    train = df[df["cx"] < thr].copy()
    test = df[df["cx"] >= thr].copy()

    X_train = train[feature_cols].values
    X_all = df[feature_cols].values

    # =====================================================
    # OUTPUT DF
    # =====================================================
    out = df[[
        "grid_id", "cx", "cy",
        "built_up_prop_2020", "built_up_prop_2021",
        "veg_prop_2020", "veg_prop_2021",
        "water_prop_2020", "water_prop_2021",
        "d_built", "d_veg", "d_water"
    ]].copy()

    out["split"] = np.where(df["cx"] >= thr, "test", "train")
    out["model"] = model_name

    # =====================================================
    # TRAIN + PREDICT (ALL TARGETS)
    # =====================================================
    targets = ["d_built", "d_veg", "d_water"]

    for target in targets:
        print(f"Training model for: {target}")

        y_train = train[target].values

        model = build_model(model_name)
        model.fit(X_train, y_train)

        pred_all = model.predict(X_all)

        # 🔥 clamp values (important for stability)
        pred_all = np.clip(pred_all, -1, 1)

        out[f"{target}_pred"] = pred_all
        out[f"{target}_abs_error"] = np.abs(pred_all - out[target])

    # =====================================================
    # SAVE
    # =====================================================
    out_path = APP_OUT / f"preds_{model_name}.csv"
    out.to_csv(out_path, index=False)

    print("\n✅ Saved predictions to:", out_path)
    print("Columns:", list(out.columns))


# =========================================================
# ENTRYPOINT
# =========================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="linear", choices=["linear", "rf"])
    args = parser.parse_args()

    main(args.model)