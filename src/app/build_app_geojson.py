import geopandas as gpd
import pandas as pd

from src.config import DATA_PROCESSED, APP_OUT, CRS_WGS84
from src.utils_dirs import ensure_dirs


def add_composition_eval_columns(g, model_suffix):
    targets = [
        ("built_up_prop", "d_built"),
        ("veg_prop", "d_veg"),
        ("water_prop", "d_water"),
    ]

    for comp_prefix, change_prefix in targets:
        pred_2021_col = f"{comp_prefix}_2021_pred_{model_suffix}"
        true_2021_col = f"{comp_prefix}_2021"
        abs_err_col = f"{comp_prefix}_2021_abs_error_{model_suffix}"
        unc_col = f"{comp_prefix}_2021_uncertainty_{model_suffix}"
        change_unc_col = f"{change_prefix}_uncertainty_{model_suffix}"

        if pred_2021_col in g.columns:
            g[abs_err_col] = (g[true_2021_col] - g[pred_2021_col]).abs()

        if change_unc_col in g.columns:
            g[unc_col] = g[change_unc_col]

    return g


def main():
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson")
    grid_wgs = grid.to_crs(CRS_WGS84)
    grid_wgs["centroid_lon"] = grid_wgs.geometry.centroid.x
    grid_wgs["centroid_lat"] = grid_wgs.geometry.centroid.y
    grid = grid_wgs

    lab20 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2020.geojson").drop(columns="geometry")
    lab21 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2021.geojson").drop(columns="geometry")

    g = grid.merge(lab20, on="grid_id", how="left").merge(lab21, on="grid_id", how="left")

    g["d_built_true"] = g["built_up_prop_2021"] - g["built_up_prop_2020"]
    g["d_veg_true"] = g["veg_prop_2021"] - g["veg_prop_2020"]
    g["d_water_true"] = g["water_prop_2021"] - g["water_prop_2020"]

    pred_lin = pd.read_csv(APP_OUT / "preds_linear.csv")
    pred_lin = pred_lin[[
        "grid_id", "split",
        "d_built_pred", "d_built_uncertainty", "d_built_abs_error",
        "d_veg_pred", "d_veg_uncertainty", "d_veg_abs_error",
        "d_water_pred", "d_water_uncertainty", "d_water_abs_error",
        "built_up_prop_2021_pred",
        "veg_prop_2021_pred",
        "water_prop_2021_pred",
    ]].rename(columns={
        "split": "split_linear",
        "d_built_pred": "d_built_pred_linear",
        "d_built_uncertainty": "d_built_uncertainty_linear",
        "d_built_abs_error": "d_built_abs_error_linear",
        "d_veg_pred": "d_veg_pred_linear",
        "d_veg_uncertainty": "d_veg_uncertainty_linear",
        "d_veg_abs_error": "d_veg_abs_error_linear",
        "d_water_pred": "d_water_pred_linear",
        "d_water_uncertainty": "d_water_uncertainty_linear",
        "d_water_abs_error": "d_water_abs_error_linear",
        "built_up_prop_2021_pred": "built_up_prop_2021_pred_linear",
        "veg_prop_2021_pred": "veg_prop_2021_pred_linear",
        "water_prop_2021_pred": "water_prop_2021_pred_linear",
    })

    g = g.merge(pred_lin, on="grid_id", how="left")
    g = add_composition_eval_columns(g, "linear")

    rf_path = APP_OUT / "preds_rf.csv"
    if rf_path.exists():
        pred_rf = pd.read_csv(rf_path)
        pred_rf = pred_rf[[
            "grid_id", "split",
            "d_built_pred", "d_built_uncertainty", "d_built_abs_error",
            "d_veg_pred", "d_veg_uncertainty", "d_veg_abs_error",
            "d_water_pred", "d_water_uncertainty", "d_water_abs_error",
            "built_up_prop_2021_pred",
            "veg_prop_2021_pred",
            "water_prop_2021_pred",
        ]].rename(columns={
            "split": "split_rf",
            "d_built_pred": "d_built_pred_rf",
            "d_built_uncertainty": "d_built_uncertainty_rf",
            "d_built_abs_error": "d_built_abs_error_rf",
            "d_veg_pred": "d_veg_pred_rf",
            "d_veg_uncertainty": "d_veg_uncertainty_rf",
            "d_veg_abs_error": "d_veg_abs_error_rf",
            "d_water_pred": "d_water_pred_rf",
            "d_water_uncertainty": "d_water_uncertainty_rf",
            "d_water_abs_error": "d_water_abs_error_rf",
            "built_up_prop_2021_pred": "built_up_prop_2021_pred_rf",
            "veg_prop_2021_pred": "veg_prop_2021_pred_rf",
            "water_prop_2021_pred": "water_prop_2021_pred_rf",
        })
        g = g.merge(pred_rf, on="grid_id", how="left")
        g = add_composition_eval_columns(g, "rf")

    out_path = APP_OUT / "app_2020_2021.geojson"
    g.to_file(out_path, driver="GeoJSON")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()