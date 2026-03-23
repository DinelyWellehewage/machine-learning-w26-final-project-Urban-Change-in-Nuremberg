import geopandas as gpd
import pandas as pd

from src.config import APP_OUT, CRS_WGS84, DATA_PROCESSED
from src.utils_dirs import ensure_dirs


MODEL_EXPORT_COLS = [
    "grid_id",
    "split",
    "d_built_pred", "d_built_uncertainty", "d_built_abs_error",
    "d_veg_pred", "d_veg_uncertainty", "d_veg_abs_error",
    "d_water_pred", "d_water_uncertainty", "d_water_abs_error",
    "built_up_prop_2021_pred",
    "veg_prop_2021_pred",
    "water_prop_2021_pred",
    "composition_sum_2021_pred",
    "composition_residual_2021_pred",
    "composition_invalid_2021_pred",
]


def add_composition_eval_columns(gdf, model_suffix):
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

        if pred_2021_col in gdf.columns:
            gdf[abs_err_col] = (gdf[true_2021_col] - gdf[pred_2021_col]).abs()

        if change_unc_col in gdf.columns:
            gdf[unc_col] = gdf[change_unc_col]

    return gdf


def rename_model_columns(df, model_suffix):
    rename_map = {"split": f"split_{model_suffix}"}

    for col in df.columns:
        if col not in {"grid_id", "split"}:
            rename_map[col] = f"{col}_{model_suffix}"

    return df.rename(columns=rename_map)


def load_prediction_table(path, model_suffix):
    pred = pd.read_csv(path)
    pred = pred[MODEL_EXPORT_COLS].copy()
    pred = rename_model_columns(pred, model_suffix)
    return pred


def main():
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson")
    grid_wgs = grid.to_crs(CRS_WGS84)
    grid_wgs["centroid_lon"] = grid_wgs.geometry.centroid.x
    grid_wgs["centroid_lat"] = grid_wgs.geometry.centroid.y

    lab20 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2020.geojson").drop(columns="geometry")
    lab21 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2021.geojson").drop(columns="geometry")

    gdf = grid_wgs.merge(lab20, on="grid_id", how="left").merge(lab21, on="grid_id", how="left")

    gdf["d_built_true"] = gdf["built_up_prop_2021"] - gdf["built_up_prop_2020"]
    gdf["d_veg_true"] = gdf["veg_prop_2021"] - gdf["veg_prop_2020"]
    gdf["d_water_true"] = gdf["water_prop_2021"] - gdf["water_prop_2020"]

    pred_linear = load_prediction_table(APP_OUT / "preds_linear.csv", "linear")
    gdf = gdf.merge(pred_linear, on="grid_id", how="left")
    gdf = add_composition_eval_columns(gdf, "linear")

    rf_path = APP_OUT / "preds_rf.csv"
    if rf_path.exists():
        pred_rf = load_prediction_table(rf_path, "rf")
        gdf = gdf.merge(pred_rf, on="grid_id", how="left")
        gdf = add_composition_eval_columns(gdf, "rf")

    out_path = APP_OUT / "app_2020_2021.geojson"
    gdf.to_file(out_path, driver="GeoJSON")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()