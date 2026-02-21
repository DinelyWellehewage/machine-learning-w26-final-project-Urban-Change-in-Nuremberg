import geopandas as gpd
import pandas as pd

from src.config import DATA_PROCESSED, APP_OUT, CRS_WGS84
from src.utils_dirs import ensure_dirs

def main():
    ensure_dirs()
    APP_OUT.mkdir(parents=True, exist_ok=True)

    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson")
    # Add centroids in WGS84 for map centering
    grid = grid.to_crs(CRS_WGS84)
    grid["centroid_lon"] = grid.geometry.centroid.x
    grid["centroid_lat"] = grid.geometry.centroid.y

    # Labels (so you can show truth layers too)
    lab20 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2020.geojson").drop(columns="geometry")
    lab21 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2021.geojson").drop(columns="geometry")

    g = grid.merge(lab20, on="grid_id", how="left").merge(lab21, on="grid_id", how="left")
    g["d_built_true"] = g["built_up_prop_2021"] - g["built_up_prop_2020"]

    # Predictions
    pred_lin = pd.read_csv(APP_OUT / "preds_linear.csv")[["grid_id", "d_built_pred", "abs_error", "split"]]
    pred_lin = pred_lin.rename(columns={
        "d_built_pred": "d_built_pred_linear",
        "abs_error": "abs_error_linear",
        "split": "split_linear"
    })

    g = g.merge(pred_lin, on="grid_id", how="left")

    # If RF exists, merge too (optional)
    rf_path = APP_OUT / "preds_rf.csv"
    if rf_path.exists():
        pred_rf = pd.read_csv(rf_path)[["grid_id", "d_built_pred", "abs_error", "split"]]
        pred_rf = pred_rf.rename(columns={
            "d_built_pred": "d_built_pred_rf",
            "abs_error": "abs_error_rf",
            "split": "split_rf"
        })
        g = g.merge(pred_rf, on="grid_id", how="left")

    out_path = APP_OUT / "app_2020_2021.geojson"
    g.to_file(out_path, driver="GeoJSON")
    print("Saved:", out_path)

if __name__ == "__main__":
    main()