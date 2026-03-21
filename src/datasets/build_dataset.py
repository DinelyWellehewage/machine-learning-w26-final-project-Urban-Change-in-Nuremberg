import geopandas as gpd
import pandas as pd
import numpy as np

from src.config import DATA_PROCESSED, CRS_UTM32N


def build_final_dataset():

    # =====================================================
    # Load grid (centroids)
    # =====================================================
    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson").to_crs(CRS_UTM32N)
    grid_df = grid[["grid_id", "cx", "cy"]].copy()

    # =====================================================
    # Load labels
    # =====================================================
    lab_2020 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2020.geojson")
    lab_2021 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2021.geojson")

    lab_2020 = lab_2020.drop(columns="geometry")
    lab_2021 = lab_2021.drop(columns="geometry")

    # =====================================================
    # Load features
    # =====================================================
    feat_2020 = pd.read_csv(DATA_PROCESSED / "features_s2_2020.csv")
    feat_2021 = pd.read_csv(DATA_PROCESSED / "features_s2_2021.csv")

    # =====================================================
    # Rename features with year suffix
    # =====================================================
    feat_2020 = feat_2020.rename(
        columns={c: f"{c}_2020" for c in feat_2020.columns if c not in ["grid_id", "year"]}
    )

    feat_2021 = feat_2021.rename(
        columns={c: f"{c}_2021" for c in feat_2021.columns if c not in ["grid_id", "year"]}
    )

    # =====================================================
    # Merge all
    # =====================================================
    df = grid_df.merge(lab_2020, on="grid_id", how="left")
    df = df.merge(lab_2021, on="grid_id", how="left")
    df = df.merge(feat_2020.drop(columns=["year"]), on="grid_id", how="left")
    df = df.merge(feat_2021.drop(columns=["year"]), on="grid_id", how="left")

    # =====================================================
    # Remove duplicate columns (_x, _y)
    # =====================================================
    df = df.loc[:, ~df.columns.str.endswith("_x")]
    df = df.loc[:, ~df.columns.str.endswith("_y")]

    # =====================================================
    # 🎯 Create CHANGE TARGETS
    # =====================================================
    df["d_built"] = df["built_up_prop_2021"] - df["built_up_prop_2020"]
    df["d_veg"] = df["veg_prop_2021"] - df["veg_prop_2020"]
    df["d_water"] = df["water_prop_2021"] - df["water_prop_2020"]

    # =====================================================
    # 🚀 Sentinel DIFF FEATURES (SAFE)
    # =====================================================
    for col in df.columns:
        if col.endswith("_2020") and ("B" in col or "ND" in col):
            base = col.replace("_2020", "")
            col_2021 = f"{base}_2021"

            if col_2021 in df.columns:
                df[f"{base}_diff"] = df[col_2021] - df[col]

    # =====================================================
    # 🧠 Spatial features
    # =====================================================
    df["cx_norm"] = (df["cx"] - df["cx"].mean()) / df["cx"].std()
    df["cy_norm"] = (df["cy"] - df["cy"].mean()) / df["cy"].std()
    df["dist_center"] = np.sqrt(df["cx_norm"]**2 + df["cy_norm"]**2)

    # =====================================================
    # 🧠 Interaction features (urban signal)
    # =====================================================
    if "NDVI_med_2021" in df.columns and "NDBI_med_2021" in df.columns:
        df["NDVI_NDBI_ratio_2021"] = df["NDVI_med_2021"] / (df["NDBI_med_2021"] + 1e-6)

    if "NDVI_med_2020" in df.columns and "NDBI_med_2020" in df.columns:
        df["NDVI_NDBI_ratio_2020"] = df["NDVI_med_2020"] / (df["NDBI_med_2020"] + 1e-6)

    if "NDVI_NDBI_ratio_2021" in df.columns and "NDVI_NDBI_ratio_2020" in df.columns:
        df["NDVI_NDBI_ratio_diff"] = df["NDVI_NDBI_ratio_2021"] - df["NDVI_NDBI_ratio_2020"]

    # =====================================================
    # 🧹 Data quality filtering
    # =====================================================
    if "valid_pixel_ratio_2020" in df.columns:
        df = df[df["valid_pixel_ratio_2020"] > 0.7]

    if "valid_pixel_ratio_2021" in df.columns:
        df = df[df["valid_pixel_ratio_2021"] > 0.7]

    # =====================================================
    # Drop NaNs
    # =====================================================
    df = df.dropna()

    # =====================================================
    # Final info
    # =====================================================
    print("Final dataset shape:", df.shape)
    print("\nNaN counts:\n", df.isna().sum())

    return df


if __name__ == "__main__":
    df = build_final_dataset()

    out_path = DATA_PROCESSED / "modeling_dataset_2020_2021.csv"
    df.to_csv(out_path, index=False)

    print("\nSaved:", out_path)