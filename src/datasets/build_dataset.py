import geopandas as gpd
import pandas as pd

from src.config import DATA_PROCESSED, CRS_UTM32N


def build_final_dataset():

    # Load grid (for centroids)
    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson").to_crs(CRS_UTM32N)
    grid_df = grid[["grid_id", "cx", "cy"]].copy()

    # Load labels
    lab_2020 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2020.geojson")
    lab_2021 = gpd.read_file(DATA_PROCESSED / "labels_worldcover_2021.geojson")

    lab_2020 = lab_2020.drop(columns="geometry")
    lab_2021 = lab_2021.drop(columns="geometry")

    # Load features
    feat_2020 = pd.read_csv(DATA_PROCESSED / "features_s2_2020.csv")
    feat_2021 = pd.read_csv(DATA_PROCESSED / "features_s2_2021.csv")

    # Rename feature columns with year suffix
    feat_2020 = feat_2020.rename(
        columns={c: f"{c}_2020" for c in feat_2020.columns if c not in ["grid_id", "year"]}
    )

    feat_2021 = feat_2021.rename(
        columns={c: f"{c}_2021" for c in feat_2021.columns if c not in ["grid_id", "year"]}
    )

    # Merge everything
    df = grid_df.merge(lab_2020, on="grid_id", how="left")
    df = df.merge(lab_2021, on="grid_id", how="left")
    df = df.merge(feat_2020.drop(columns=["year"]), on="grid_id", how="left")
    df = df.merge(feat_2021.drop(columns=["year"]), on="grid_id", how="left")

    # Remove duplicate centroid/area columns if present
    cols_to_drop = [c for c in df.columns if c.endswith("_x") or c.endswith("_y")]
    df = df.drop(columns=cols_to_drop)

    # --- Create change labels ---
    df["d_built"] = df["built_up_prop_2021"] - df["built_up_prop_2020"]
    df["d_veg"] = df["veg_prop_2021"] - df["veg_prop_2020"]
    df["d_water"] = df["water_prop_2021"] - df["water_prop_2020"]

    return df


if __name__ == "__main__":
    df = build_final_dataset()

    out_path = DATA_PROCESSED / "modeling_dataset_2020_2021.csv"
    df.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("Shape:", df.shape)
    print("\nNaN counts:\n", df.isna().sum())