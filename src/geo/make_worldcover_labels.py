import geopandas as gpd
import pandas as pd
import numpy as np
from rasterstats import zonal_stats
from pathlib import Path

# --------------------------------------------------
# Base directory (project root)
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

# --------------------------------------------------
# Paths
# --------------------------------------------------
GRID_PATH = BASE_DIR / "data/processed/grid_250m_utm.geojson"
RASTER_2020 = BASE_DIR / "data/raw/worldcover/ESA_WorldCover_10m_2020_v100_N48E009_Map.tif"
RASTER_2021 = BASE_DIR / "data/raw/worldcover/ESA_WorldCover_10m_2021_v200_N48E009_Map.tif"
OUTPUT_PATH = BASE_DIR / "data/processed/grid_with_labels.geojson"

# --------------------------------------------------
# Load grid
# --------------------------------------------------
print("Loading grid...")
grid = gpd.read_file(GRID_PATH)

print("Original CRS:", grid.crs)

# Reproject grid to match WorldCover (EPSG:4326)
grid = grid.to_crs("EPSG:4326")

print("Reprojected CRS:", grid.crs)

# --------------------------------------------------
# Function to compute class proportions
# --------------------------------------------------
def compute_proportions(raster_path, year_label):
    print(f"Processing {year_label}...")

    stats = zonal_stats(
        grid,
        raster_path,
        categorical=True,
        nodata=0
    )

    df = pd.DataFrame(stats).fillna(0)

    # total valid pixels per cell
    df["total"] = df.sum(axis=1)

    # avoid division by zero
    df["total"] = df["total"].replace(0, np.nan)

    # ----------------------------
    # Built-up (class 50)
    # ----------------------------
    df[f"built_{year_label}"] = df.get(50, 0) / df["total"]

    # ----------------------------
    # Vegetation (merged classes)
    # ----------------------------
    veg_classes = [10, 20, 30, 40, 60, 95, 100]

    # Only sum classes that exist in this tile
    existing_veg = [c for c in veg_classes if c in df.columns]

    if len(existing_veg) > 0:
        df[f"veg_{year_label}"] = df[existing_veg].sum(axis=1) / df["total"]
    else:
        df[f"veg_{year_label}"] = 0

    # ----------------------------
    # Water (class 80)
    # ----------------------------
    df[f"water_{year_label}"] = df.get(80, 0) / df["total"]

    return df[
        [
            f"built_{year_label}",
            f"veg_{year_label}",
            f"water_{year_label}"
        ]
    ]

# --------------------------------------------------
# Compute proportions for 2020 and 2021
# --------------------------------------------------
df_2020 = compute_proportions(RASTER_2020, "2020")
df_2021 = compute_proportions(RASTER_2021, "2021")

# --------------------------------------------------
# Merge yearly data
# --------------------------------------------------
df = pd.concat([df_2020, df_2021], axis=1)

# --------------------------------------------------
# Compute change
# --------------------------------------------------
df["delta_built"] = df["built_2021"] - df["built_2020"]
df["delta_veg"] = df["veg_2021"] - df["veg_2020"]
df["delta_water"] = df["water_2021"] - df["water_2020"]


# Attach to grid

grid_final = grid.copy()
grid_final = pd.concat([grid_final.reset_index(drop=True),
                        df.reset_index(drop=True)], axis=1)

print("Saving output...")
grid_final.to_file(OUTPUT_PATH)

print("Done. Labels created successfully.")