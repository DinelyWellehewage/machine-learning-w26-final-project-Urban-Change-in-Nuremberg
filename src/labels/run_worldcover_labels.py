import argparse
import geopandas as gpd

from src.utils_dirs import ensure_dirs
from src.config import DATA_PROCESSED, CRS_UTM32N
from src.labels.worldcover_labels import build_worldcover_labels_for_year


def main(year: int):
    ensure_dirs()

    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson").to_crs(CRS_UTM32N)
    boundary = gpd.read_file(DATA_PROCESSED / "nuremberg_boundary_utm.geojson").to_crs(CRS_UTM32N)

    labeled = build_worldcover_labels_for_year(grid, boundary, year=year)

    out_path = DATA_PROCESSED / f"labels_worldcover_{year}.geojson"
    labeled.to_file(out_path, driver="GeoJSON")

    print("Saved:", out_path)
    cols = [f"built_up_prop_{year}", f"veg_prop_{year}", f"water_prop_{year}", f"other_prop_{year}"]
    print(labeled[cols].describe())
    print("NaNs per col:\n", labeled[cols].isna().sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()
    main(args.year)