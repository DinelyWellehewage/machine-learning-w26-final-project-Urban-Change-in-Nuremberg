from src.utils_dirs import ensure_dirs
from src.config import DATA_PROCESSED
from src.geo.boundary import get_nuremberg_boundary
from src.geo.grid import make_grid

def main():
    ensure_dirs()

    boundary = get_nuremberg_boundary()
    grid = make_grid(boundary)

    boundary_path = DATA_PROCESSED / "nuremberg_boundary_utm.geojson"
    grid_path = DATA_PROCESSED / "grid_250m_utm.geojson"

    boundary.to_file(boundary_path, driver="GeoJSON")
    grid.to_file(grid_path, driver="GeoJSON")

    print("Saved:")
    print(" -", boundary_path)
    print(" -", grid_path)
    print("Grid cells:", len(grid))
    print("Total grid area (km^2):", round(grid["area_m2"].sum() / 1e6, 2))

if __name__ == "__main__":
    main()
