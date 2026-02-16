import math
import geopandas as gpd
from shapely.geometry import box

from src.config import GRID_SIZE_M

def make_grid(boundary_utm: gpd.GeoDataFrame, grid_size_m: int = GRID_SIZE_M) -> gpd.GeoDataFrame:
    """
    Create a square grid (grid_size_m) over the boundary bounding box and clip to boundary.
    Boundary must be in a metric CRS (UTM).
    """
    minx, miny, maxx, maxy = boundary_utm.total_bounds

    # Snap to grid
    minx = math.floor(minx / grid_size_m) * grid_size_m
    miny = math.floor(miny / grid_size_m) * grid_size_m
    maxx = math.ceil(maxx / grid_size_m) * grid_size_m
    maxy = math.ceil(maxy / grid_size_m) * grid_size_m

    cells = []
    cell_id = 0
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            geom = box(x, y, x + grid_size_m, y + grid_size_m)
            cells.append((cell_id, geom))
            cell_id += 1
            y += grid_size_m
        x += grid_size_m

    grid = gpd.GeoDataFrame(cells, columns=["grid_id", "geometry"], crs=boundary_utm.crs)

    # Clip grid to boundary polygon
    boundary_poly = boundary_utm[["geometry"]].copy()
    grid = gpd.overlay(grid, boundary_poly, how="intersection")

    # Add helpful metadata
    grid["area_m2"] = grid.geometry.area
    grid["cx"] = grid.geometry.centroid.x
    grid["cy"] = grid.geometry.centroid.y

    return grid
