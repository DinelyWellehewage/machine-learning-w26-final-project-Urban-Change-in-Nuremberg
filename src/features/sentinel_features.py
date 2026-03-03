import os
import numpy as np
import pandas as pd
import geopandas as gpd

from pystac_client import Client
import planetary_computer as pc
import odc.stac

import rasterio
from rasterstats import zonal_stats

from src.config import CRS_WGS84, CRS_UTM32N, DATA_INTERIM, DATA_PROCESSED


def _stac_catalog():
    return Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace
    )


def _search_s2_items(bbox_wgs84, year: int, cloud_lt: int = 30):
    start = f"{year}-06-01"
    end = f"{year}-08-31"

    catalog = _stac_catalog()

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox_wgs84,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": cloud_lt}},
    )

    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No Sentinel-2 scenes found for {year} with cloud<{cloud_lt}."
        )

    return items


def _select_best_scenes_per_tile(items, per_tile: int = 2):
    tile_dict = {}

    for it in items:
        tile = it.properties.get("s2:mgrs_tile", "UNKNOWN")
        tile_dict.setdefault(tile, []).append(it)

    selected = []
    for tile, tile_items in tile_dict.items():
        tile_items_sorted = sorted(
            tile_items,
            key=lambda x: x.properties.get("eo:cloud_cover", 100)
        )
        selected.extend(tile_items_sorted[:per_tile])

    return selected, list(tile_dict.keys())


def _save_geotiff_from_xarray(xarr, out_path, geobox):
    data = np.nan_to_num(xarr.values, nan=0.0).astype("float32")

    meta = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": geobox.crs,
        "transform": geobox.transform,
        "compress": "deflate",
    }

    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(data, 1)


def build_s2_features_for_year(
    year: int,
    resolution_m: int = 20,
    per_tile_scenes: int = 2,
    cloud_lt: int = 30,
):
    grid = gpd.read_file(
        DATA_PROCESSED / "grid_250m_utm.geojson"
    ).to_crs(CRS_UTM32N)

    boundary = gpd.read_file(
        DATA_PROCESSED / "nuremberg_boundary_utm.geojson"
    ).to_crs(CRS_UTM32N)

    boundary_wgs84 = boundary.to_crs(CRS_WGS84)
    minx, miny, maxx, maxy = boundary_wgs84.total_bounds
    bbox_wgs84 = (float(minx), float(miny), float(maxx), float(maxy))

    items = _search_s2_items(
        bbox_wgs84,
        year=year,
        cloud_lt=cloud_lt
    )

    selected, tiles = _select_best_scenes_per_tile(
        items,
        per_tile=per_tile_scenes
    )

    bands = ["B02", "B03", "B04", "B08", "B11"]

    ds = odc.stac.load(
        selected,
        bands=bands,
        crs=CRS_UTM32N,
        resolution=resolution_m,
        bbox=bbox_wgs84,
        groupby="solar_day",
        chunks={"x": 2048, "y": 2048},
    )

    comp = ds.median(dim="time", skipna=True).compute()

    nir = comp["B08"].astype("float32")
    red = comp["B04"].astype("float32")
    green = comp["B03"].astype("float32")
    swir = comp["B11"].astype("float32")

    ndvi = (nir - red) / (nir + red + 1e-6)
    ndbi = (swir - nir) / (swir + nir + 1e-6)
    ndwi = (green - nir) / (green + nir + 1e-6)

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)

    geobox = ds.odc.geobox

    paths = {
        "B02_med": DATA_INTERIM / f"s2_{year}_B02_med_{resolution_m}m.tif",
        "B03_med": DATA_INTERIM / f"s2_{year}_B03_med_{resolution_m}m.tif",
        "B04_med": DATA_INTERIM / f"s2_{year}_B04_med_{resolution_m}m.tif",
        "B08_med": DATA_INTERIM / f"s2_{year}_B08_med_{resolution_m}m.tif",
        "B11_med": DATA_INTERIM / f"s2_{year}_B11_med_{resolution_m}m.tif",
        "NDVI_med": DATA_INTERIM / f"s2_{year}_NDVI_med_{resolution_m}m.tif",
        "NDBI_med": DATA_INTERIM / f"s2_{year}_NDBI_med_{resolution_m}m.tif",
        "NDWI_med": DATA_INTERIM / f"s2_{year}_NDWI_med_{resolution_m}m.tif",
    }

    def _save_geotiff_from_xarray(da, out_path, nodata_value: float = NODATA_VALUE):
        """
        Save xarray.DataArray to GeoTIFF with explicit nodata.
        BEHAVIOR-PRESERVING: NaNs are converted to nodata_value (default 0.0).
        """
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    # Ensure 2D
    arr = da.values
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")

    # Behavior-preserving: NaN -> 0.0 (or nodata_value)
    arr = np.nan_to_num(arr, nan=nodata_value).astype(np.float32, copy=False)

    # Build georeferencing
    # da is typically indexed as (y, x) with coords in target CRS
    height, width = arr.shape
    x_coords = da["x"].values
    y_coords = da["y"].values

    # Use bounds derived from coords (works for evenly spaced grids)
    xmin, xmax = float(x_coords.min()), float(x_coords.max())
    ymin, ymax = float(y_coords.min()), float(y_coords.max())

    transform = from_bounds(xmin, ymin, xmax, ymax, width, height)

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=da.rio.crs if hasattr(da, "rio") else None,
        transform=transform,
        nodata=nodata_value,
        compress="deflate",
        predictor=2,
    ) as dst:
        dst.write(arr, 1)

    def zonal_median(tif_path):
        stats = zonal_stats(grid, raster_path,stats=["median"], nodata= NODATA_VALUE)
        return [s["median"] for s in stats]

    feat = pd.DataFrame({"grid_id": grid["grid_id"].values})

    for name, p in paths.items():
        feat[name] = zonal_median(p)

    feat["year"] = year

    meta = {
        "year": year,
        "tiles": tiles,
        "n_scenes_total": len(items),
        "n_scenes_selected": len(selected),
        "resolution_m": resolution_m,
        "cloud_lt": cloud_lt,
        "per_tile_scenes": per_tile_scenes,
    }

    return feat, meta
