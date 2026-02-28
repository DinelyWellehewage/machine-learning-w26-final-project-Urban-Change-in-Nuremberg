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
    # This is where we "call the API" entrypoint (connect to STAC service)
    return Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace
    )


def _search_s2_items(bbox_wgs84, year: int, cloud_lt: int = 30):
    """
    Search Sentinel-2 L2A items for a given year in a summer window.
    """
    catalog = _stac_catalog()

    # Summer window reduces seasonal variation and clouds.
    start = f"{year}-06-01"
    end = f"{year}-08-31"
    
    # Retrieves all scenes in summer window over bbox.
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox_wgs84,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": cloud_lt}},
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No Sentinel-2 scenes found for {year} with cloud<{cloud_lt} in summer window.")
    return items


def _select_best_scenes_per_tile(items, per_tile: int = 2):
    """
    Ensure full spatial coverage: select a few lowest-cloud scenes per tile.
    """
    tile_dict = {}
    for it in items:
        tile = it.properties.get("s2:mgrs_tile", "UNKNOWN")
        tile_dict.setdefault(tile, []).append(it)

    selected = []
    for tile, tile_items in tile_dict.items():
        tile_items_sorted = sorted(tile_items, key=lambda x: x.properties.get("eo:cloud_cover", 100))
        selected.extend(tile_items_sorted[:per_tile])

    return selected, list(tile_dict.keys())


def _save_geotiff_from_xarray(xarr, out_path, geobox):
    """
    Save xarray DataArray to GeoTIFF using rasterio and geobox transform/CRS.
    """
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


def build_s2_features_for_year(year: int, resolution_m: int = 20, per_tile_scenes: int = 2, cloud_lt: int = 30):
    """
    Build Sentinel-2 features (band medians + NDVI/NDBI/NDWI) per 250m grid cell for a given year.

    Returns a DataFrame with columns:
      grid_id, B02_med, B03_med, B04_med, B08_med, B11_med, NDVI_med, NDBI_med, NDWI_med
    Also writes intermediate rasters to data/interim for debugging/reuse.
    """
    # Load fixed grid and boundary
    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson").to_crs(CRS_UTM32N)
    boundary = gpd.read_file(DATA_PROCESSED / "nuremberg_boundary_utm.geojson").to_crs(CRS_UTM32N)

    # Bounding box in WGS84 for STAC search (fast and reliable)
    boundary_wgs84 = boundary.to_crs(CRS_WGS84)
    minx, miny, maxx, maxy = boundary_wgs84.total_bounds
    bbox_wgs84 = (float(minx), float(miny), float(maxx), float(maxy))

    # 1) Search scenes (API query happens here)
    items = _search_s2_items(bbox_wgs84, year=year, cloud_lt=cloud_lt)

    # 2) Select per-tile scenes to ensure full coverage
    selected, tiles = _select_best_scenes_per_tile(items, per_tile=per_tile_scenes)

    # Bands: (B11 is SWIR, useful for built-up index)
    bands = ["B02", "B03", "B04", "B08", "B11"]

    # 3) Load data cube (reproject to UTM, set resolution)
    ds = odc.stac.load(
        selected,
        bands=bands,
        crs=CRS_UTM32N,
        resolution=resolution_m,
        bbox=bbox_wgs84,        # bbox is in WGS84; odc-stac handles it
        groupby="solar_day",
        chunks={"x": 2048, "y": 2048},
    )

    # 4) Median composite over time (reduces cloud influence)
    comp = ds.median(dim="time", skipna=True).compute()

    # 5) Indices
    nir = comp["B08"].astype("float32")
    red = comp["B04"].astype("float32")
    green = comp["B03"].astype("float32")
    swir = comp["B11"].astype("float32")

    ndvi = (nir - red) / (nir + red + 1e-6)
    ndbi = (swir - nir) / (swir + nir + 1e-6)
    ndwi = (green - nir) / (green + nir + 1e-6)

    # 6) Save rasters (interim) so zonal_stats is stable and debuggable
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

    _save_geotiff_from_xarray(comp["B02"], paths["B02_med"], geobox)
    _save_geotiff_from_xarray(comp["B03"], paths["B03_med"], geobox)
    _save_geotiff_from_xarray(comp["B04"], paths["B04_med"], geobox)
    _save_geotiff_from_xarray(comp["B08"], paths["B08_med"], geobox)
    _save_geotiff_from_xarray(comp["B11"], paths["B11_med"], geobox)
    _save_geotiff_from_xarray(ndvi, paths["NDVI_med"], geobox)
    _save_geotiff_from_xarray(ndbi, paths["NDBI_med"], geobox)
    _save_geotiff_from_xarray(ndwi, paths["NDWI_med"], geobox)

    # 7) Zonal medians: aggregate per grid cell
    def zonal_median(tif_path):
        stats = zonal_stats(grid, str(tif_path), stats=["median"], nodata=0)
        return [s["median"] for s in stats]

    feat = pd.DataFrame({"grid_id": grid["grid_id"].values})
    for name, p in paths.items():
        feat[name] = zonal_median(p)

    # Debug info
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
