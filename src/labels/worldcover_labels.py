import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping
from rasterstats import zonal_stats

from pystac_client import Client
import planetary_computer as pc

from src.config import CRS_WGS84, CRS_UTM32N


# WorldCover class codes (ESA WorldCover)
WC_BUILT = 50
WC_WATER = 80
# Vegetation-like classes: trees(10), shrubland(20), grassland(30), cropland(40), moss/lichen(90)
WC_VEG_SET = {10, 20, 30, 40, 90}


def get_worldcover_item_for_year(catalog: Client, boundary_wgs84_geom, year: int):
    search = catalog.search(
        collections=["esa-worldcover"],
        intersects=boundary_wgs84_geom,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError("No WorldCover items returned for this geometry.")

    # Pick item that mentions the year in id/properties
    candidates = []
    for it in items:
        it_id = (it.id or "").lower()
        props_txt = str(it.properties).lower()
        if str(year) in it_id or str(year) in props_txt:
            candidates.append(it)

    if not candidates:
        raise RuntimeError(
            f"Could not find a WorldCover item for year={year}. "
            f"Example ids: {[it.id for it in items[:10]]}"
        )
    # STAC service returns a list of “items” (tiles) that cover Nuremberg
    return candidates[0]


def build_worldcover_labels_for_year(
    grid_utm: gpd.GeoDataFrame,
    boundary_utm: gpd.GeoDataFrame,
    year: int,
    all_touched: bool = False,
):
    """
    Returns a GeoDataFrame with added columns:
      built_up_prop_YEAR, veg_prop_YEAR, water_prop_YEAR, other_prop_YEAR
    """
    # --- Connect to STAC API (this is the dataset "API call" entry point) ---
    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace
    )

    # STAC search must be in WGS84
    boundary_wgs84 = boundary_utm.to_crs(CRS_WGS84)
    geom_wgs84 = mapping(boundary_wgs84.geometry.iloc[0])

    item = get_worldcover_item_for_year(catalog, geom_wgs84, year)

    asset = item.assets.get("map")
    if asset is None:
        raise RuntimeError(f"WorldCover item {item.id} has no 'map' asset. Assets={list(item.assets.keys())}")

    cog_url = asset.href

    # Clip raster to boundary for speed
    with rasterio.open(cog_url) as src:
        raster_crs = src.crs
        boundary_r = boundary_utm.to_crs(raster_crs)
        geoms = [mapping(boundary_r.geometry.iloc[0])]
        data, transform = mask(src, geoms, crop=True)
        arr = data[0]

        # Save clipped raster metadata so zonal_stats uses correct transform/crs
        clipped_meta = src.meta.copy()
        clipped_meta.update({
            "height": arr.shape[0],
            "width": arr.shape[1],
            "transform": transform
        })

    # Write clipped raster to a temp in-memory file via rasterio MemoryFile
    from rasterio.io import MemoryFile
    with MemoryFile() as memfile:
        with memfile.open(**clipped_meta) as dataset:
            dataset.write(arr, 1)

            # Reproject grid to raster CRS
            grid_r = grid_utm.to_crs(raster_crs)

            zs = zonal_stats(
                grid_r,
                dataset.read(1),
                affine=dataset.transform,
                categorical=True,
                all_touched=all_touched,
                nodata=0
            )

    built_prop = []
    veg_prop = []
    water_prop = []
    other_prop = []

    for d in zs:
        if not d:
            built_prop.append(np.nan)
            veg_prop.append(np.nan)
            water_prop.append(np.nan)
            other_prop.append(np.nan)
            continue

        total = int(sum(d.values()))
        if total == 0:
            built_prop.append(np.nan)
            veg_prop.append(np.nan)
            water_prop.append(np.nan)
            other_prop.append(np.nan)
            continue

        built = int(d.get(WC_BUILT, 0))
        water = int(d.get(WC_WATER, 0))
        veg = int(sum(d.get(k, 0) for k in WC_VEG_SET))
        other = total - (built + water + veg)

        built_prop.append(built / total)
        veg_prop.append(veg / total)
        water_prop.append(water / total)
        other_prop.append(other / total)

    out = grid_utm.copy()
    out[f"built_up_prop_{year}"] = built_prop
    out[f"veg_prop_{year}"] = veg_prop
    out[f"water_prop_{year}"] = water_prop
    out[f"other_prop_{year}"] = other_prop

    return out