import geopandas as gpd
import osmnx as ox

from src.config import CRS_WGS84, CRS_UTM32N

def get_nuremberg_boundary() -> gpd.GeoDataFrame:
    """
    Fetch Nuremberg city boundary from OpenStreetMap and return as GeoDataFrame in UTM32N.
    """
    place = "Nürnberg, Bavaria, Germany" 
    gdf = ox.geocode_to_gdf(place)

    # Dissolve in case multiple geometries are returned
    boundary_wgs84 = gdf.dissolve().reset_index(drop=True)[["geometry"]]
    boundary_wgs84 = boundary_wgs84.set_crs(CRS_WGS84)

    # Project to metric CRS for grid generation
    boundary_utm = boundary_wgs84.to_crs(CRS_UTM32N)
    return boundary_utm
