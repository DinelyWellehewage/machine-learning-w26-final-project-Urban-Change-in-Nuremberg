from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
APP_OUT = OUTPUTS / "app"

YEARS = [2020, 2021]
GRID_SIZE_M = 250

CRS_WGS84 = "EPSG:4326"
CRS_UTM32N = "EPSG:32632"  # Nuremberg
