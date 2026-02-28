# Dataset Preparation Log – Nuremberg Urban Change Project

## 1. Study Area
Nuremberg, Germany  
250m x 250m fixed grid (3322 cells)

## 2. Labels – ESA WorldCover
Downloaded:
- WorldCover 2020 v100 (Tile N48E009)
- WorldCover 2021 v200 (Tile N48E009)

Merged land cover classes:

Vegetation = {10, 20, 30, 40}
Built-up = {50}
Water = {80}
Other = {60, 70, 90, 95, 100}

Generated:
- Grid boundary (UTM32N)
- 250m grid
- Per-cell land-cover proportions for 2020 and 2021
- Change labels (Δbuilt_up, Δvegetation, Δwater)

Saved:
data/processed/labels/worldcover_labels_2020_2021.csv

## 3. Sentinel-2 Data

Tile used: T32UPV  
Processing level: L2A  

### 2020 scenes downloaded (low cloud coverage)
- 2020-06-12
- 2020-07-22
- 2020-07-30
- 2020-08-06
- 2020-08-21
- 2020-09-20

### 2021 scenes downloaded (≤15% cloud)
- 2021-07-30
- 2021-08-09
- 2021-08-14
- 2021-09-03
- 2021-09-08
- 2021-09-23

Raw Sentinel data stored locally in:
data/raw/sentinel2/

## 4. Next Step
Generate yearly median composites and extract features:
- B02, B03, B04, B08, B11
- NDVI
- NDBI
- NDWI
- Valid pixel ratio

Dataset setup completed.
