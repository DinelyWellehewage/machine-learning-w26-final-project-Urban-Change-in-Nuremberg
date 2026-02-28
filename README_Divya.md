Spatial Design & Label Construction (Divya)

This document summarizes the completed work for the **Data Acquisition, Spatial Design, Feature Engineering, and Label Construction (A+B components)** of the project.

The modeling and explainability components are handled separately.

---

## 1. Study Configuration

* Study area: Nuremberg
* Spatial unit: 250m × 250m fixed grid
* Coordinate system: EPSG:32632 (UTM Zone 32N)
* Temporal coverage: 2020 and 2021

All spatial processing was performed in UTM to ensure accurate area and distance calculations.

---

## 2. Spatial Design

* A fixed 250m grid was generated and clipped to the Nuremberg boundary.
* All datasets were reprojected to EPSG:32632 before aggregation.
* Resolution mismatch handled via zonal aggregation:

  * Sentinel-2 processed at 20m resolution.
  * ESA WorldCover native resolution: 10m.
  * Both aggregated to 250m grid cells.

This ensures spatial consistency across time and data sources.

---

## 3. Sentinel-2 Feature Preparation

For each year (2020, 2021):

* Data accessed via STAC (Planetary Computer).
* Summer window used: June–August.
* Cloud filter: < 30%.
* Median composite applied across selected scenes.
* Processing resolution: 20m.

Extracted bands:

* B02 (Blue)
* B03 (Green)
* B04 (Red)
* B08 (Near Infrared)
* B11 (Shortwave Infrared)

Derived indices:

* NDVI
* NDBI
* NDWI

Features were aggregated to the 250m grid using zonal median statistics.

---

## 4. Land-Cover Label Construction (ESA WorldCover)

For each grid cell, land-cover proportions were computed for:

* built_up
* vegetation
* water
* other

The proportions per grid cell sum to 1.

---

## 5. Change Label Definition

Change values were computed as:

* d_built = built_up_2021 − built_up_2020
* d_veg
* d_water
* d_other

These represent proportional land-cover change between 2020 and 2021.

---

## 6. Data Cleaning and Quality Control

* Grid cells with area < 100 m² (boundary sliver polygons) were removed.
* Missing Sentinel feature cells were investigated.
* After cleaning, the final dataset contains 3287 valid grid cells.
* No remaining NaN values exist in the modeling dataset.

---

## 7. Identified Data Issues

The following non-trivial data issues were identified:

1. Boundary sliver polygons caused unstable label proportions.
2. Missing Sentinel features in a small subset of cells due to nodata handling and cloud effects.
3. Potential classification noise in ESA WorldCover (not corrected due to scope limitations and lack of ground truth).

---

## 8. Final Modeling Dataset

File:

```
data/processed/modeling_dataset_final.csv
```

Contains:

* grid_id
* cx, cy (UTM coordinates)
* Land-cover proportions (2020 and 2021)
* Sentinel spectral features (2020 and 2021)
* Change labels (Δ values)

This dataset is clean, spatially aligned, and ready for modeling.

---

## 9. Reproducibility

Sentinel features can be regenerated using:

```
python -m src.features.run_sentinel_features --year 2020
python -m src.features.run_sentinel_features --year 2021
```

All dependencies are listed in `requirements.txt`.

---


