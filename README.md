# Project Specification – Mapping Urban Change in Nuremberg
Machine learning project for Mapping Urban Change in Nuremberg 

## 1. Study Area

City of Nuremberg, Germany.

## 2. Spatial Unit

250m × 250m grid covering the city boundary.  
Grid is fixed across all years.

## 3. Time Periods

* Year A: 2020  
* Year B: 2021  

## 4. Labels (from ESA WorldCover)

For each grid cell and year:

* built_up proportion  
* vegetation proportion (merged vegetation classes)  
* water proportion  
* other proportion  

Change labels:

* Δbuilt_up = built_up_2021 − built_up_2020  
* Δvegetation = vegetation_2021 − vegetation_2020  
* Δwater = water_2021 − water_2020  

## 5. Features (from Sentinel-2)

For each year:

* Median B02- Blue, B03 - Green, B04 - Red, B08 - NIR, B11  
* NDVI  -> vegetation health
* NDBI  → built-up indicator
* NDWI  -> water presence
* Valid pixel ratio (cloud/missing proxy)  

Change modeling approach:  
We will use concatenated features:  
[features_2020, features_2021]

## 6. Models

* Model 1 (interpretable): Linear Regression  
* Model 2 (nonlinear): Random Forest  

## 7. Evaluation Strategy

* Spatial holdout (east 25% of city)  
* Metrics:

  * MAE  
  * R²  
  * Sign accuracy for change  
  * False change rate  

## 8. Uncertainty

Bootstrap ensemble (50 runs)

## 9. Interactive Product

Streamlit dashboard with:

* Map  
* Time selection  
* Composition layer  
* Change layer  
* Uncertainty overlay  
* Limitations explanation  


```
python -m src.geo.run_make_boundary_and_grid
```

Run for both years to create labels

```
python -m src.labels.run_worldcover_labels --year 2020
python -m src.labels.run_worldcover_labels --year 2021

```
Run for both years 

```
python -m src.features.run_sentinel_features --year 2020
python -m src.features.run_sentinel_features --year 2021
```

Build Final Modeling Dataset + Change Labels

```
python -m src.datasets.build_dataset
```


Train Interpretable Linear Model for Change

```
python -m src.models.train_linear_change
```

Export model predictions

```
python -m src.models.predict_and_export --model linear
```

Build one GeoJSON for the app

```
python -m src.app.build_app_geojson
```
Random Forest Analysis

```
python -m src.models.train_rf_change
```
# Analysis of Random Forest not included in dashboard yet

Streamlit dashboard

```
streamlit run src/app/app.py
```
