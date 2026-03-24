# 🌍 Mapping Urban Change in Nuremberg

This project uses **machine learning and satellite imagery** to detect and quantify **urban land cover changes** in Nuremberg, Germany between **2020 and 2021**.

We combine **Sentinel-2 imagery** with **ESA WorldCover labels** to model changes in:

- Built-up areas
- Vegetation
- Water

The final output is an **interactive Streamlit dashboard** for exploring spatial patterns of urban change and uncertainty.

---

## 📊 Project Overview

**Pipeline:**

Sentinel-2 → Feature Engineering → ML Models → Change Prediction → Dashboard

**Goal:**  
Predict land cover changes at a **250m grid level** using interpretable and nonlinear models.

---

## 📍 Study Area

- City: **Nuremberg, Germany**
- Spatial resolution: **250m × 250m grid**
- Grid is fixed across all years

---

## ⏳ Time Period

- Year A: 2020
- Year B: 2021

---

## 🏷️ Labels (ESA WorldCover)

For each grid cell and year:

- Built-up proportion
- Vegetation proportion (merged classes)
- Water proportion
- Other proportion

### Change Targets

- Δbuilt_up = built_up_2021 − built_up_2020
- Δvegetation = vegetation_2021 − vegetation_2020
- Δwater = water_2021 − water_2020

---

## 🛰️ Features (Sentinel-2)

For each year:

**Spectral bands (median):**

- B02 (Blue)
- B03 (Green)
- B04 (Red)
- B08 (NIR)
- B11

**Derived indices:**

- NDVI → vegetation health
- NDBI → built-up detection
- NDWI → water presence

**Quality metric:**

- Valid pixel ratio (cloud / missing proxy)

### Change Modeling Input

Features are concatenated:

[features_2020, features_2021]

---

## 🤖 Models

- **Linear Regression** (interpretable baseline)
- **Random Forest** (nonlinear model)

---

## 📏 Evaluation Strategy

- Spatial holdout: **East 25% of the city**

**Metrics:**

- MAE (Mean Absolute Error)
- R² score
- Sign accuracy (direction of change)
- False change rate

---

## 📉 Uncertainty Estimation

- Bootstrap ensemble (**50 runs**)
- Used to quantify prediction stability

---

## 🖥️ Interactive Dashboard

Built with **Streamlit**, includes:

- Map visualization
- Time selection
- Land cover composition layer
- Change layer
- Uncertainty overlay
- Explanation of limitations

---

## 🚀 Quick Start

### Requirements

- Python 3.10+
- Internet connection (data fetched from ESA Planetary Computer)

### Run Full Pipeline

git clone <repo-url>
cd machine-learning-w26-final-project-dev-model-exploration
python run.py

This will:

- Create a virtual environment
- Install dependencies
- Download data
- Generate features and labels
- Train models
- Export predictions
- Prepare dashboard data

### Launch Dashboard

```bash
python run.py --app
```

---

## ⚙️ Manual Pipeline Execution

```bash
python -m src.geo.run_make_boundary_and_grid

python -m src.labels.run_worldcover_labels --year 2020
python -m src.labels.run_worldcover_labels --year 2021

python -m src.features.run_sentinel_features --year 2020
python -m src.features.run_sentinel_features --year 2021

python -m src.datasets.build_dataset

python -m src.models.train_linear_change
python -m src.models.train_rf_change

python -m src.models.predict_and_export --model linear -n_boot 30
python -m src.models.predict_and_export --model rf -n_boot 30

python -m src.app.build_app_geojson

streamlit run src/app/app.py
```

---

## 📁 Project Structure

    src/

      ├── geo/ # Boundary + grid creation  
      ├── labels/ # ESA WorldCover processing  
      ├── features/ # Sentinel-2 feature extraction  
      ├── datasets/ # Dataset assembly  
      ├── models/ # Training + prediction  
      └── app/ # Streamlit dashboard

---

## 📦 Outputs

- Processed dataset (grid-level features + labels)
- Trained models
- Prediction outputs
- GeoJSON for dashboard visualization

---

## ⚠️ Limitations

- Short time horizon (2020–2021)
- Sentinel-2 resolution limits small-scale changes
- Cloud coverage may affect feature quality
- ESA WorldCover label noise

---

## 🧠 Future Improvements

- Add more years (time series modeling)
- Use deep learning (CNNs / temporal models)
- Incorporate additional data (e.g., OpenStreetMap)
- Improve spatial resolution
