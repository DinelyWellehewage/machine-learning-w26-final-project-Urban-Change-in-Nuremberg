import json
import numpy as np
import pandas as pd
import geopandas as gpd
import streamlit as st
import pydeck as pdk

DATA_PATH = "outputs/app/app_2020_2021.geojson"

st.set_page_config(
    page_title="Nuremberg Urban Change (2020→2021)",
    layout="wide"
)

st.title("Nuremberg Urban Change (2020→2021)")
st.caption(
    "Spatial modeling of built-up land-cover change using "
    "Sentinel-2 features and ESA WorldCover labels."
)

# =========================================================
# Load GeoJSON
# =========================================================
with open(DATA_PATH, "r", encoding="utf-8") as f:
    gj = json.load(f)

# Convert to GeoDataFrame
gdf = gpd.GeoDataFrame.from_features(gj["features"])

# Set CRS if missing (UTM 32N)
if gdf.crs is None:
    gdf = gdf.set_crs("EPSG:32632", allow_override=True)

# Convert to WGS84 for mapping
gdf = gdf.to_crs("EPSG:4326")

# Extract properties
df = pd.DataFrame([feat["properties"] for feat in gj["features"]])

# Safe check
if "d_built_true" not in df.columns:
    st.error("Column 'd_built_true' not found in GeoJSON.")
    st.write("Available columns:", df.columns)
    st.stop()

# Map center
center_lon = gdf.geometry.centroid.x.mean()
center_lat = gdf.geometry.centroid.y.mean()

# =========================================================
# Model Selection
# =========================================================
model_choice = st.selectbox(
    "Select Model",
    ["linear", "rf"]
)

# =========================================================
# Layer Selection
# =========================================================
layer_choice = st.selectbox(
    "Select Layer",
    [
        "d_built_true",
        f"d_built_pred_{model_choice}",
        f"abs_error_{model_choice}"
    ],
    index=1
)

# =========================================================
# Color Scaling
# =========================================================
vals = pd.to_numeric(df[layer_choice], errors="coerce")

vmin = float(np.nanquantile(vals, 0.05))
vmax = float(np.nanquantile(vals, 0.95))

if vmin == vmax:
    vmin -= 1e-6
    vmax += 1e-6

get_fill = f"""
[
  255 * (properties.{layer_choice} - {vmin}) / ({vmax} - {vmin}),
  80,
  255 * (1 - (properties.{layer_choice} - {vmin}) / ({vmax} - {vmin})),
  170
]
"""

layer = pdk.Layer(
    "GeoJsonLayer",
    data=gj,
    pickable=True,
    filled=True,
    stroked=True,
    get_fill_color=get_fill,
    get_line_color=[40, 40, 40, 80],
    line_width_min_pixels=1,
)

tooltip = {
    "html": """
    <b>grid_id:</b> {grid_id}<br/>
    <b>True Δ built:</b> {d_built_true}<br/>
    <b>Pred (Linear):</b> {d_built_pred_linear}<br/>
    <b>Error (Linear):</b> {abs_error_linear}<br/>
    <b>Pred (RF):</b> {d_built_pred_rf}<br/>
    <b>Error (RF):</b> {abs_error_rf}<br/>
    """,
    "style": {"backgroundColor": "white", "color": "black"},
}

view_state = pdk.ViewState(
    longitude=center_lon,
    latitude=center_lat,
    zoom=11.2,
    pitch=0
)

st.pydeck_chart(
    pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip
    )
)

# =========================================================
# Random Forest Analysis Section
# =========================================================
if model_choice == "rf":

    st.markdown("## Random Forest Performance")

    RF_METRICS = {
        "Test R²": 0.2648,
        "Test MAE": 0.01345,
        "Sign Accuracy": 0.7619,
        "False Change Rate": 0.0952
    }

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test R²", f"{RF_METRICS['Test R²']:.3f}")
    col2.metric("Test MAE", f"{RF_METRICS['Test MAE']:.4f}")
    col3.metric("Sign Accuracy", f"{RF_METRICS['Sign Accuracy']*100:.1f}%")
    col4.metric("False Change Rate", f"{RF_METRICS['False Change Rate']*100:.1f}%")

    st.markdown("## Feature Importance")

    try:
        importance_df = pd.read_csv("outputs/app/rf_feature_importance.csv")
        top10 = importance_df.head(10)
        st.bar_chart(top10.set_index("feature")["importance"])
    except:
        st.warning("Feature importance file not found.")

# =========================================================
# Interpretation Section
# =========================================================
with st.expander("How to interpret"):
    st.markdown("""
- **d_built_true**: Observed built-up fraction change (2021 − 2020).
- **Prediction**: Model estimate using Sentinel-2 features.
- **Absolute Error**: |Prediction − True|.
- Spatial holdout ensures realistic generalization.
- Random Forest captures nonlinear spectral interactions.
""")