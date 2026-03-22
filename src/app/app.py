import json
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pydeck as pdk
import streamlit as st


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Urban Change Dashboard", layout="wide")

# 🔥 FULL WIDTH FIX
st.markdown("""
<style>
.block-container {
    max-width: 100% !important;
    padding-top: 1rem;
    padding-left: 2rem;
    padding-right: 2rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================
st.title("🛰️ Urban Change Intelligence Dashboard")
st.caption("Land-cover change analysis (2020 → 2021)")


# =========================================================
# LOAD DATA
# =========================================================
DATA_PATH = Path("outputs/app/app_2020_2021.geojson")

if not DATA_PATH.exists():
    st.error("GeoJSON not found")
    st.stop()

with open(DATA_PATH) as f:
    gj = json.load(f)

gdf = gpd.GeoDataFrame.from_features(gj["features"])


# =========================================================
# CRS HANDLING
# =========================================================
if gdf.crs is None:
    gdf.set_crs("EPSG:4326", inplace=True)

if gdf.crs.to_string() != "EPSG:4326":
    gdf = gdf.to_crs("EPSG:4326")


# =========================================================
# DATAFRAME
# =========================================================
df = gdf.drop(columns="geometry", errors="ignore")

if "grid_id" not in df.columns:
    df["grid_id"] = np.arange(len(df))


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("Controls")

targets = [c.replace("_true", "") for c in df.columns if c.endswith("_true")]
target = st.sidebar.selectbox("Target Variable", targets)

models = list(set(
    c.split(f"{target}_pred_")[1]
    for c in df.columns
    if c.startswith(f"{target}_pred_")
))
model_choice = st.sidebar.selectbox("Model", models)

true_col = f"{target}_true"
pred_col = f"{target}_pred_{model_choice}"


# =========================================================
# 🗺️ MAP (PURE RED / BLUE)
# =========================================================
st.markdown("## 🗺️ Spatial Change Map")

vals = pd.to_numeric(df[pred_col], errors="coerce")

vmin = float(np.nanquantile(vals, 0.05))  # negative
vmax = float(np.nanquantile(vals, 0.95))  # positive

if vmin == vmax:
    vmin -= 1e-6
    vmax += 1e-6

# 🔥 PURE RED / BLUE (NO GREEN)
get_fill = f"""
[
  properties.{pred_col} < 0
    ? 255 * (-properties.{pred_col} / {abs(vmin)})
    : 0,
  0,
  properties.{pred_col} > 0
    ? 255 * (properties.{pred_col} / {vmax})
    : 0,
  200
]
"""

# Center map
center_lon = gdf.geometry.centroid.x.mean()
center_lat = gdf.geometry.centroid.y.mean()

view_state = pdk.ViewState(
    longitude=center_lon,
    latitude=center_lat,
    zoom=12.5,
)

layer = pdk.Layer(
    "GeoJsonLayer",
    data=gj,
    pickable=True,
    filled=True,
    stroked=False,
    get_fill_color=get_fill,
)

tooltip = {
    "html": f"""
    <b>Grid:</b> {{grid_id}}<br/>
    <b>{target} true:</b> {{{true_col}}}<br/>
    <b>{target} pred ({model_choice}):</b> {{{pred_col}}}
    """,
    "style": {"backgroundColor": "white", "color": "black"},
}

# 🔥 BIG MAP
st.pydeck_chart(
    pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style="mapbox://styles/mapbox/light-v10"
    ),
    use_container_width=True,
    height=850
)


# =========================================================
# 🎨 LEGEND (MATCHES COLORS)
# =========================================================
st.markdown("""
<div style="display: flex; gap: 40px; align-items: center; margin-top: 10px;">

<div style="display: flex; align-items: center; gap: 8px;">
    <div style="width: 14px; height: 14px; background-color: #1f77b4; border-radius: 50%;"></div>
    <span style="color: white;">Increase (Blue)</span>
</div>

<div style="display: flex; align-items: center; gap: 8px;">
    <div style="width: 14px; height: 14px; background-color: #d62728; border-radius: 50%;"></div>
    <span style="color: white;">Decrease (Red)</span>
</div>

<div style="margin-left: 20px; color: gray;">
    Intensity = magnitude of change
</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 📊 METRICS
# =========================================================
y_true = pd.to_numeric(df[true_col], errors="coerce")
y_pred = pd.to_numeric(df[pred_col], errors="coerce")

mask = (~y_true.isna()) & (~y_pred.isna())
y_true = y_true[mask]
y_pred = y_pred[mask]

mae = np.mean(np.abs(y_true - y_pred))

ss_res = np.sum((y_true - y_pred) ** 2)
ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
r2 = 1 - ss_res / ss_tot

st.markdown("## 📊 Key Performance Indicators")

c1, c2 = st.columns(2)
c1.metric("R²", f"{r2:.3f}")
c2.metric("MAE", f"{mae:.4f}")


# =========================================================
# MODEL ANALYSIS
# =========================================================
st.markdown("## 📊 Model Analysis")

if f"{target}_pred_rf" in df.columns and f"{target}_pred_linear" in df.columns:
    mae_rf = np.mean(np.abs(df[true_col] - df[f"{target}_pred_rf"]))
    mae_lin = np.mean(np.abs(df[true_col] - df[f"{target}_pred_linear"]))

    c1, c2 = st.columns(2)
    c1.metric("RF MAE", f"{mae_rf:.4f}")
    c2.metric("Linear MAE", f"{mae_lin:.4f}")


# =========================================================
# DISTRIBUTION
# =========================================================
st.markdown("## 📈 Distribution")

vals = pd.to_numeric(df[pred_col], errors="coerce").dropna()

if len(vals) > 0:
    hist, bins = np.histogram(vals, bins=30)
    hist_df = pd.DataFrame({"value": bins[:-1], "count": hist}).set_index("value")
    st.bar_chart(hist_df)


# =========================================================
# DEBUG
# =========================================================
with st.expander("🔍 Debug Info"):
    st.write("Columns:", df.columns.tolist())
    st.write("Bounds:", gdf.total_bounds)
    st.write("CRS:", gdf.crs)