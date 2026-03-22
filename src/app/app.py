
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
# 🚨 SAFE CRS HANDLING (IMPORTANT)
# =========================================================
if gdf.crs is None:
    gdf.set_crs("EPSG:4326", inplace=True)

if gdf.crs.to_string() != "EPSG:4326":
    gdf = gdf.to_crs("EPSG:4326")


# =========================================================
# BASIC DATAFRAME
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

models = [c.replace(f"{target}_pred_", "") for c in df.columns if c.startswith(f"{target}_pred_")]
model_choice = st.sidebar.selectbox("Model", models)

true_col = f"{target}_true"
pred_col = f"{target}_pred_{model_choice}"


# =========================================================
# COLOR FUNCTION (SAFE)
# =========================================================
def compute_color(val):
    if pd.isna(val):
        return [100, 100, 100, 80]

    if val > 0:
        return [0, 150, 255, 180]   # blue
    else:
        return [255, 80, 80, 180]   # red


gdf["color"] = gdf[pred_col].apply(compute_color)


# =========================================================
# USE SIMPLE GEOJSON (NO MANUAL BUILD)
# =========================================================
geojson_data = json.loads(gdf.to_json())


# =========================================================
# METRICS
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


# =========================================================
# KPI
# =========================================================
st.markdown("## 📊 Key Performance Indicators")

k1, k2 = st.columns(2)
k1.metric("R²", f"{r2:.3f}")
k2.metric("MAE", f"{mae:.4f}")


# =========================================================
# 🗺️ MAP (FINAL WORKING VERSION)
# =========================================================
st.markdown("## 🗺️ Spatial Change Map")

# 🔥 Center map correctly
center_lon = gdf.geometry.centroid.x.mean()
center_lat = gdf.geometry.centroid.y.mean()

view_state = pdk.ViewState(
    longitude=center_lon,
    latitude=center_lat,
    zoom=11.5
)

layer = pdk.Layer(
    "GeoJsonLayer",
    data=geojson_data,
    pickable=True,
    filled=True,
    stroked=False,
    get_fill_color="properties.color",
)

tooltip = {
    "html": f"""
    <b>Grid:</b> {{grid_id}}<br/>
    <b>Value:</b> {{{pred_col}}}
    """
}

st.caption("🔵 Increase | 🔴 Decrease")

st.pydeck_chart(
    pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style="carto-dark"
    ),
    use_container_width=True
)


# =========================================================
# MODEL COMPARISON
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
# DEBUG (REMOVE AFTER WORKING)
# =========================================================
with st.expander("🔍 Debug Info"):
    st.write("Bounds:", gdf.total_bounds)
    st.write("CRS:", gdf.crs)
