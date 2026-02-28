import json
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk

DATA_PATH = "outputs/app/app_2020_2021.geojson"

st.set_page_config(page_title="Nuremberg Urban Change (2020→2021)", layout="wide")
st.title("Nuremberg Urban Change (2020→2021)")
st.caption("Grid-based land-cover change modeling using ESA WorldCover labels and Sentinel-2 features.")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    gj = json.load(f)

props = [feat["properties"] for feat in gj["features"]]
df = pd.DataFrame(props)

# Center
center_lon = float(pd.to_numeric(df["centroid_lon"], errors="coerce").mean())
center_lat = float(pd.to_numeric(df["centroid_lat"], errors="coerce").mean())

model_choice = st.selectbox("Model", ["linear", "rf"] if "d_built_pred_rf" in df.columns else ["linear"])
layer_choice = st.selectbox(
    "Layer",
    ["built_up_prop_2020", "built_up_prop_2021", "d_built_true",
     f"d_built_pred_{model_choice}", f"abs_error_{model_choice}"],
    index=3
)

# Numeric values for scaling
vals = pd.to_numeric(df[layer_choice], errors="coerce")
vmin = float(np.nanquantile(vals, 0.05)) if np.isfinite(vals).any() else -0.1
vmax = float(np.nanquantile(vals, 0.95)) if np.isfinite(vals).any() else 0.1
if vmin == vmax:
    vmin, vmax = (vmin - 1e-6), (vmax + 1e-6)

show_test_only = st.checkbox("Show only test area (spatial holdout)", value=False)

# Optional filtering by split
if show_test_only:
    key = f"split_{model_choice}"
    # keep features with split == "test"
    filtered = {"type": "FeatureCollection", "features": []}
    for feat in gj["features"]:
        if feat["properties"].get(key) == "test":
            filtered["features"].append(feat)
    data_for_layer = filtered
else:
    data_for_layer = gj

# Color mapping (simple red-blue)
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
    data=data_for_layer,
    pickable=True,
    filled=True,
    stroked=True,
    get_fill_color=get_fill,
    get_line_color=[30, 30, 30, 80],
    line_width_min_pixels=1,
)

tooltip = {
    "html": """
    <b>grid_id:</b> {grid_id}<br/>
    <b>Built-up 2020:</b> {built_up_prop_2020}<br/>
    <b>Built-up 2021:</b> {built_up_prop_2021}<br/>
    <b>Δ built (true):</b> {d_built_true}<br/>
    <b>Δ built (pred linear):</b> {d_built_pred_linear}<br/>
    <b>Abs error (linear):</b> {abs_error_linear}<br/>
    <b>Δ built (pred rf):</b> {d_built_pred_rf}<br/>
    <b>Abs error (rf):</b> {abs_error_rf}<br/>
    """,
    "style": {"backgroundColor": "white", "color": "black"},
}

view_state = pdk.ViewState(longitude=center_lon, latitude=center_lat, zoom=11.2, pitch=0)

st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip))

with st.expander("How to interpret"):
    st.markdown("""
- **built_up_prop_2020/2021**: ESA WorldCover built-up fraction aggregated to 250m grid.
- **d_built_true**: (2021 − 2020) change in built-up fraction.
- **d_built_pred_<model>**: predicted change using Sentinel-2 features from both years.
- **abs_error_<model>**: |prediction − truth|.
- We evaluate with a **spatial holdout** (east portion of the city).
""")