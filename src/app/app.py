import json
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk

DATA_PATH = "outputs/app/app_2020_2021.geojson"

st.set_page_config(page_title="Nuremberg Urban Change", layout="wide")
st.title("Nuremberg Urban Change (2020→2021)")
st.caption("Change prediction using ESA WorldCover labels and Sentinel-2 features.")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    gj = json.load(f)

props = [feat["properties"] for feat in gj["features"]]
df = pd.DataFrame(props)

center_lon = float(pd.to_numeric(df["centroid_lon"], errors="coerce").mean())
center_lat = float(pd.to_numeric(df["centroid_lat"], errors="coerce").mean())

target_map = {
    "Built-up change": "d_built",
    "Vegetation change": "d_veg",
    "Water change": "d_water"
}

target_label = st.selectbox("Target", list(target_map.keys()))
target_key = target_map[target_label]

available_models = ["linear"]
if f"{target_key}_pred_rf" in df.columns:
    available_models.append("rf")

model_choice = st.selectbox("Model", available_models)

layer_mode = st.selectbox(
    "Layer",
    ["Truth", "Prediction", "Absolute Error"],
    index=1
)

show_test_only = st.checkbox("Show only test area", value=False)

if layer_mode == "Truth":
    layer_choice = f"{target_key}_true"
elif layer_mode == "Prediction":
    layer_choice = f"{target_key}_pred_{model_choice}"
else:
    layer_choice = f"{target_key}_abs_error_{model_choice}"

vals = pd.to_numeric(df[layer_choice], errors="coerce")
if vals.notna().sum() == 0:
    st.error(f"No values found for {layer_choice}")
    st.stop()

vmin = float(np.nanquantile(vals, 0.05))
vmax = float(np.nanquantile(vals, 0.95))
if vmin == vmax:
    vmin -= 1e-6
    vmax += 1e-6

if show_test_only:
    split_key = f"split_{model_choice}"
    filtered = {"type": "FeatureCollection", "features": []}
    for feat in gj["features"]:
        if feat["properties"].get(split_key) == "test":
            filtered["features"].append(feat)
    data_for_layer = filtered
else:
    data_for_layer = gj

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
    "html": f"""
    <b>grid_id:</b> {{grid_id}}<br/>
    <b>Built-up 2020:</b> {{built_up_prop_2020}}<br/>
    <b>Built-up 2021:</b> {{built_up_prop_2021}}<br/>
    <b>Veg 2020:</b> {{veg_prop_2020}}<br/>
    <b>Veg 2021:</b> {{veg_prop_2021}}<br/>
    <b>Water 2020:</b> {{water_prop_2020}}<br/>
    <b>Water 2021:</b> {{water_prop_2021}}<br/>
    <hr/>
    <b>{target_key} true:</b> {{{target_key}_true}}<br/>
    <b>{target_key} pred linear:</b> {{{target_key}_pred_linear}}<br/>
    <b>{target_key} error linear:</b> {{{target_key}_abs_error_linear}}<br/>
    <b>{target_key} pred rf:</b> {{{target_key}_pred_rf}}<br/>
    <b>{target_key} error rf:</b> {{{target_key}_abs_error_rf}}<br/>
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

with st.expander("How to interpret"):
    st.markdown("""
- **Truth** = actual change from ESA WorldCover labels.
- **Prediction** = model-predicted change from Sentinel-2 features.
- **Absolute Error** = absolute difference between truth and prediction.
- The **test area** is the rightmost 25% of the city used for spatial holdout evaluation.
""")