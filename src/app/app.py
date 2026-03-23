import json
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk

DATA_PATH = "outputs/app/app_2020_2021.geojson"


def sign_accuracy(y_true, y_pred, tol=0.01):
    def sign(x):
        if abs(x) < tol:
            return 0
        return np.sign(x)

    true_sign = np.vectorize(sign)(y_true)
    pred_sign = np.vectorize(sign)(y_pred)
    return float(np.mean(true_sign == pred_sign))


def false_change_rate(y_true, y_pred, tol=0.01):
    true_change = np.abs(y_true) > tol
    pred_change = np.abs(y_pred) > tol

    n_no_change = np.sum(true_change == 0)
    n_change = np.sum(true_change == 1)

    false_pos = (
        np.sum((pred_change == 1) & (true_change == 0)) / n_no_change
        if n_no_change > 0 else 0.0
    )
    false_neg = (
        np.sum((pred_change == 0) & (true_change == 1)) / n_change
        if n_change > 0 else 0.0
    )

    return float(false_pos), float(false_neg)


def filter_geojson_by_split(gj, split_key=None, split_value=None):
    if split_key is None or split_value is None:
        return gj

    filtered = {"type": "FeatureCollection", "features": []}
    for feat in gj["features"]:
        if feat["properties"].get(split_key) == split_value:
            filtered["features"].append(feat)
    return filtered


def make_diverging_fill_color_expr(layer_choice, vmax_abs):
    return f"""
    [
      255 * (properties.{layer_choice} < 0),
      255 * (1 - (
        (properties.{layer_choice} >= 0) * (properties.{layer_choice}) +
        (properties.{layer_choice} < 0) * (-properties.{layer_choice})
      ) / {vmax_abs}),
      255 * (properties.{layer_choice} > 0),
      170
    ]
    """


def make_deck(data, layer_choice, vmax_abs, center_lon, center_lat, tooltip):
    get_fill = make_diverging_fill_color_expr(layer_choice, vmax_abs)

    layer = pdk.Layer(
        "GeoJsonLayer",
        data=data,
        pickable=True,
        filled=True,
        stroked=True,
        get_fill_color=get_fill,
        get_line_color=[40, 40, 40, 80],
        line_width_min_pixels=1,
    )

    view_state = pdk.ViewState(
        longitude=center_lon,
        latitude=center_lat,
        zoom=11.2,
        pitch=0,
    )

    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip,
    )


st.set_page_config(page_title="Nuremberg Urban Change Explorer", layout="wide")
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
    "Water change": "d_water",
}

target_explanations = {
    "d_built": "Positive values mean built-up area increased. Negative values mean built-up area decreased.",
    "d_veg": "Positive values mean vegetation increased. Negative values mean vegetation decreased.",
    "d_water": "Positive values mean water area increased. Negative values mean water decreased.",
}

st.sidebar.header("Controls")

target_label = st.sidebar.selectbox("Target", list(target_map.keys()))
target_key = target_map[target_label]

available_models = ["linear"]
if f"{target_key}_pred_rf" in df.columns:
    available_models.append("rf")

model_choice = st.sidebar.selectbox("Model", available_models)
show_test_only = st.sidebar.checkbox("Show only test area", value=False)

st.sidebar.markdown("### Target explanation")
st.sidebar.caption(target_explanations[target_key])

truth_col = f"{target_key}_true"
pred_col = f"{target_key}_pred_{model_choice}"
error_col = f"{target_key}_abs_error_{model_choice}"
uncertainty_col = f"{target_key}_uncertainty_{model_choice}"

required_cols = [truth_col, pred_col, error_col, uncertainty_col]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    st.error(f"Missing required columns: {missing_cols}")
    st.stop()

if show_test_only:
    df_view = df[df[f"split_{model_choice}"] == "test"].copy()
    gj_view = filter_geojson_by_split(gj, f"split_{model_choice}", "test")
else:
    df_view = df.copy()
    gj_view = gj

truth_vals = pd.to_numeric(df_view[truth_col], errors="coerce")
pred_vals = pd.to_numeric(df_view[pred_col], errors="coerce")
error_vals = pd.to_numeric(df_view[error_col], errors="coerce")
uncertainty_vals = pd.to_numeric(df_view[uncertainty_col], errors="coerce")

combined_vals = pd.concat([truth_vals, pred_vals], axis=0)
vmax_abs = float(np.nanquantile(np.abs(combined_vals), 0.95))
if vmax_abs == 0:
    vmax_abs = 1e-6

error_vmax = float(np.nanquantile(error_vals, 0.95))
if error_vmax == 0:
    error_vmax = 1e-6

uncertainty_vmax = float(np.nanquantile(uncertainty_vals, 0.8))
if uncertainty_vmax == 0:
    uncertainty_vmax = 1e-6

valid_mask = truth_vals.notna() & pred_vals.notna() & uncertainty_vals.notna()
y_true = truth_vals[valid_mask].to_numpy()
y_pred = pred_vals[valid_mask].to_numpy()

mae = float(np.mean(np.abs(y_true - y_pred)))
sign_acc = sign_accuracy(y_true, y_pred)
fp_rate, fn_rate = false_change_rate(y_true, y_pred)

model_label = "Ridge" if model_choice == "linear" else "Random Forest"

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Model", model_label)
m2.metric("MAE", f"{mae:.4f}")
m3.metric("Sign accuracy", f"{sign_acc:.3f}")
m4.metric("False + rate", f"{fp_rate:.3f}")
m5.metric("False - rate", f"{fn_rate:.3f}")
m6.metric("Mean uncertainty", f"{float(np.nanmean(uncertainty_vals)):.4f}")

st.markdown(
    """
<div style="padding:10px; border:1px solid #444; border-radius:8px; margin-bottom:12px;">
<b>Legend</b><br>
<span style="color:#ff4d4d;">■</span> Decrease
&nbsp;&nbsp;
<span style="color:#dddddd;">■</span> No / little change
&nbsp;&nbsp;
<span style="color:#4d79ff;">■</span> Increase
<br><br>
<span style="font-size:0.9em; color:#bbb;">
Gradient intensity shows how strong the change is
</span>
</div>
""",
    unsafe_allow_html=True,
)

st.info(
    """
**Map Information**
- **Truth** = real observed change (2020 → 2021)
- **Prediction** = model estimate for the same location
- **Blue** = increase
- **Red** = decrease
- **Light color** = little or no change
"""
)

st.info(
    """
**Change Detection Metrics**
- False positive = model predicts change where there is no real change
- False negative = model misses real change
- Lower values are better

Low false positive and false negative rates indicate better change detection.
However, even with low error rates, predictions may still be unreliable in high-uncertainty regions.
"""
)

if target_key == "d_built":
    base_2020 = "built_up_prop_2020"
    base_2021 = "built_up_prop_2021"
    base_label = "Built-up"
elif target_key == "d_veg":
    base_2020 = "veg_prop_2020"
    base_2021 = "veg_prop_2021"
    base_label = "Vegetation"
else:
    base_2020 = "water_prop_2020"
    base_2021 = "water_prop_2021"
    base_label = "Water"

tooltip = {
    "html": f"""
    <b>grid_id:</b> {{grid_id}}<br/>
    <hr/>
    <b>{base_label} 2020:</b> {{{base_2020}}}<br/>
    <b>{base_label} 2021:</b> {{{base_2021}}}<br/>
    <hr/>
    <b>{target_key} true:</b> {{{truth_col}}}<br/>
    <b>{target_key} pred:</b> {{{pred_col}}}<br/>
    <b>abs error:</b> {{{error_col}}}<br/>
    <b>uncertainty:</b> {{{uncertainty_col}}}<br/>
    """,
    "style": {"backgroundColor": "white", "color": "black"},
}

st.subheader("Observed vs Predicted Change")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Truth**")
    st.pydeck_chart(
        make_deck(gj_view, truth_col, vmax_abs, center_lon, center_lat, tooltip),
        use_container_width=True,
    )

with col2:
    st.markdown(f"**Prediction ({model_label})**")
    st.pydeck_chart(
        make_deck(gj_view, pred_col, vmax_abs, center_lon, center_lat, tooltip),
        use_container_width=True,
    )

st.markdown(
    """
<div style="padding:10px; border:1px solid #444; border-radius:8px; margin-top:12px; max-width:400px;">
  <b>Color meaning (intensity)</b><br>
  🔴 Strong negative<br>
  🟠 Slight negative<br>
  ⚪ Near zero<br>
  🟢 Slight positive<br>
  🔵 Strong positive
</div>
""",
    unsafe_allow_html=True,
)

st.subheader("Error Map")

st.markdown(
    """
<div style="padding:10px; border:1px solid #444; border-radius:8px; margin-bottom:12px;">
<b>Error legend</b><br>
<span style="color:#ffd699;">■</span> Low error<br>
<span style="color:#ff8c00;">■</span> Medium error<br>
<span style="color:#ff3300;">■</span> High error
</div>
""",
    unsafe_allow_html=True,
)

st.info(
    """
**Error Map Information**
- Shows how wrong the model is
- Darker = bigger mistake
- Lighter = smaller mistake
- Highlights where the model struggles
"""
)

error_fill = f"""
[
  255,
  140 * (1 - (properties.{error_col} / {error_vmax})),
  0,
  180
]
"""

error_layer = pdk.Layer(
    "GeoJsonLayer",
    data=gj_view,
    pickable=True,
    filled=True,
    stroked=True,
    get_fill_color=error_fill,
)

error_view = pdk.ViewState(
    longitude=center_lon,
    latitude=center_lat,
    zoom=11.2,
)

st.pydeck_chart(
    pdk.Deck(
        layers=[error_layer],
        initial_view_state=error_view,
        tooltip=tooltip,
    ),
    use_container_width=True,
)

st.subheader("Uncertainty Map")

st.info(
    """
**Uncertainty Information**
- Uncertainty is estimated with a bootstrap ensemble
- Low uncertainty = model predictions were stable across resampled training sets
- High uncertainty = model predictions varied a lot, so the prediction is less reliable
"""
)

st.markdown(
    """
<div style="padding:10px; border:1px solid #444; border-radius:8px; margin-bottom:12px;">
<b>Uncertainty legend</b><br>
<span style="color:#e6f2ff;">■</span> Low uncertainty<br>
<span style="color:#66b3ff;">■</span> Medium uncertainty<br>
<span style="color:#003d99;">■</span> High uncertainty
</div>
""",
    unsafe_allow_html=True,
)

uncertainty_fill = f"""
[
  0,
  61 + 150 * (1 - (properties.{uncertainty_col} / {uncertainty_vmax})),
  153 + 102 * (1 - (properties.{uncertainty_col} / {uncertainty_vmax})),
  180
]
"""

uncertainty_layer = pdk.Layer(
    "GeoJsonLayer",
    data=gj_view,
    pickable=True,
    filled=True,
    stroked=True,
    get_fill_color=uncertainty_fill,
)

uncertainty_view = pdk.ViewState(
    longitude=center_lon,
    latitude=center_lat,
    zoom=11.2,
)

st.pydeck_chart(
    pdk.Deck(
        layers=[uncertainty_layer],
        initial_view_state=uncertainty_view,
        tooltip=tooltip,
    ),
    use_container_width=True,
)