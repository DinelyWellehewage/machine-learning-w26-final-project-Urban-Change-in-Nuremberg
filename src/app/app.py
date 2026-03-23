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


def make_sequential_fill_color_expr(layer_choice, vmax):
    return f"""
    [
      230 - 140 * (properties.{layer_choice} / {vmax}),
      240 - 140 * (properties.{layer_choice} / {vmax}),
      255 - 40 * (properties.{layer_choice} / {vmax}),
      180
    ]
    """


def make_error_fill_color_expr(layer_choice, vmax):
    return f"""
    [
      255,
      140 * (1 - (properties.{layer_choice} / {vmax})),
      0,
      180
    ]
    """


def make_uncertainty_fill_color_expr(layer_choice, vmax):
    return f"""
    [
      0,
      61 + 150 * (1 - (properties.{layer_choice} / {vmax})),
      153 + 102 * (1 - (properties.{layer_choice} / {vmax})),
      180
    ]
    """


def make_deck(data, get_fill_color, center_lon, center_lat, tooltip):
    layer = pdk.Layer(
        "GeoJsonLayer",
        data=data,
        pickable=True,
        filled=True,
        stroked=True,
        get_fill_color=get_fill_color,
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
st.title("Nuremberg Urban Change Explorer")
st.caption("Land-cover change and composition prediction using ESA WorldCover labels and Sentinel-2 features.")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    gj = json.load(f)

props = [feat["properties"] for feat in gj["features"]]
df = pd.DataFrame(props)

center_lon = float(pd.to_numeric(df["centroid_lon"], errors="coerce").mean())
center_lat = float(pd.to_numeric(df["centroid_lat"], errors="coerce").mean())

target_config = {
    "Built-up": {
        "change_true": "d_built_true",
        "change_prefix": "d_built",
        "comp_prefix": "built_up_prop",
        "label": "Built-up",
        "change_expl": "Positive values mean built-up area increased. Negative values mean built-up area decreased.",
        "comp_expl": "Higher values mean a larger share of the grid cell is built-up.",
    },
    "Vegetation": {
        "change_true": "d_veg_true",
        "change_prefix": "d_veg",
        "comp_prefix": "veg_prop",
        "label": "Vegetation",
        "change_expl": "Positive values mean vegetation increased. Negative values mean vegetation decreased.",
        "comp_expl": "Higher values mean a larger share of the grid cell is vegetation.",
    },
    "Water": {
        "change_true": "d_water_true",
        "change_prefix": "d_water",
        "comp_prefix": "water_prop",
        "label": "Water",
        "change_expl": "Positive values mean water area increased. Negative values mean water decreased.",
        "comp_expl": "Higher values mean a larger share of the grid cell is water.",
    },
}

st.sidebar.header("Controls")

view_mode = st.sidebar.selectbox("View mode", ["Change", "Composition"])
target_label = st.sidebar.selectbox("Target", list(target_config.keys()))
cfg = target_config[target_label]

available_models = ["linear"]
if f"{cfg['change_prefix']}_pred_rf" in df.columns:
    available_models.append("rf")

model_choice = st.sidebar.selectbox("Model", available_models)
show_test_only = st.sidebar.checkbox("Show only test area", value=False)

year_choice = None
if view_mode == "Composition":
    year_choice = st.sidebar.selectbox("Year", ["2020", "2021"])

st.sidebar.markdown("### Explanation")
if view_mode == "Change":
    st.sidebar.caption(cfg["change_expl"])
else:
    st.sidebar.caption(cfg["comp_expl"])

if show_test_only:
    df_view = df[df[f"split_{model_choice}"] == "test"].copy()
    gj_view = filter_geojson_by_split(gj, f"split_{model_choice}", "test")
else:
    df_view = df.copy()
    gj_view = gj

model_label = "Ridge" if model_choice == "linear" else "Random Forest"

base_2020 = f"{cfg['comp_prefix']}_2020"
base_2021 = f"{cfg['comp_prefix']}_2021"

if view_mode == "Change":
    truth_col = cfg["change_true"]
    pred_col = f"{cfg['change_prefix']}_pred_{model_choice}"
    error_col = f"{cfg['change_prefix']}_abs_error_{model_choice}"
    uncertainty_col = f"{cfg['change_prefix']}_uncertainty_{model_choice}"

    required_cols = [truth_col, pred_col, error_col, uncertainty_col]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        st.stop()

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

    tooltip = {
        "html": f"""
        <b>grid_id:</b> {{grid_id}}<br/>
        <hr/>
        <b>{cfg['label']} 2020:</b> {{{base_2020}}}<br/>
        <b>{cfg['label']} 2021:</b> {{{base_2021}}}<br/>
        <hr/>
        <b>Change true:</b> {{{truth_col}}}<br/>
        <b>Change pred:</b> {{{pred_col}}}<br/>
        <b>Abs error:</b> {{{error_col}}}<br/>
        <b>Uncertainty:</b> {{{uncertainty_col}}}<br/>
        """,
        "style": {"backgroundColor": "white", "color": "black"},
    }

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Mode", "Change")
    m2.metric("Model", model_label)
    m3.metric("MAE", f"{mae:.4f}")
    m4.metric("Sign accuracy", f"{sign_acc:.3f}")
    m5.metric("False + rate", f"{fp_rate:.3f}")
    m6.metric("False - rate", f"{fn_rate:.3f}")

    st.info(
        """
**Change mode**
- Left map: observed land-cover change from 2020 to 2021
- Right map: predicted land-cover change
- Blue = increase
- Red = decrease
- Light color = little or no change
"""
    )

    st.subheader(f"{cfg['label']} Change: Observed vs Predicted")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Observed change (2020→2021)**")
        st.pydeck_chart(
            make_deck(
                gj_view,
                make_diverging_fill_color_expr(truth_col, vmax_abs),
                center_lon,
                center_lat,
                tooltip,
            ),
            use_container_width=True,
        )

    with col2:
        st.markdown(f"**Predicted change (2020→2021) — {model_label}**")
        st.pydeck_chart(
            make_deck(
                gj_view,
                make_diverging_fill_color_expr(pred_col, vmax_abs),
                center_lon,
                center_lat,
                tooltip,
            ),
            use_container_width=True,
        )

    st.subheader("Change Error Map")
    st.info(
        """
- Shows the absolute error of predicted change
- Darker = larger mistake
- Lighter = smaller mistake
"""
    )

    st.pydeck_chart(
        make_deck(
            gj_view,
            make_error_fill_color_expr(error_col, error_vmax),
            center_lon,
            center_lat,
            tooltip,
        ),
        use_container_width=True,
    )

    st.subheader("Change Uncertainty Map")
    st.info(
        """
- Uncertainty is estimated with a bootstrap ensemble
- Low uncertainty = stable prediction across resampled training sets
- High uncertainty = less reliable prediction
"""
    )

    st.pydeck_chart(
        make_deck(
            gj_view,
            make_uncertainty_fill_color_expr(uncertainty_col, uncertainty_vmax),
            center_lon,
            center_lat,
            tooltip,
        ),
        use_container_width=True,
    )

else:
    truth_col = f"{cfg['comp_prefix']}_{year_choice}"

    if year_choice == "2021":
        pred_col = f"{cfg['comp_prefix']}_2021_pred_{model_choice}"
        error_col = f"{cfg['comp_prefix']}_2021_abs_error_{model_choice}"
        uncertainty_col = f"{cfg['comp_prefix']}_2021_uncertainty_{model_choice}"

        required_cols = [truth_col, pred_col, error_col, uncertainty_col]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            st.stop()

        truth_vals = pd.to_numeric(df_view[truth_col], errors="coerce")
        pred_vals = pd.to_numeric(df_view[pred_col], errors="coerce")
        error_vals = pd.to_numeric(df_view[error_col], errors="coerce")
        uncertainty_vals = pd.to_numeric(df_view[uncertainty_col], errors="coerce")

        combined_vals = pd.concat([truth_vals, pred_vals], axis=0)
        vmax_comp = float(np.nanquantile(combined_vals, 0.95))
        if vmax_comp == 0:
            vmax_comp = 1e-6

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

        tooltip = {
            "html": f"""
            <b>grid_id:</b> {{grid_id}}<br/>
            <hr/>
            <b>{cfg['label']} 2020:</b> {{{base_2020}}}<br/>
            <b>{cfg['label']} 2021 true:</b> {{{truth_col}}}<br/>
            <b>{cfg['label']} 2021 pred:</b> {{{pred_col}}}<br/>
            <hr/>
            <b>Abs error:</b> {{{error_col}}}<br/>
            <b>Uncertainty:</b> {{{uncertainty_col}}}<br/>
            """,
            "style": {"backgroundColor": "white", "color": "black"},
        }

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mode", "Composition")
        m2.metric("Year", "2021")
        m3.metric("Model", model_label)
        m4.metric("MAE", f"{mae:.4f}")

        st.info(
            """
**Composition mode (2021)**
- Left map: observed land-cover composition in 2021
- Right map: predicted land-cover composition in 2021
- Darker color = larger share of the selected land-cover type
"""
        )

        st.subheader(f"{cfg['label']} Composition (2021): Observed vs Predicted")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Observed composition (2021)**")
            st.pydeck_chart(
                make_deck(
                    gj_view,
                    make_sequential_fill_color_expr(truth_col, vmax_comp),
                    center_lon,
                    center_lat,
                    tooltip,
                ),
                use_container_width=True,
            )

        with col2:
            st.markdown(f"**Predicted composition (2021) — {model_label}**")
            st.pydeck_chart(
                make_deck(
                    gj_view,
                    make_sequential_fill_color_expr(pred_col, vmax_comp),
                    center_lon,
                    center_lat,
                    tooltip,
                ),
                use_container_width=True,
            )

        st.subheader("Composition Error Map (2021)")
        st.info(
            """
- Shows the absolute error of predicted 2021 composition
- Darker = larger mistake
- Lighter = smaller mistake
"""
        )

        st.pydeck_chart(
            make_deck(
                gj_view,
                make_error_fill_color_expr(error_col, error_vmax),
                center_lon,
                center_lat,
                tooltip,
            ),
            use_container_width=True,
        )

        st.subheader("Composition Uncertainty Map (2021)")
        st.info(
            """
- Uncertainty comes from the change prediction used to derive 2021 composition
- High uncertainty means the predicted 2021 composition is less reliable
"""
        )

        st.pydeck_chart(
            make_deck(
                gj_view,
                make_uncertainty_fill_color_expr(uncertainty_col, uncertainty_vmax),
                center_lon,
                center_lat,
                tooltip,
            ),
            use_container_width=True,
        )

    else:
        truth_vals = pd.to_numeric(df_view[truth_col], errors="coerce")
        vmax_comp = float(np.nanquantile(truth_vals, 0.95))
        if vmax_comp == 0:
            vmax_comp = 1e-6

        tooltip = {
            "html": f"""
            <b>grid_id:</b> {{grid_id}}<br/>
            <hr/>
            <b>{cfg['label']} 2020:</b> {{{truth_col}}}<br/>
            <b>{cfg['label']} 2021:</b> {{{base_2021}}}<br/>
            <hr/>
            <b>Note:</b> 2020 is the observed baseline used as model input.<br/>
            """,
            "style": {"backgroundColor": "white", "color": "black"},
        }

        m1, m2, m3 = st.columns(3)
        m1.metric("Mode", "Composition")
        m2.metric("Year", "2020")
        m3.metric("Model", model_label)

        st.info(
            """
**Composition mode (2020)**
- This map shows the observed land-cover composition in 2020
- 2020 is the baseline year used as model input
- No prediction, error, or uncertainty is shown for 2020 because it is not a model output
"""
        )

        st.subheader(f"{cfg['label']} Composition (2020): Observed Baseline")

        st.markdown("**Observed composition (2020)**")
        st.pydeck_chart(
            make_deck(
                gj_view,
                make_sequential_fill_color_expr(truth_col, vmax_comp),
                center_lon,
                center_lat,
                tooltip,
            ),
            use_container_width=True,
        )

        st.warning(
            "Prediction, error, and uncertainty maps are disabled for 2020 because 2020 composition is used as observed baseline input, not predicted output."
        )