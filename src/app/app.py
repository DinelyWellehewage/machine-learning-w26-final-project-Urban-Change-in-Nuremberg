import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st


DATA_PATH = "outputs/app/app_2020_2021.geojson"
METRICS_LINEAR_PATH = "outputs/app/metrics_linear.csv"
METRICS_RF_PATH = "outputs/app/metrics_rf.csv"
INSIGHTS_LINEAR_PATH = "outputs/app/insights_linear.csv"
INSIGHTS_RF_PATH = "outputs/app/insights_rf.csv"
IMPORTANCE_LINEAR_PATH = "outputs/app/feature_importance_linear.csv"
IMPORTANCE_RF_PATH = "outputs/app/feature_importance_rf.csv"


TARGET_CONFIG = {
    "Built-up": {
        "target_key": "d_built",
        "change_true": "d_built_true",
        "change_prefix": "d_built",
        "comp_prefix": "built_up_prop",
        "label": "Built-up",
        "change_expl": "Positive values mean built-up area increased. Negative values mean built-up area decreased.",
        "comp_expl": "Higher values mean a larger share of the grid cell is built-up.",
    },
    "Vegetation": {
        "target_key": "d_veg",
        "change_true": "d_veg_true",
        "change_prefix": "d_veg",
        "comp_prefix": "veg_prop",
        "label": "Vegetation",
        "change_expl": "Positive values mean vegetation increased. Negative values mean vegetation decreased.",
        "comp_expl": "Higher values mean a larger share of the grid cell is vegetation.",
    },
    "Water": {
        "target_key": "d_water",
        "change_true": "d_water_true",
        "change_prefix": "d_water",
        "comp_prefix": "water_prop",
        "label": "Water",
        "change_expl": "Positive values mean water area increased. Negative values mean water decreased.",
        "comp_expl": "Higher values mean a larger share of the grid cell is water.",
    },
}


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


def load_optional_csv(path):
    p = Path(path)
    if p.exists():
        return pd.read_csv(p)
    return None


def load_model_artifacts(model_choice):
    metrics_path = METRICS_LINEAR_PATH if model_choice == "linear" else METRICS_RF_PATH
    insights_path = INSIGHTS_LINEAR_PATH if model_choice == "linear" else INSIGHTS_RF_PATH
    importance_path = IMPORTANCE_LINEAR_PATH if model_choice == "linear" else IMPORTANCE_RF_PATH

    return (
        load_optional_csv(metrics_path),
        load_optional_csv(insights_path),
        load_optional_csv(importance_path),
    )


def get_row_for_target(df_artifact, target_key):
    if df_artifact is None:
        return None
    out = df_artifact[df_artifact["target"] == target_key]
    if out.empty:
        return None
    return out.iloc[0]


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


def require_columns(df, cols):
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        st.stop()


def safe_quantile(series, q, fallback=1e-6, abs_values=False):
    vals = pd.to_numeric(series, errors="coerce")
    if abs_values:
        vals = np.abs(vals)
    out = float(np.nanquantile(vals, q))
    return fallback if out == 0 else out


def describe_feature_name(name):
    mapping = {
        "built_up_prop_2020": "Observed built-up share in 2020 baseline",
        "veg_prop_2020": "Observed vegetation share in 2020 baseline",
        "water_prop_2020": "Observed water share in 2020 baseline",
        "NDVI_med_2020": "Vegetation index in 2020",
        "NDVI_med_2021": "Vegetation index in 2021",
        "NDVI_med_delta": "Change in vegetation index from 2020 to 2021",
        "NDWI_med_2020": "Water/moisture index in 2020",
        "NDWI_med_2021": "Water/moisture index in 2021",
        "NDWI_med_delta": "Change in water/moisture index from 2020 to 2021",
        "B02_med_2020": "Blue band reflectance in 2020",
        "B02_med_2021": "Blue band reflectance in 2021",
        "B02_med_delta": "Change in blue band reflectance",
        "B03_med_2020": "Green band reflectance in 2020",
        "B03_med_2021": "Green band reflectance in 2021",
        "B03_med_delta": "Change in green band reflectance",
        "B04_med_2020": "Red band reflectance in 2020",
        "B04_med_2021": "Red band reflectance in 2021",
        "B04_med_delta": "Change in red band reflectance",
        "B08_med_2020": "Near-infrared reflectance in 2020",
        "B08_med_2021": "Near-infrared reflectance in 2021",
        "B08_med_delta": "Change in near-infrared reflectance",
        "B11_med_2020": "Short-wave infrared 1 reflectance in 2020",
        "B11_med_2021": "Short-wave infrared 1 reflectance in 2021",
        "B11_med_delta": "Change in short-wave infrared 1 reflectance",
        "B12_med_2020": "Short-wave infrared 2 reflectance in 2020",
        "B12_med_2021": "Short-wave infrared 2 reflectance in 2021",
        "B12_med_delta": "Change in short-wave infrared 2 reflectance",
    }
    return mapping.get(name, name.replace("_", " "))


def render_top_features(importance_df_art, target_key, model_choice):
    if importance_df_art is None:
        return

    st.subheader("Top model features")

    feat_df = importance_df_art[importance_df_art["target"] == target_key].copy()
    if feat_df.empty:
        st.caption("No feature importance data found.")
        return

    if model_choice == "linear":
        feat_df["abs_importance"] = feat_df["importance"].abs()
        feat_df = feat_df.sort_values("abs_importance", ascending=False).head(10)
        st.caption("For Ridge, larger absolute values indicate stronger relationships with predicted change.")
    else:
        feat_df = feat_df.sort_values("importance", ascending=False).head(10)
        st.caption("For Random Forest, larger importance values indicate stronger contribution to predictions.")

    feat_df["description"] = feat_df["feature"].apply(describe_feature_name)

    table_df = feat_df[["feature", "description", "importance"]].copy()
    table_df["importance"] = table_df["importance"].round(4)

    st.dataframe(
        table_df.reset_index(drop=True),
        use_container_width=True,
    )


def render_change_mode(
    df,
    df_view,
    gj_view,
    cfg,
    model_choice,
    model_label,
    center_lon,
    center_lat,
    artifact_metrics_row,
    artifact_insight_row,
    importance_df_art,
):
    truth_col = cfg["change_true"]
    pred_col = f"{cfg['change_prefix']}_pred_{model_choice}"
    error_col = f"{cfg['change_prefix']}_abs_error_{model_choice}"
    uncertainty_col = f"{cfg['change_prefix']}_uncertainty_{model_choice}"

    base_2020 = f"{cfg['comp_prefix']}_2020"
    base_2021 = f"{cfg['comp_prefix']}_2021"

    require_columns(df, [truth_col, pred_col, error_col, uncertainty_col])

    truth_vals = pd.to_numeric(df_view[truth_col], errors="coerce")
    pred_vals = pd.to_numeric(df_view[pred_col], errors="coerce")
    error_vals = pd.to_numeric(df_view[error_col], errors="coerce")
    uncertainty_vals = pd.to_numeric(df_view[uncertainty_col], errors="coerce")

    combined_vals = pd.concat([truth_vals, pred_vals], axis=0)
    vmax_abs = safe_quantile(combined_vals, 0.95, abs_values=True)
    error_vmax = safe_quantile(error_vals, 0.95)
    uncertainty_vmax = safe_quantile(uncertainty_vals, 0.8)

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

    test_r2 = artifact_metrics_row["test_r2"] if artifact_metrics_row is not None and "test_r2" in artifact_metrics_row else np.nan
    stress_mae = artifact_metrics_row["stress_mae"] if artifact_metrics_row is not None and "stress_mae" in artifact_metrics_row else np.nan
    stress_sign = artifact_metrics_row["stress_sign_accuracy"] if artifact_metrics_row is not None and "stress_sign_accuracy" in artifact_metrics_row else np.nan

    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("Mode", "Change")
    m2.metric("Model", model_label)
    m3.metric("MAE", f"{mae:.4f}")
    m4.metric("R²", f"{test_r2:.3f}" if pd.notna(test_r2) else "n/a")
    m5.metric("Sign accuracy", f"{sign_acc:.3f}")
    m6.metric("False + rate", f"{fp_rate:.3f}")
    m7.metric("False - rate", f"{fn_rate:.3f}")

    if pd.notna(stress_mae) or pd.notna(stress_sign):
        s1, s2 = st.columns(2)
        if pd.notna(stress_mae):
            s1.metric("Stress MAE", f"{stress_mae:.4f}", delta=f"{stress_mae - mae:+.4f}")
        if pd.notna(stress_sign):
            s2.metric("Stress sign accuracy", f"{stress_sign:.3f}", delta=f"{stress_sign - sign_acc:+.3f}")

    with st.expander("Model insights and trust notes", expanded=True):
        if artifact_insight_row is not None and "insight_text" in artifact_insight_row:
            st.write(f"**Summary:** {artifact_insight_row['insight_text']}")
        else:
            st.write("No saved insight summary found for this model and target.")

        st.markdown(
            """
- These predictions estimate **change from 2020 to 2021**, not direct causation.
- High uncertainty means the model was less stable across bootstrap resamples.
- Small predicted changes should be interpreted carefully, especially in mixed land-cover cells.
"""
        )

        comp_invalid_col = f"composition_invalid_2021_pred_{model_choice}"
        if comp_invalid_col in df_view.columns:
            invalid_rate = pd.to_numeric(df_view[comp_invalid_col], errors="coerce").mean()
            st.caption(
                f"Composition consistency check: {invalid_rate:.1%} of displayed cells have predicted 2021 class shares that do not sum closely to 1.0."
            )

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

    render_top_features(importance_df_art, cfg["target_key"], model_choice)


def render_composition_2021_mode(
    df,
    df_view,
    gj_view,
    cfg,
    model_choice,
    model_label,
    center_lon,
    center_lat,
    artifact_metrics_row,
    artifact_insight_row,
):
    truth_col = f"{cfg['comp_prefix']}_2021"
    pred_col = f"{cfg['comp_prefix']}_2021_pred_{model_choice}"
    error_col = f"{cfg['comp_prefix']}_2021_abs_error_{model_choice}"
    uncertainty_col = f"{cfg['comp_prefix']}_2021_uncertainty_{model_choice}"

    base_2020 = f"{cfg['comp_prefix']}_2020"

    require_columns(df, [truth_col, pred_col, error_col, uncertainty_col])

    truth_vals = pd.to_numeric(df_view[truth_col], errors="coerce")
    pred_vals = pd.to_numeric(df_view[pred_col], errors="coerce")
    error_vals = pd.to_numeric(df_view[error_col], errors="coerce")
    uncertainty_vals = pd.to_numeric(df_view[uncertainty_col], errors="coerce")

    combined_vals = pd.concat([truth_vals, pred_vals], axis=0)
    vmax_comp = safe_quantile(combined_vals, 0.95)
    error_vmax = safe_quantile(error_vals, 0.95)
    uncertainty_vmax = safe_quantile(uncertainty_vals, 0.8)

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

    test_r2 = artifact_metrics_row["test_r2"] if artifact_metrics_row is not None and "test_r2" in artifact_metrics_row else np.nan
    stress_mae = artifact_metrics_row["stress_mae"] if artifact_metrics_row is not None and "stress_mae" in artifact_metrics_row else np.nan

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Mode", "Composition")
    m2.metric("Year", "2021")
    m3.metric("Model", model_label)
    m4.metric("MAE", f"{mae:.4f}")
    m5.metric("Underlying change R²", f"{test_r2:.3f}" if pd.notna(test_r2) else "n/a")

    if pd.notna(stress_mae):
        st.caption(f"Stress-test MAE for the underlying change model: {stress_mae:.4f}")

    with st.expander("Composition insights and limitations", expanded=True):
        if artifact_insight_row is not None and "insight_text" in artifact_insight_row:
            st.write(f"**Summary:** {artifact_insight_row['insight_text']}")
        else:
            st.write("No saved insight summary found for this model and target.")

        st.markdown(
            """
- 2021 composition is derived from the predicted change plus the observed 2020 baseline.
- This means uncertainty in change prediction carries into the 2021 composition map.
- Predicted class shares may not be perfectly composition-consistent because each target is modeled separately.
"""
        )

        comp_invalid_col = f"composition_invalid_2021_pred_{model_choice}"
        if comp_invalid_col in df_view.columns:
            invalid_rate = pd.to_numeric(df_view[comp_invalid_col], errors="coerce").mean()
            st.caption(
                f"Composition consistency check: {invalid_rate:.1%} of displayed cells have predicted 2021 class shares that do not sum closely to 1.0."
            )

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


def render_composition_2020_mode(df_view, gj_view, cfg, model_label, center_lon, center_lat):
    truth_col = f"{cfg['comp_prefix']}_2020"
    base_2021 = f"{cfg['comp_prefix']}_2021"

    truth_vals = pd.to_numeric(df_view[truth_col], errors="coerce")
    vmax_comp = safe_quantile(truth_vals, 0.95)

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


st.set_page_config(page_title="Nuremberg Urban Change Explorer", layout="wide")
st.title("Nuremberg Urban Change Explorer")
st.caption("Land-cover change and composition prediction using ESA WorldCover labels and Sentinel-2 features.")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    gj = json.load(f)

props = [feat["properties"] for feat in gj["features"]]
df = pd.DataFrame(props)

center_lon = float(pd.to_numeric(df["centroid_lon"], errors="coerce").mean())
center_lat = float(pd.to_numeric(df["centroid_lat"], errors="coerce").mean())

st.sidebar.header("Controls")

view_mode = st.sidebar.selectbox("View mode", ["Change", "Composition"])
target_label = st.sidebar.selectbox("Target", list(TARGET_CONFIG.keys()))
cfg = TARGET_CONFIG[target_label]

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

metrics_df_art, insights_df_art, importance_df_art = load_model_artifacts(model_choice)
artifact_metrics_row = get_row_for_target(metrics_df_art, cfg["target_key"])
artifact_insight_row = get_row_for_target(insights_df_art, cfg["target_key"])

if view_mode == "Change":
    render_change_mode(
        df=df,
        df_view=df_view,
        gj_view=gj_view,
        cfg=cfg,
        model_choice=model_choice,
        model_label=model_label,
        center_lon=center_lon,
        center_lat=center_lat,
        artifact_metrics_row=artifact_metrics_row,
        artifact_insight_row=artifact_insight_row,
        importance_df_art=importance_df_art,
    )
else:
    if year_choice == "2021":
        render_composition_2021_mode(
            df=df,
            df_view=df_view,
            gj_view=gj_view,
            cfg=cfg,
            model_choice=model_choice,
            model_label=model_label,
            center_lon=center_lon,
            center_lat=center_lat,
            artifact_metrics_row=artifact_metrics_row,
            artifact_insight_row=artifact_insight_row,
        )
    else:
        render_composition_2020_mode(
            df_view=df_view,
            gj_view=gj_view,
            cfg=cfg,
            model_label=model_label,
            center_lon=center_lon,
            center_lat=center_lat,
        )
        