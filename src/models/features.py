import pandas as pd


FEATURE_PREFIXES = ("B", "ND")
BASELINE_STATE_COLS = ["built_up_prop_2020", "veg_prop_2020", "water_prop_2020"]


def add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in df.columns:
        if col.endswith("_2020") and col.startswith(FEATURE_PREFIXES):
            base = col.replace("_2020", "")
            col_2021 = f"{base}_2021"

            if col_2021 in df.columns:
                df[f"{base}_delta"] = df[col_2021] - df[col]

    return df


def build_feature_columns(df: pd.DataFrame):
    raw_cols = [
        c for c in df.columns
        if c.startswith(FEATURE_PREFIXES) and (c.endswith("_2020") or c.endswith("_2021"))
    ]

    delta_cols = [c for c in df.columns if c.endswith("_delta")]

    state_cols = [c for c in BASELINE_STATE_COLS if c in df.columns]

    return raw_cols + delta_cols + state_cols


def prepare_features(df: pd.DataFrame):
    df = add_delta_features(df)
    feature_cols = build_feature_columns(df)
    return df, feature_cols
