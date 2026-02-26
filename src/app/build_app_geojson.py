import pandas as pd
import geopandas as gpd
from pathlib import Path
from src.config import DATA_PROCESSED


def main():

    print("Building final GeoJSON for Streamlit app...")

    # --------------------------------------------------
    # Load grid geometry
    # --------------------------------------------------
    grid = gpd.read_file(DATA_PROCESSED / "grid_250m_utm.geojson")

    # --------------------------------------------------
    # Load modeling dataset (true change)
    # --------------------------------------------------
    df_model = pd.read_csv(DATA_PROCESSED / "modeling_dataset_2020_2021.csv")

    df_model = df_model[[
        "grid_id",
        "built_up_prop_2020",
        "built_up_prop_2021",
        "d_built"
    ]]

    df_model = df_model.rename(columns={
        "d_built": "d_built_true"
    })

    gdf = grid.merge(df_model, on="grid_id", how="left")

    # --------------------------------------------------
    # Merge Linear predictions
    # --------------------------------------------------
    linear_path = Path("outputs/app/preds_linear.csv")

    if linear_path.exists():
        preds_linear = pd.read_csv(linear_path)

        preds_linear = preds_linear.rename(columns={
            "d_built_pred": "d_built_pred_linear",
            "abs_error": "abs_error_linear"
        })

        gdf = gdf.merge(
            preds_linear[[
                "grid_id",
                "d_built_pred_linear",
                "abs_error_linear"
            ]],
            on="grid_id",
            how="left"
        )

        print("✔ Linear predictions merged")

    else:
        print("⚠ Linear predictions file not found")

    # --------------------------------------------------
    # Merge Random Forest predictions
    # --------------------------------------------------
    rf_path = Path("outputs/app/preds_rf.csv")

    if rf_path.exists():
        preds_rf = pd.read_csv(rf_path)

        preds_rf = preds_rf.rename(columns={
            "d_built_pred": "d_built_pred_rf",
            "abs_error": "abs_error_rf"
        })

        gdf = gdf.merge(
            preds_rf[[
                "grid_id",
                "d_built_pred_rf",
                "abs_error_rf"
            ]],
            on="grid_id",
            how="left"
        )

        print("✔ Random Forest predictions merged")

    else:
        print("⚠ Random Forest predictions file not found")

    # --------------------------------------------------
    # Save final GeoJSON
    # --------------------------------------------------
    output_dir = Path("outputs/app")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "app_2020_2021.geojson"

    gdf = gdf.to_crs("EPSG:4326")
    gdf.to_file(output_path, driver="GeoJSON")

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()