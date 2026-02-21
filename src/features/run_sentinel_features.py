import argparse
import pandas as pd

from src.utils_dirs import ensure_dirs
from src.config import DATA_PROCESSED
from src.features.sentinel_features import build_s2_features_for_year


def main(year: int):
    ensure_dirs()

    feat, meta = build_s2_features_for_year(
        year=year,
        resolution_m=20,       # keep it reasonably fast
        per_tile_scenes=2,     # tile-safe coverage
        cloud_lt=30            # slightly relaxed for stability
    )

    out_path = DATA_PROCESSED / f"features_s2_{year}.csv"
    feat.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("Meta:", meta)
    print("NaN counts:\n", feat.isna().sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()
    main(args.year)
