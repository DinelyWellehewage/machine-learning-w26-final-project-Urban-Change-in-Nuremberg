"""
Pipeline runner.

Usage:
    python run.py            # setup + run full pipeline
    python run.py --app      # launch Streamlit dashboard only
"""

import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"

PIPELINE_STEPS = [
    ("Step 1/7: Build boundary & grid", ["-m", "src.geo.run_make_boundary_and_grid"]),
    ("Step 2/7: WorldCover labels (2020)", ["-m", "src.labels.run_worldcover_labels", "--year", "2020"]),
    ("Step 2/7: WorldCover labels (2021)", ["-m", "src.labels.run_worldcover_labels", "--year", "2021"]),
    ("Step 3/7: Sentinel-2 features (2020)", ["-m", "src.features.run_sentinel_features", "--year", "2020"]),
    ("Step 3/7: Sentinel-2 features (2021)", ["-m", "src.features.run_sentinel_features", "--year", "2021"]),
    ("Step 4/7: Build modeling dataset", ["-m", "src.datasets.build_dataset"]),
    ("Step 5/7: Train linear model", ["-m", "src.models.train_linear_change"]),
    ("Step 5/7: Train random-forest model", ["-m", "src.models.train_rf_change"]),
    ("Step 6/7: Export predictions (linear)", ["-m", "src.models.predict_and_export", "--model", "linear", "--n_boot", "30"]),
    ("Step 6/7: Export predictions (rf)", ["-m", "src.models.predict_and_export", "--model", "rf", "--n_boot", "30"]),
    ("Step 7/7: Build app GeoJSON", ["-m", "src.app.build_app_geojson"]),
]


def python_path():
    if sys.platform == "win32":
        return str(VENV_DIR / "Scripts" / "python.exe")
    return str(VENV_DIR / "bin" / "python")


def setup():
    """Create venv and install deps if needed."""
    if VENV_DIR.exists():
        return
    print("Creating virtual environment ...")
    venv.create(VENV_DIR, with_pip=True)
    print("Installing dependencies ...")
    py = python_path()
    subprocess.check_call([py, "-m", "pip", "install", "--upgrade", "pip", "-q"])
    subprocess.check_call([py, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt"), "-q"])
    print("Ready.\n")


def pipeline():
    py = python_path()
    for title, args in PIPELINE_STEPS:
        print(f"\n===== {title} =====")
        subprocess.check_call([py] + args, cwd=str(ROOT))
    print("\nPipeline complete!")
    print("To launch the dashboard:  python run.py --app")


def app():
    py = python_path()
    print("Launching Streamlit dashboard ...")
    subprocess.check_call([py, "-m", "streamlit", "run", str(ROOT / "src" / "app" / "app.py")], cwd=str(ROOT))


if __name__ == "__main__":
    setup()

    if len(sys.argv) == 1:
        pipeline()
    elif sys.argv[1] == "--app":
        app()
    else:
        print(f"Unknown argument: {sys.argv[1]}")
        print("Usage:")
        print("  python run.py        # run full pipeline")
        print("  python run.py --app  # launch dashboard")
        sys.exit(1)
