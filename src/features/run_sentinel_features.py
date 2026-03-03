from pathlib import Path
Path("vscode_run_check.txt").write_text("run_sentinel_features.py STARTED\n")

from src.features.sentinel_features import build_s2_features_for_year

def main():
    print(">>> Starting Sentinel feature build")
    build_s2_features_for_year(2020)
    print(">>> Finished 2020")
    build_s2_features_for_year(2021)
    print(">>> Finished 2021")

if __name__ == "__main__":
    main()