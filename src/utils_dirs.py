from .config import DATA_RAW, DATA_INTERIM, DATA_PROCESSED, OUTPUTS, FIGURES, APP_OUT

def ensure_dirs():
    for p in [DATA_RAW, DATA_INTERIM, DATA_PROCESSED, OUTPUTS, FIGURES, APP_OUT]:
        p.mkdir(parents=True, exist_ok=True)
