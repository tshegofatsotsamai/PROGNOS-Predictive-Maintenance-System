"""Project readiness helpers shared by the launcher and Streamlit home page."""

from pathlib import Path

from . import config


DATA_CANDIDATES = {
    "train": [config.DATA_DIR / "train_FD001.csv", config.DATA_DIR / "train_FD001.txt"],
    "test": [config.DATA_DIR / "test_FD001.csv", config.DATA_DIR / "test_FD001.txt"],
    "rul": [config.DATA_DIR / "RUL_FD001.csv", config.DATA_DIR / "RUL_FD001.txt"],
}

REQUIRED_ARTIFACTS = [
    config.MODEL_PATH,
    config.LABEL_ENCODER_PATH,
    config.FEATURE_COLUMNS_PATH,
    config.BOOSTS_PATH,
    config.METRICS_PATH,
    config.TRAIN_FEATURES_CACHE,
    config.TEST_FEATURES_CACHE,
]


def first_existing(paths):
    for path in paths:
        if Path(path).exists():
            return Path(path)
    return None


def data_sources():
    """Return resolved dataset files, accepting either CSV or NASA raw TXT files."""
    return {name: first_existing(paths) for name, paths in DATA_CANDIDATES.items()}


def missing_data_groups():
    return [name for name, path in data_sources().items() if path is None]


def missing_artifacts():
    return [path for path in REQUIRED_ARTIFACTS if not path.exists()]


def artifacts_ready():
    return not missing_artifacts()


def data_ready():
    return not missing_data_groups()
