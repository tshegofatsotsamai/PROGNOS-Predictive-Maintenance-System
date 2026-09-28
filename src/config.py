"""
Single source of truth for constants shared across preprocessing, training,
inference, and the dashboard. Nothing here should be redefined elsewhere —
every module imports from this file so training and inference can never
silently drift apart.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

TRAIN_FILE = DATA_DIR / "train_FD001.csv"
TEST_FILE = DATA_DIR / "test_FD001.csv"
RUL_FILE = DATA_DIR / "RUL_FD001.csv"

MODEL_PATH = ARTIFACTS_DIR / "xgb_model.json"
LABEL_ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.json"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"
BOOSTS_PATH = ARTIFACTS_DIR / "decision_boosts.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TRAIN_FEATURES_CACHE = ARTIFACTS_DIR / "df_train_features.parquet"
TEST_FEATURES_CACHE = ARTIFACTS_DIR / "df_test_features.parquet"

# --------------------------------------------------------------------------
# Dataset schema (C-MAPSS FD001)
# --------------------------------------------------------------------------
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]
BASE_COLUMNS = ["unit_number", "time_cycles"] + SETTING_COLUMNS + SENSOR_COLUMNS

ROLLING_WINDOW = 5

# --------------------------------------------------------------------------
# Risk labelling — RUL thresholds (cycles). Not tuned against the test set.
# --------------------------------------------------------------------------
HIGH_RISK_MAX_RUL = 30      # RUL <= 30  -> High
MEDIUM_RISK_MAX_RUL = 100   # 30 < RUL <= 100 -> Medium; RUL > 100 -> Low

CLASS_ORDER = ["Low", "Medium", "High"]
TARGET_RECALL = 0.80

# --------------------------------------------------------------------------
# Health score weights — documented, reproducible, not arbitrary.
# health_score = 100 * (w_low * P(Low) + w_medium * P(Medium) + w_high * P(High))
# i.e. a probability-weighted "healthiness" score: Low risk contributes full
# health, Medium contributes half, High contributes none.
# --------------------------------------------------------------------------
HEALTH_SCORE_WEIGHTS = {"Low": 1.0, "Medium": 0.5, "High": 0.0}

# --------------------------------------------------------------------------
# Maintenance recommendations — keyed by risk label
# --------------------------------------------------------------------------
RECOMMENDATIONS = {
    "Low": {
        "action": "Routine monitoring",
        "detail": "No elevated failure risk detected. Continue standard operating "
                   "and inspection schedules.",
        "urgency": "Scheduled",
    },
    "Medium": {
        "action": "Increased monitoring / planned inspection",
        "detail": "Sensor patterns show signs of degradation. Schedule a planned "
                   "inspection and monitor trend closely before the next maintenance window.",
        "urgency": "Plan within upcoming cycle",
    },
    "High": {
        "action": "Priority inspection",
        "detail": "Elevated predicted failure risk. Prioritise inspection of this "
                   "unit. This is a predictive risk classification, not a confirmed "
                   "physical diagnosis — a qualified technician should verify before "
                   "any maintenance action is taken.",
        "urgency": "Immediate",
    },
}

# --------------------------------------------------------------------------
# Brand
# --------------------------------------------------------------------------
BRAND_NAME = "PROGNOS"
BRAND_TAGLINE = "Predictive Intelligence for Industrial Equipment"

# --------------------------------------------------------------------------
# Visual design tokens — white industrial console, teal accent
# --------------------------------------------------------------------------
COLORS = {
    "background": "#FFFFFF",
    "surface": "#FFFFFF",
    "surface_alt": "#F6F8F9",
    "surface_muted": "#F3F5F6",
    "border": "#E4E7EB",
    "text_primary": "#1E2428",
    "text_secondary": "#5A6570",
    "accent": "#0F766E",
    "accent_dark": "#0B5C56",
    "accent_light": "#B7E0DB",
    "accent_soft": "#F1F8F7",
    "risk_low": "#0F766E",
    "risk_medium": "#C4841A",
    "risk_high": "#B42318",
}
