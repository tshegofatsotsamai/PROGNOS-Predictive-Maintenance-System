"""
Shared preprocessing for training and inference.

The project accepts either:
  * CSV files using the documented project headers, or
  * the original NASA C-MAPSS FD001 whitespace-delimited TXT files.

Training and inference call the same feature-engineering functions so the model
never sees a different schema at runtime from the one used during fitting.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _resolve_data_file(path, stem: str) -> Path:
    """Resolve an explicit path or fall back to .csv/.txt files in data/."""
    if path is not None:
        candidate = Path(path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Dataset file not found: {candidate}")

    for suffix in (".csv", ".txt"):
        candidate = config.DATA_DIR / f"{stem}{suffix}"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find {stem}.csv or {stem}.txt in {config.DATA_DIR}"
    )


def _validate_numeric_frame(df: pd.DataFrame, columns: list[str], source: Path) -> pd.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{source.name} is missing required columns: {missing}")

    out = df[columns].copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise ValueError(
            f"{source.name} contains non-numeric or missing values in columns: {bad}"
        )
    return out


def _load_engine_table(path: Path) -> pd.DataFrame:
    """Load train/test data from project CSV or original NASA raw TXT format."""
    # First try a normal CSV with headers.
    if path.suffix.lower() == ".csv":
        candidate = pd.read_csv(path)
        if set(config.BASE_COLUMNS).issubset(candidate.columns):
            return _validate_numeric_frame(candidate, config.BASE_COLUMNS, path)

        # Some users rename the raw NASA file to .csv without adding headers.
        candidate = pd.read_csv(path, header=None)
        # If comma parsing yielded one column, fall back to whitespace parsing.
        if candidate.shape[1] == 1:
            candidate = pd.read_csv(path, sep=r"\s+", header=None)
    else:
        candidate = pd.read_csv(path, sep=r"\s+", header=None)

    if candidate.shape[1] != len(config.BASE_COLUMNS):
        raise ValueError(
            f"{path.name} has {candidate.shape[1]} columns; expected "
            f"{len(config.BASE_COLUMNS)} C-MAPSS columns."
        )

    candidate.columns = config.BASE_COLUMNS
    return _validate_numeric_frame(candidate, config.BASE_COLUMNS, path)


def load_train(path=None):
    return _load_engine_table(_resolve_data_file(path, "train_FD001"))


def load_test(path=None):
    return _load_engine_table(_resolve_data_file(path, "test_FD001"))


def load_rul(path=None):
    source = _resolve_data_file(path, "RUL_FD001")

    if source.suffix.lower() == ".csv":
        candidate = pd.read_csv(source, header=None)
    else:
        candidate = pd.read_csv(source, sep=r"\s+", header=None)

    if candidate.shape[1] != 1:
        raise ValueError(f"{source.name} must contain one RUL value per engine.")

    values = pd.to_numeric(candidate.iloc[:, 0], errors="coerce")
    # Allow a single header row such as RUL / RemainingUsefulLife in CSV files.
    if values.isna().sum() == 1 and pd.isna(values.iloc[0]):
        values = values.iloc[1:].reset_index(drop=True)

    if values.empty or values.isna().any():
        raise ValueError(f"{source.name} contains non-numeric RUL values.")
    return pd.DataFrame({"RUL": values.astype(float)})


def risk_from_rul(rul):
    """RUL -> Low/Medium/High. Thresholds live in config.py, not here."""
    if rul <= config.HIGH_RISK_MAX_RUL:
        return "High"
    if rul <= config.MEDIUM_RISK_MAX_RUL:
        return "Medium"
    return "Low"


def add_train_rul_and_risk(df_train):
    """Train engines run to failure: RUL = max engine cycle - current cycle."""
    df = df_train.copy()
    max_cycles = df.groupby("unit_number")["time_cycles"].transform("max")
    df["rul"] = max_cycles - df["time_cycles"]
    df["risk_label"] = df["rul"].apply(risk_from_rul)
    return df


def add_test_rul_and_risk(df_test, df_rul):
    """
    Test engines stop before failure. RUL_FD001 anchors the true RUL at each
    engine's final recorded cycle; earlier rows count backwards from that anchor.
    """
    df = df_test.copy()

    engine_ids = sorted(df["unit_number"].unique().tolist())
    final_rul_values = df_rul.iloc[:, 0].to_numpy()
    if len(final_rul_values) != len(engine_ids):
        raise ValueError(
            "RUL_FD001 row count does not match the number of test engines: "
            f"{len(final_rul_values)} RUL values vs {len(engine_ids)} engines."
        )

    final_rul_map = pd.DataFrame({
        "unit_number": engine_ids,
        "final_RUL": final_rul_values,
    })

    max_cycle_test = df.groupby("unit_number")["time_cycles"].max().reset_index()
    max_cycle_test.columns = ["unit_number", "max_cycle"]
    max_cycle_test = max_cycle_test.merge(final_rul_map, on="unit_number", how="left", validate="one_to_one")

    df = df.merge(max_cycle_test, on="unit_number", how="left", validate="many_to_one")
    df["rul"] = df["final_RUL"] + (df["max_cycle"] - df["time_cycles"])
    df["risk_label"] = df["rul"].apply(risk_from_rul)
    return df.drop(columns=["max_cycle", "final_RUL"])


def add_rolling_features(df, sensor_columns=None, window=None):
    """Add per-engine rolling mean/std features without crossing engine boundaries."""
    sensor_columns = sensor_columns or config.SENSOR_COLUMNS
    window = window or config.ROLLING_WINDOW

    df = df.sort_values(["unit_number", "time_cycles"]).reset_index(drop=True)

    roll_mean = (
        df.groupby("unit_number")[sensor_columns]
        .rolling(window=window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .add_suffix(f"_rollmean{window}")
    )
    roll_std = (
        df.groupby("unit_number")[sensor_columns]
        .rolling(window=window, min_periods=1)
        .std()
        .fillna(0)
        .reset_index(level=0, drop=True)
        .add_suffix(f"_rollstd{window}")
    )

    return pd.concat(
        [df, roll_mean.reset_index(drop=True), roll_std.reset_index(drop=True)],
        axis=1,
    )


def build_feature_columns(df_with_rolling, sensor_columns=None):
    """Return the exact ordered feature set used by both fitting and serving."""
    sensor_columns = sensor_columns or config.SENSOR_COLUMNS
    rolling_cols = [
        c for c in df_with_rolling.columns if "_rollmean" in c or "_rollstd" in c
    ]
    return sensor_columns + rolling_cols + config.SETTING_COLUMNS + ["time_cycles"]


def build_train_and_test_features():
    """Raw data -> labelled, engineered train/test frames + ordered feature list."""
    df_train = add_train_rul_and_risk(load_train())
    df_test = add_test_rul_and_risk(load_test(), load_rul())

    df_train = add_rolling_features(df_train)
    df_test = add_rolling_features(df_test)
    feature_columns = build_feature_columns(df_train)

    return df_train, df_test, feature_columns


def rows_to_feature_frame(rows_df, feature_columns):
    """Select exactly the model feature columns, preserving training order."""
    missing = [c for c in feature_columns if c not in rows_df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return rows_df[feature_columns]
