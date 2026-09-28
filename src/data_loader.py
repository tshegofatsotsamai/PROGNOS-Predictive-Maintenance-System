"""
Thin caching layer the dashboard pages use to load the pre-engineered
feature frames and saved metrics — so every page reads consistent data
without recomputing rolling-window features on every click.
"""

import json

import pandas as pd
import streamlit as st

from . import config


@st.cache_data
def load_feature_frames():
    df_train = pd.read_parquet(config.TRAIN_FEATURES_CACHE)
    df_test = pd.read_parquet(config.TEST_FEATURES_CACHE)
    return df_train, df_test


@st.cache_data
def load_feature_columns():
    with open(config.FEATURE_COLUMNS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    with open(config.METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_boosts():
    with open(config.BOOSTS_PATH) as f:
        return json.load(f)
