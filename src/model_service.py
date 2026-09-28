"""
Loads the trained model + its artifacts once, and exposes prediction
functions. Every page in the dashboard and the Live Simulation call THIS
module rather than touching XGBoost directly — one place, one behaviour.
"""

import json
from dataclasses import dataclass

import numpy as np
from xgboost import XGBClassifier

from . import config


@dataclass
class PredictionResult:
    risk_label: str                 # decision-rule label (after boost calibration)
    probabilities: dict              # raw model probabilities, e.g. {"Low": 0.7, ...}
    raw_argmax_label: str             # label before boost calibration, for transparency


class ModelService:
    def __init__(self):
        self.model = XGBClassifier()
        self.model.load_model(str(config.MODEL_PATH))

        with open(config.LABEL_ENCODER_PATH) as f:
            self.classes = json.load(f)["classes"]  # order matches encoder fit order

        with open(config.FEATURE_COLUMNS_PATH) as f:
            self.feature_columns = json.load(f)

        with open(config.BOOSTS_PATH) as f:
            boosts = json.load(f)
            self.medium_boost = boosts["medium_boost"]
            self.high_boost = boosts["high_boost"]

        self.class_to_idx = {label: i for i, label in enumerate(self.classes)}

    def predict_proba_raw(self, X):
        """X must already contain exactly self.feature_columns, in order."""
        return self.model.predict_proba(X[self.feature_columns])

    def _apply_boosts(self, proba_row):
        adjusted = proba_row.copy()
        if "Medium" in self.class_to_idx:
            adjusted[self.class_to_idx["Medium"]] *= self.medium_boost
        if "High" in self.class_to_idx:
            adjusted[self.class_to_idx["High"]] *= self.high_boost
        return adjusted

    def predict(self, X) -> list:
        """Returns one PredictionResult per row of X."""
        proba = self.predict_proba_raw(X)
        results = []
        for row in proba:
            raw_idx = int(np.argmax(row))
            adjusted = self._apply_boosts(row)
            boosted_idx = int(np.argmax(adjusted))
            results.append(
                PredictionResult(
                    risk_label=self.classes[boosted_idx],
                    probabilities={cls: float(p) for cls, p in zip(self.classes, row)},
                    raw_argmax_label=self.classes[raw_idx],
                )
            )
        return results

    def predict_one(self, X_single_row) -> PredictionResult:
        return self.predict(X_single_row)[0]


_SERVICE = None


def get_model_service() -> ModelService:
    """Process-wide singleton — the model loads from disk exactly once."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = ModelService()
    return _SERVICE
