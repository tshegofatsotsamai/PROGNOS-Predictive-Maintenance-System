"""
SHAP explainability, built directly on the trained XGBoost model — not a
separate approximation. Uses shap.TreeExplainer, which computes exact
Shapley values for tree ensembles (fast and exact, unlike the
model-agnostic KernelExplainer).

Two things are exposed:
  - explain_instance(): per-prediction feature contributions for one row
  - global_importance(): mean |SHAP value| per feature across a dataset,
    for the "what does the model care about overall" view
"""

import numpy as np
import pandas as pd
import shap

from .model_service import get_model_service


class ShapService:
    def __init__(self):
        service = get_model_service()
        self.model = service.model
        self.feature_columns = service.feature_columns
        self.classes = service.classes
        self.explainer = shap.TreeExplainer(self.model)

    def _raw_shap_values(self, X):
        """Returns shap values shaped (n_samples, n_features, n_classes)
        for multiclass, or a list of per-class arrays depending on SHAP
        version — normalised here to a consistent (n_samples, n_features, n_classes)."""
        X = X[self.feature_columns]
        raw = self.explainer.shap_values(X)
        if isinstance(raw, list):
            # older SHAP: list of (n_samples, n_features) arrays, one per class
            stacked = np.stack(raw, axis=-1)
        else:
            stacked = raw  # already (n_samples, n_features, n_classes)
        return stacked, X

    def explain_instance(self, X_single_row, predicted_class: str, top_n: int = 8):
        """
        Returns the top_n features driving the prediction of `predicted_class`
        for this single row, as a small dataframe (feature, value, shap_value).
        """
        stacked, X = self._raw_shap_values(X_single_row)
        class_idx = self.classes.index(predicted_class)
        contributions = stacked[0, :, class_idx]

        df = pd.DataFrame({
            "feature": self.feature_columns,
            "feature_value": X.iloc[0].values,
            "shap_value": contributions,
        })
        df["abs_shap"] = df["shap_value"].abs()
        df = df.sort_values("abs_shap", ascending=False).head(top_n)
        return df.drop(columns="abs_shap").reset_index(drop=True)

    def global_importance(self, X_sample, predicted_class: str = "High", top_n: int = 10):
        """
        Mean |SHAP value| per feature across a sample of rows, for one
        class (defaults to High risk, since that's usually the class of
        greatest operational interest).
        """
        stacked, X = self._raw_shap_values(X_sample)
        class_idx = self.classes.index(predicted_class)
        mean_abs = np.abs(stacked[:, :, class_idx]).mean(axis=0)

        df = pd.DataFrame({
            "feature": self.feature_columns,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False).head(top_n)
        return df.reset_index(drop=True)


_SHAP_SERVICE = None


def get_shap_service() -> ShapService:
    global _SHAP_SERVICE
    if _SHAP_SERVICE is None:
        _SHAP_SERVICE = ShapService()
    return _SHAP_SERVICE
