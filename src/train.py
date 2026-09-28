"""
Run this once (`python -m src.train`) to train the XGBoost model and save
every artifact the app needs: the model itself, the label encoder, the
feature column order, the calibrated decision boosts, and the honest
evaluation metrics (including whatever the true High-risk recall turns
out to be — this file does not touch or retune against the test set
after the model is finalised).
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from . import config
from . import preprocessing as prep

XGB_CANDIDATES = [
    {
        "name": "Weighted_XGB_depth6",
        "use_smote": False,
        "class_weights": {"Low": 1.0, "Medium": 1.4, "High": 2.0},
        "params": dict(
            n_estimators=350, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ),
    },
    {
        "name": "Weighted_XGB_depth8",
        "use_smote": False,
        "class_weights": {"Low": 1.0, "Medium": 1.6, "High": 2.4},
        "params": dict(
            n_estimators=350, max_depth=8, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ),
    },
    {
        "name": "Weighted_XGB_depth10",
        "use_smote": False,
        "class_weights": {"Low": 1.0, "Medium": 1.8, "High": 3.0},
        "params": dict(
            n_estimators=400, max_depth=10, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ),
    },
    {
        "name": "BalancedSampleWeight_XGB",
        "use_smote": False,
        "class_weights": "balanced",
        "params": dict(
            n_estimators=350, max_depth=8, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ),
    },
    {
        "name": "SMOTE_XGB_depth6",
        "use_smote": True,
        "class_weights": None,
        "params": dict(
            n_estimators=350, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ),
    },
    {
        "name": "SMOTE_XGB_depth8",
        "use_smote": True,
        "class_weights": None,
        "params": dict(
            n_estimators=350, max_depth=8, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ),
    },
]

# NOTE on methodology: this grid is intentionally narrower than the original
# exploratory notebook search. Scanning hundreds of boost combinations
# against a validation set risks selecting validation noise rather than a
# genuine improvement (a limitation worth stating in the README/report).
# This is a deliberately coarser, more defensible grid for the "final"
# deployed model.
MEDIUM_BOOST_GRID = np.round(np.arange(1.00, 2.01, 0.20), 2)
HIGH_BOOST_GRID = np.round(np.arange(1.00, 2.51, 0.20), 2)


def prepare_fit_data(spec, X_fit, y_fit, y_fit_enc, label_encoder):
    if spec["use_smote"]:
        sampler = SMOTE(random_state=42, k_neighbors=5)
        X_res, y_res = sampler.fit_resample(X_fit, y_fit)
        return X_res, label_encoder.transform(y_res), None

    if spec["class_weights"] == "balanced":
        sw = compute_sample_weight(class_weight="balanced", y=y_fit_enc)
    elif isinstance(spec["class_weights"], dict):
        sw = y_fit.map(spec["class_weights"]).values
    else:
        sw = None
    return X_fit, y_fit_enc, sw


def adjusted_prediction_from_proba(proba, label_encoder, medium_boost=1.0, high_boost=1.0):
    adjusted = proba.copy()
    class_to_idx = {label: i for i, label in enumerate(label_encoder.classes_)}
    if "Medium" in class_to_idx:
        adjusted[:, class_to_idx["Medium"]] *= medium_boost
    if "High" in class_to_idx:
        adjusted[:, class_to_idx["High"]] *= high_boost
    pred_idx = np.argmax(adjusted, axis=1)
    return label_encoder.inverse_transform(pred_idx)


def main():
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Building features from raw C-MAPSS files...")
    df_train, df_test, feature_columns = prep.build_train_and_test_features()

    X_train = df_train[feature_columns]
    Y_train = df_train["risk_label"]
    X_test = df_test[feature_columns]
    Y_test = df_test["risk_label"]

    label_encoder = LabelEncoder()
    label_encoder.fit(config.CLASS_ORDER)
    Y_train_enc = label_encoder.transform(Y_train)

    # Validation split from training engines only — test_FD001 stays untouched
    all_units = df_train["unit_number"].unique()
    fit_units, val_units = train_test_split(all_units, test_size=0.20, random_state=17)
    fit_mask = df_train["unit_number"].isin(fit_units)
    val_mask = df_train["unit_number"].isin(val_units)

    X_fit, y_fit = X_train[fit_mask], Y_train[fit_mask]
    X_val, y_val = X_train[val_mask], Y_train[val_mask]
    y_fit_enc = label_encoder.transform(y_fit)

    print("Searching candidate configurations on the validation split...")
    results = []
    for spec in XGB_CANDIDATES:
        print(f"  training {spec['name']} ...")
        X_mf, y_mf_enc, sw = prepare_fit_data(spec, X_fit, y_fit, y_fit_enc, label_encoder)
        model = XGBClassifier(**spec["params"])
        model.fit(X_mf, y_mf_enc, sample_weight=sw)

        val_proba = model.predict_proba(X_val)
        for medium_boost in MEDIUM_BOOST_GRID:
            for high_boost in HIGH_BOOST_GRID:
                val_pred = adjusted_prediction_from_proba(
                    val_proba, label_encoder, medium_boost, high_boost
                )
                recalls = recall_score(
                    y_val, val_pred, labels=config.CLASS_ORDER, average=None, zero_division=0
                )
                results.append({
                    "model": spec["name"],
                    "medium_boost": medium_boost,
                    "high_boost": high_boost,
                    "Low_recall": recalls[0],
                    "Medium_recall": recalls[1],
                    "High_recall": recalls[2],
                    "min_recall": recalls.min(),
                    "macro_f1": f1_score(y_val, val_pred, average="macro"),
                    "accuracy": accuracy_score(y_val, val_pred),
                    "target_met": bool(np.all(recalls >= config.TARGET_RECALL)),
                })

    results_df = pd.DataFrame(results)
    leaderboard = results_df.sort_values(
        by=["target_met", "min_recall", "macro_f1", "accuracy"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    best = leaderboard.iloc[0]
    best_spec = next(s for s in XGB_CANDIDATES if s["name"] == best["model"])
    print(f"\nSelected config: {best['model']} "
          f"(medium_boost={best['medium_boost']}, high_boost={best['high_boost']})")
    print(f"Validation min recall: {best['min_recall']:.1%} | target met: {bool(best['target_met'])}")

    # Final fit on FULL training data
    if best_spec["use_smote"]:
        sampler = SMOTE(random_state=42, k_neighbors=5)
        X_final, y_final_res = sampler.fit_resample(X_train, Y_train)
        y_final_enc = label_encoder.transform(y_final_res)
        final_sw = None
    else:
        X_final = X_train
        y_final_enc = Y_train_enc
        if best_spec["class_weights"] == "balanced":
            final_sw = compute_sample_weight(class_weight="balanced", y=Y_train_enc)
        elif isinstance(best_spec["class_weights"], dict):
            final_sw = Y_train.map(best_spec["class_weights"]).values
        else:
            final_sw = None

    final_model = XGBClassifier(**best_spec["params"])
    final_model.fit(X_final, y_final_enc, sample_weight=final_sw)

    # One honest evaluation on the untouched test set — no retuning after this
    test_proba = final_model.predict_proba(X_test)
    test_pred = adjusted_prediction_from_proba(
        test_proba, label_encoder,
        medium_boost=float(best["medium_boost"]),
        high_boost=float(best["high_boost"]),
    )

    test_acc = accuracy_score(Y_test, test_pred)
    test_recalls = recall_score(Y_test, test_pred, labels=config.CLASS_ORDER, average=None, zero_division=0)
    report = classification_report(Y_test, test_pred, labels=config.CLASS_ORDER, zero_division=0, output_dict=True)
    cm = confusion_matrix(Y_test, test_pred, labels=config.CLASS_ORDER).tolist()

    print(f"\nTest accuracy: {test_acc:.1%}")
    for cls, r in zip(config.CLASS_ORDER, test_recalls):
        met = "PASS" if r >= config.TARGET_RECALL else "below target"
        print(f"  {cls} recall: {r:.1%}  ({met})")

    # --- Save artifacts -----------------------------------------------
    final_model.save_model(str(config.MODEL_PATH))

    with open(config.LABEL_ENCODER_PATH, "w") as f:
        json.dump({"classes": label_encoder.classes_.tolist()}, f, indent=2)

    with open(config.FEATURE_COLUMNS_PATH, "w") as f:
        json.dump(feature_columns, f, indent=2)

    with open(config.BOOSTS_PATH, "w") as f:
        json.dump({
            "medium_boost": float(best["medium_boost"]),
            "high_boost": float(best["high_boost"]),
            "selected_model_config": best["model"],
        }, f, indent=2)

    with open(config.METRICS_PATH, "w") as f:
        json.dump({
            "test_accuracy": float(test_acc),
            "test_recall": dict(zip(config.CLASS_ORDER, test_recalls.tolist())),
            "target_recall": config.TARGET_RECALL,
            "target_met": bool(np.all(test_recalls >= config.TARGET_RECALL)),
            "classification_report": report,
            "confusion_matrix": cm,
            "confusion_matrix_labels": config.CLASS_ORDER,
        }, f, indent=2)

    # Cache engineered feature frames so the app doesn't reprocess raw CSVs
    df_train.to_parquet(config.TRAIN_FEATURES_CACHE, index=False)
    df_test.to_parquet(config.TEST_FEATURES_CACHE, index=False)

    print(f"\nArtifacts saved to {config.ARTIFACTS_DIR}")
    if not np.all(test_recalls >= config.TARGET_RECALL):
        print(
            "\nNOTE: not every class cleared the 80% recall target on the test "
            "set. This is expected to be documented as a genuine project "
            "limitation, not adjusted after the fact."
        )


if __name__ == "__main__":
    main()
