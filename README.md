# PROGNOS — Intelligent Predictive Maintenance System for Industrial Equipment

**Live Demo:** [Explore PROGNOS](https://prognos-predictive-maintenance-system.streamlit.app/)

<img width="1914" height="774" alt="Screenshot 2026-11-27 220358" src="https://github.com/user-attachments/assets/27a36c56-2fe6-435f-9611-e1ec5e67c54d" />

Final-year BSc Computer Science and Statistics capstone project. A decision-support
dashboard for equipment failure-risk monitoring, built around a trained XGBoost
classifier on the NASA C-MAPSS FD001 turbofan degradation dataset.

## What this system does

Given an engine's sensor history, the system:

1. Classifies the current operating cycle into a **Low / Medium / High** failure-risk
   category using a trained XGBoost model.
2. Converts that prediction into a reproducible **0–100 health score**.
3. Explains the individual prediction using **SHAP** (computed from the actual model,
   not illustrative placeholders).
4. Produces a **maintenance recommendation** appropriate to the risk category.
5. Optionally replays a real engine's historical cycles through the same pipeline in
   **Live Simulation**, to demonstrate the workflow over time.

This is a decision-support tool, not a physical diagnostic system. A High-risk flag
means the model estimates elevated failure risk — it does not confirm a specific
component has failed, and a qualified technician should verify before acting on it.

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation — FD001**

- `train_FD001.csv` or `train_FD001.txt` — 100 engines, run to actual failure
- `test_FD001.csv` or `test_FD001.txt` — 100 engines, cut off *before* failure
- `RUL_FD001.csv` or `RUL_FD001.txt` — true remaining useful life at each test engine's cutoff cycle

Remaining Useful Life (RUL) is derived from these files to construct the
Low/Medium/High risk labels used as the model's training target. **RUL itself is not
supplied to the model as an input feature** — this avoids target leakage.

Column naming expected by this project (rename your files' headers if needed):
`unit_number, time_cycles, setting_1, setting_2, setting_3, sensor_1 ... sensor_21`.

## Target construction

- **Training engines** run to failure, so `RUL = max_cycle_for_engine − current_cycle`.
- **Test engines** are cut off early, so `RUL_FD001` anchors the true remaining life at
  each engine's last recorded cycle; earlier rows are computed as
  `anchor_RUL + (last_recorded_cycle − current_cycle)`.
- Risk label thresholds (in `src/config.py`): `RUL ≤ 30` → **High**,
  `30 < RUL ≤ 100` → **Medium**, `RUL > 100` → **Low**. These were set from
  literature convention, not tuned against the test set.

## Feature engineering

21 raw sensors + rolling mean/std per sensor (window = 5 cycles, grouped by engine so
windows never span two engines) + 3 operating settings + `time_cycles`.

## Model & evaluation methodology

`src/train.py` trains several XGBoost configurations (class-weighted, balanced
sample-weight, and SMOTE variants) and tunes a Medium/High decision "boost" on a
validation split carved out of the *training* engines only. The selected
configuration is refit once on the full training set and evaluated **once** on the
untouched `test_FD001` set — that test-set result is not used to retune anything
afterward.

## Known limitation: High-risk recall

The original proposal targeted **≥80% recall on the High-risk class**. Both Random
Forest and XGBoost were explored during development; the achieved result is reported
plainly on the **Model Performance** page and in `artifacts/metrics.json` after you
run training — whatever it is. If it falls short of 80%, that is documented as a
genuine limitation rather than adjusted after the fact by manipulating thresholds,
labels, or the test set. See the Model Performance page for the honest breakdown and
a discussion of contributing factors (e.g. validation-based threshold search can
overfit to validation noise when scanned over many combinations — the grid in
`src/train.py` was deliberately narrowed from earlier, more exhaustive exploration for
this reason).

## Health score

```
health_score = 100 × (P(Low)×1.0 + P(Medium)×0.5 + P(High)×0.0)
```

A probability-weighted "healthiness" score derived directly from the model's own
class probabilities (weights in `src/config.py`). The same input always produces the
same score — it is not an arbitrary visual number.

## Explainability

`src/explainability.py` uses `shap.TreeExplainer` on the actual trained XGBoost model
— this computes exact Shapley values for tree ensembles, not an approximation. The
Explainability page shows per-prediction feature contributions and a global
feature-importance view for the High-risk class.

## Maintenance recommendations

| Risk | Action | Urgency |
|---|---|---|
| Low | Routine monitoring | Scheduled |
| Medium | Increased monitoring / planned inspection | Plan within upcoming cycle |
| High | Priority inspection | Immediate |

Full text lives in `src/config.py` under `RECOMMENDATIONS`.

## Live Simulation

Replays a **real, historical** engine's recorded cycles sequentially — it does not
generate synthetic sensor data. It calls the exact same `model_service`,
`health_score`, and `recommendations` modules as the rest of the dashboard, so nothing
about the prediction logic is duplicated or different in the simulation.

## Architecture

```
run_project.py            Integrated launcher: validates data, trains if needed, starts Streamlit
app.py                    Streamlit entry point, readiness, theme, landing page
pages/
  1_Overview.py            Fleet snapshot + model status
  2_Fleet_Monitoring.py    All engines, sortable/filterable table
  3_Engine_Analysis.py     Single-engine deep dive
  4_Risk_Analysis.py       Fleet-wide risk distribution & trends
  5_Explainability.py      SHAP explanations
  6_Maintenance.py         Prioritised maintenance queue
  7_Model_Performance.py   Honest evaluation metrics
  8_Live_Simulation.py     Sequential historical replay
src/
  config.py                Single source of truth: schema, thresholds, weights, theme
  preprocessing.py         RUL construction + rolling-window features (train & infer)
  train.py                 Training pipeline — run once, saves artifacts
  model_service.py         Loads saved model, serves predictions to every page
  health_score.py          Probability -> 0-100 score
  explainability.py        SHAP TreeExplainer wrapper
  recommendations.py       Risk label -> maintenance text
  simulation.py             Live Simulation replay logic
  data_loader.py           Cached loading of engineered features/metrics for pages
  theme.py                  Shared CSS injection + risk badges
artifacts/                 Created by train.py — model.json, encoder, metrics, etc.
data/                      Place FD001 train/test/RUL files here (CSV or original TXT)
```

The dashboard and Live Simulation both call `model_service`, `health_score`, and
`recommendations` — no prediction logic is duplicated between them.

## Installation & running

```bash
pip install -r requirements.txt

# Put the NASA FD001 files in data/. Either format is accepted:
#   train_FD001.csv / test_FD001.csv / RUL_FD001.csv
# or the original NASA whitespace files:
#   train_FD001.txt / test_FD001.txt / RUL_FD001.txt

python run_project.py
```

`run_project.py` is the integrated launcher. It validates the dataset, trains the
model automatically when artifacts are missing, and then starts Streamlit. Use
`python run_project.py --retrain` when you intentionally want a fresh model.

CSV train/test files may use the documented project headers. The original NASA raw
TXT format is parsed automatically and assigned the correct 26 C-MAPSS columns.

## Verification checklist

- [x] Uses the actual trained XGBoost model (loaded from `artifacts/xgb_model.json`,
      not retrained on app start)
- [x] Preprocessing in the app is the same code path used during training
      (`src/preprocessing.py`, imported by both `train.py` and the pages)
- [x] Predictions are genuine model output, not hardcoded
- [x] Health scores are reproducible from documented weights
- [x] SHAP explanations are computed from the real model via `TreeExplainer`
- [x] Recommendations map directly from the predicted risk label
- [x] Live Simulation replays actual C-MAPSS test rows, in original order
- [x] RUL/risk_label are excluded from the model's feature columns (no target leakage)
- [x] No model results are fabricated — the Model Performance page reports whatever
      `train.py` actually measured on the untouched test set
