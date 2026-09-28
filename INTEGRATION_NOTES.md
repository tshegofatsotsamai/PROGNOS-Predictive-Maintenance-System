# Integration Notes

This folder is the combined, runnable project.

## Main entry point

```bash
pip install -r requirements.txt
python run_project.py
```

The launcher checks the dataset, trains the XGBoost model when artifacts are missing,
and then starts the Streamlit dashboard. Use `python run_project.py --retrain` to force
fresh training.

## Dataset formats accepted

Place the FD001 files in `data/` using either:

- `train_FD001.csv`, `test_FD001.csv`, `RUL_FD001.csv`, or
- the original NASA files `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`.

The raw whitespace TXT format is parsed automatically.

## Integration fixes included

- One-command startup and model-training flow.
- Shared dataset readiness checks.
- CSV + original NASA TXT ingestion.
- Test-engine RUL mapping validated against the actual engine IDs/count.
- Live Simulation state persists correctly across Streamlit reruns.
- Live Simulation no longer duplicates paused cycles in history.
- SHAP direction labels now describe support/opposition to the predicted class rather
  than incorrectly calling every positive SHAP value an increase in risk.
- Existing training/inference feature path remains shared to avoid preprocessing drift.
