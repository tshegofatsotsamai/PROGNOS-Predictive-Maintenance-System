"""One-command launcher for the complete Predictive Maintenance System.

Usage:
    python run_project.py
    python run_project.py --retrain

If the dataset is present but trained artifacts are missing, this script trains the
model first and then launches Streamlit. It accepts either CSV files with the project
headers or the original NASA C-MAPSS FD001 whitespace-delimited TXT files.
"""

import argparse
import importlib.util
import subprocess
import sys

from src import config
from src.readiness import artifacts_ready, data_sources, missing_data_groups


def _require_runtime_package(module_name: str, pip_name: str):
    if importlib.util.find_spec(module_name) is None:
        print(f"Missing dependency: {pip_name}")
        print("Install project dependencies first with:")
        print(f"  {sys.executable} -m pip install -r requirements.txt")
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Train (when needed) and launch the dashboard.")
    parser.add_argument("--retrain", action="store_true", help="Force a fresh model training run.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open a browser window.")
    args = parser.parse_args()

    _require_runtime_package("streamlit", "streamlit")
    _require_runtime_package("pyarrow", "pyarrow")

    missing = missing_data_groups()
    if missing:
        print("Dataset is incomplete. Put the NASA C-MAPSS FD001 files in:")
        print(f"  {config.DATA_DIR}")
        print("Accepted names:")
        print("  train_FD001.csv OR train_FD001.txt")
        print("  test_FD001.csv  OR test_FD001.txt")
        print("  RUL_FD001.csv   OR RUL_FD001.txt")
        print(f"Missing groups: {', '.join(missing)}")
        raise SystemExit(1)

    sources = data_sources()
    print("Dataset files:")
    for name, path in sources.items():
        print(f"  {name}: {path.name}")

    if args.retrain or not artifacts_ready():
        reason = "--retrain requested" if args.retrain else "trained artifacts are missing"
        print(f"\nTraining model because {reason}...")
        subprocess.run([sys.executable, "-m", "src.train"], check=True)
    else:
        print("\nTrained artifacts found. Skipping training.")

    command = [sys.executable, "-m", "streamlit", "run", "app.py"]
    if args.no_browser:
        command += ["--server.headless", "true"]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
