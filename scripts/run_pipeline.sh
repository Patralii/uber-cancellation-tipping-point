#!/usr/bin/env bash
# Rebuild everything from scratch and run all tests.   Usage:  bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python data/generate_data.py        # -> data/rides.csv            (synthetic, deterministic)
python -m ml.train                  # -> artifacts/bundle_*.joblib, train_report.json
python -m ml.evaluate               # -> artifacts/metrics.json, test_predictions.csv
python -m ml.leakage_checks         # prints PASS/FAIL per check
python -m unittest discover -s tests -t . -v
