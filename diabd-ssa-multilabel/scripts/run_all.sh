#!/usr/bin/env bash
# Full reproduction: all experiments, then all tables and figures.
set -euo pipefail
DATA="${1:-data/DiaBD_A.csv}"
JOBS="${2:--1}"
python scripts/run_experiments.py --data "$DATA" --experiments all --n-jobs "$JOBS"
python scripts/make_tables.py --data "$DATA" --results results
python scripts/make_figures.py --data "$DATA" --results results
