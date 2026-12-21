#!/usr/bin/env python
"""Run the experiments of the manuscript.

Examples
--------
python scripts/run_experiments.py --data data/DiaBD_A.csv --experiments all --n-jobs -1
python scripts/run_experiments.py --data data/DiaBD_A.csv --experiments ablation main
python scripts/run_experiments.py --data data/DiaBD_A.csv --experiments random_search ablation_5x5
python scripts/run_experiments.py --data data/DiaBD_A.csv --experiments all --quick   # smoke test
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from diabd_ssa.experiments import EXPERIMENTS, run_experiments  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/DiaBD_A.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--experiments", nargs="+", default=["all"], choices=EXPERIMENTS + ["all"])
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    ap.add_argument("--quick", action="store_true", help="tiny search budget (2 x 2) to check the installation")
    a = ap.parse_args()
    exps = EXPERIMENTS if "all" in a.experiments else a.experiments
    out = a.out if not a.quick else os.path.join(a.out, "quick")
    run_experiments(a.data, out, exps, n_jobs=a.n_jobs, quick=a.quick)
