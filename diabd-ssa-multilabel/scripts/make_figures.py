#!/usr/bin/env python
"""Draw Figures 2 and 6-10 (PNG) from the experiment results and tables. Run make_tables.py first."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from diabd_ssa.figures import build_figures  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/DiaBD_A.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tables", default=None, help="default: <results>/tables")
    ap.add_argument("--out", default=None, help="default: <results>/figures")
    a = ap.parse_args()
    build_figures(a.data, a.results, a.tables or os.path.join(a.results, "tables"),
                  a.out or os.path.join(a.results, "figures"))
