#!/usr/bin/env python
"""Build the manuscript and supplementary tables (CSV + Markdown) from the experiment results."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from diabd_ssa import config as C  # noqa: E402
from diabd_ssa.analysis import build_extra_tables  # noqa: E402
from diabd_ssa.tables import build_tables  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/DiaBD_A.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: <results>/tables")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT, help="patient-level bootstrap resamples")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "tables")
    build_tables(a.data, a.results, out)
    build_extra_tables(a.data, a.results, out, n_boot=a.n_boot)
