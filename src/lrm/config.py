"""Experiment grid (configs/experiments.yaml) and repository paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())

DATA_DIR = ROOT / "data"                       # cached inputs (gitignored), see scripts/prepare.py
RESULTS = ROOT / "results"
MATRIX_DIR = RESULTS / "matrices"              # <tag>.json committed, <tag>.npy gitignored
TABLES = RESULTS / "tables"
MEASUREMENTS = RESULTS / "measurements"
PRECISION_DIR = RESULTS / "precision"
EXPLORE_FIGS = RESULTS / "figures"             # per-protocol diagnostic plots from analyze.py
REPORT_DIR = ROOT / "report"
MAIN_FIGS = REPORT_DIR / "figures" / "main"
SUPP_FIGS = REPORT_DIR / "figures" / "supp"
