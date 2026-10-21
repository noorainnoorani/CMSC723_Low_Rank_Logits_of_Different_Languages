#!/usr/bin/env bash
# Tables, figures and report/REPORT.pdf from the saved runs and measurements (no GPU needed).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/report/analyze.py         # results/tables/{summary,correlations}.csv, results/figures/
uv run python scripts/report/subsample_ci.py    # results/tables/subsample.csv
uv run python scripts/report/report_figs.py     # report/figures/main/, results/tables/report_table.csv
uv run python scripts/report/supplementary.py   # report/figures/supp/
uv run python scripts/report/build_pdf.py       # report/REPORT.pdf
