#!/usr/bin/env bash
# Refresh spectral summaries and the tables/figures used by REPORT.md. No GPU needed.
# --refresh-subsamples additionally recomputes 20 subsamples of EVERY matrix (expensive at n=2000).
set -euo pipefail
cd "$(dirname "$0")/.."
refresh_subsamples=false
case "${1:-}" in
  '') ;;
  --refresh-subsamples) refresh_subsamples=true ;;
  *) echo "usage: $0 [--refresh-subsamples]" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MPLBACKEND=Agg
uv run python scripts/report/analyze.py
if "$refresh_subsamples"; then
  uv run python scripts/report/subsample_ci.py
fi
uv run python scripts/report/report_figs.py
uv run python scripts/report/supplementary.py
