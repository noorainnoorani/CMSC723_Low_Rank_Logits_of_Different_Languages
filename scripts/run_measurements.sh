#!/usr/bin/env bash
# Auxiliary per-language measurements: hidden-state geometry, model competence, tokenizer coverage.
# CPU is enough (set DEVICE=cuda to use the GPU). Outputs go to results/measurements/.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-cpu}
uv run python scripts/measure/hidden_geometry.py --device "$DEVICE"
uv run python scripts/measure/hidden_geometry.py --device "$DEVICE" --untrained
uv run python scripts/measure/model_competence.py --device "$DEVICE"
uv run python scripts/measure/parallel_bits.py --device "$DEVICE"
uv run python scripts/measure/token_diversity.py
