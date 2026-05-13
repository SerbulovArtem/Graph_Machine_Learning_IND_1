#!/usr/bin/env bash
set -euo pipefail

python -m pip install -U pip setuptools wheel

TORCH_VER="$(python -c 'import torch; print(torch.__version__)')"
PYG_WHL_URL="https://data.pyg.org/whl/torch-${TORCH_VER}.html"

python -m pip install --no-build-isolation --find-links "${PYG_WHL_URL}" pyg-lib torch-scatter torch-sparse