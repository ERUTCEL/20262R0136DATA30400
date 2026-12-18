#!/usr/bin/env bash
# CPU reproduction from the selected releases. No training and no network requests.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=3
PY=${PYTHON:-python}
"$PY" src/split.py
"$PY" full20/roberta_only.py "$@"
