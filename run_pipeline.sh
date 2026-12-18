#!/usr/bin/env bash
# Reproduce the fixed file 110 from release archives. No training or upload.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=3
PY=${PYTHON:-python}
"$PY" src/split.py
"$PY" full20/reproduce110.py
