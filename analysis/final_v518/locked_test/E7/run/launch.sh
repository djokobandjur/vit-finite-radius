#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export USER="a$(id -u)" LOGNAME="a$(id -u)" LNAME="a$(id -u)" USERNAME="a$(id -u)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
umask 0002
sha256sum -c SHA256SUMS --quiet
python -B -u dispatch.py "${1:-pilot}"
