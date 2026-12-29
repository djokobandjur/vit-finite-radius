#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export USER="a$(id -u)" LOGNAME="a$(id -u)" LNAME="a$(id -u)" USERNAME="a$(id -u)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
umask 0002
sha256sum -c SHA256SUMS --quiet
mkdir -p results/main results/pilot
cp E7_zraci.csv results/main/E7_zraci.csv
python -B -u run_e8.py "$1"
