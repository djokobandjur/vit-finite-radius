#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export USER="a$(id -u)" LOGNAME="a$(id -u)" LNAME="a$(id -u)" USERNAME="a$(id -u)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$(dirname "$PWD")/DECOUPLING_P6_E4_Preparation_Batch05${PYTHONPATH:+:$PYTHONPATH}"
umask 0002
sha256sum -c SHA256SUMS
R="../${PWD##*/}_results";mkdir -p "$R/logs"
nohup python -B -u pool.py > "$R/logs/worker_$(hostname)_$(date -u +%Y%m%dT%H%M%S)_$$.log" 2>&1 < /dev/null &
echo "Worker PID $!"
