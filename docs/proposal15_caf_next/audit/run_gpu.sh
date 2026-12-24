#!/bin/bash
# usage: run_gpu.sh <script> <log> [args]
cd /home/haipd/SLP
export PYTHONPATH=.:src:docs/proposal15_caf_next/audit OMP_NUM_THREADS=3
s=$1; l=$2; shift 2
python -u docs/proposal15_caf_next/audit/$s.py "$@" > outputs/caf_diag15/logs/$l.log 2>&1
echo "exit $?" >> outputs/caf_diag15/logs/$l.log
