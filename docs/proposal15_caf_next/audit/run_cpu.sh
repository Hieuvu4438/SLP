#!/bin/bash
# usage: run_cpu.sh <script> <log> [args]
cd /home/haipd/SLP
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:src:docs/proposal15_caf_next/audit OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
s=$1; l=$2; shift 2
nice -n 5 python -u docs/proposal15_caf_next/audit/$s.py "$@" > outputs/caf_diag15/logs/$l.log 2>&1
echo "exit $?" >> outputs/caf_diag15/logs/$l.log
