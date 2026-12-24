#!/bin/bash
cd /home/haipd/SLP
export PYTHONPATH=.:src:docs/proposal15_caf_next/audit OMP_NUM_THREADS=3
python -u docs/proposal15_caf_next/audit/infer.py > outputs/caf_diag15/logs/infer.log 2>&1
echo "exit $?" >> outputs/caf_diag15/logs/infer.log
