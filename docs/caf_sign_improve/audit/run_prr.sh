#!/bin/bash
# usage: run.sh <gpu|cpu> <script or module:-m name> <log> [args]; one GPU job at a time; logs in outputs/caf_improve/logs
cd /home/haipd/SLP
export PYTHONPATH=.:src:docs/caf_sign_improve/audit:docs/slp_redesign/audit:docs/proposal15_caf_next/audit:outputs/slp_redesign/pylib
export NUMBA_NUM_THREADS=6 TMPDIR=/dev/shm TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=$1; s=$2; l=$3; shift 3
if [ "$d" = cpu ]; then export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2; n="nice -n 5"; else export OMP_NUM_THREADS=4; n=""; fi
case "$s" in methods.*) t="-m $s";; *) t="docs/slp_redesign/audit/$s.py";; esac
$n python -u $t "$@" > outputs/caf_improve/logs/$l.log 2>&1
echo "exit $?" >> outputs/caf_improve/logs/$l.log
