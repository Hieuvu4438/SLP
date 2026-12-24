#!/bin/bash
# usage: run.sh <gpu|cpu> <script> <log> [args]   one GPU job of ours at a time; logs in outputs/slp_redesign/logs
cd /home/haipd/SLP
export PYTHONPATH=.:src:docs/slp_redesign/audit:docs/proposal15_caf_next/audit:outputs/slp_redesign/pylib TMPDIR=/dev/shm TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=$1; s=$2; l=$3; shift 3
if [ "$d" = cpu ]; then export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; n="nice -n 5"; else export OMP_NUM_THREADS=4; n=""; fi
$n python -u docs/slp_redesign/audit/$s.py "$@" > outputs/slp_redesign/logs/$l.log 2>&1
echo "exit $?" >> outputs/slp_redesign/logs/$l.log
