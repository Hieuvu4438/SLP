#!/bin/bash
# usage: run.sh <gpu|cpu> <script or module:-m name> <log> [args]; one GPU job at a time; logs in outputs/caf_improve/logs
cd /home/haipd/SLP
export PYTHONPATH=.:src:docs/caf_sign_improve/audit:docs/slp_redesign/audit:docs/proposal15_caf_next/audit:outputs/slp_redesign/pylib
export NUMBA_NUM_THREADS=6 TMPDIR=/dev/shm TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=$1; s=$2; l=$3; shift 3
if [ "$d" = cpu ]; then export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=${T:-2} OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2; n="nice -n 5"; else export OMP_NUM_THREADS=4; n=""; fi
L=$PWD/outputs/caf_improve/logs/$l.log
if [ "$s" = frozen ]; then cd outputs/caf_improve/frozen_report_20261225; export PYTHONPATH=.:src; s=scripts/run.py; fi  # committed code, for the test split
case "$s" in methods.*) t="-m $s";; scripts/*) t="$s";; *) t="docs/caf_sign_improve/audit/$s.py";; esac
$n python -u $t "$@" > $L 2>&1
echo "exit $?" >> $L
