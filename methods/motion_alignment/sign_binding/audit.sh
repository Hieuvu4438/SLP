#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=3 PYTHONPATH=.:src:methods/motion_alignment/sign_binding/proposal12_sign_binding HF_HUB_OFFLINE=1
o=outputs/motion_alignment/bind
while [[ ! -f $o/exit_code ]];do sleep 60;done
[[ $(cat $o/exit_code) = 0 ]] || exit 1
python -u configs/experiments/motion_alignment/sign_binding_audit.py "$o/csl" > "$o/audit.log" 2>&1
