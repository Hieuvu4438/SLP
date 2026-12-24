#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=3 PYTHONPATH=.:src HF_HUB_OFFLINE=1
o=outputs/motion_alignment
ds=${1:-csl}
arm=${2:-bind}
steps=${3:-600}
seed=${4:-0}
cache=$o/bind/$ds
codec=$o/unipropflow/uni_codec_cget.pt
case $ds in
 csl) key=csl_s2_v2;;
 phoenix) key=phoenix_s2;;
 how2sign) key=h2s_s2;;
 *) exit 2;;
esac
out=$cache/${arm}_${steps}_$seed
mkdir -p "$out"
if [[ ! -e $cache/train.pt ]];then
 python -u -m methods.motion_alignment.sign_binding.cache "$ds" "$cache" "$codec"
fi
batch=(--batch 4 --grad-accum 2)
if [[ $ds != csl ]];then batch=(--batch 2 --grad-accum 4 --grad-ckpt);fi
python -u -m methods.motion_alignment.sign_binding.train "$cache" "$out" "$codec" "$o/bidiflow_llm/$ds/bidiflow_qwen_$key.pt" --corpus "$ds" --arm "$arm" --steps "$steps" "${batch[@]}" --lora-lr 2e-5 --head-lr 4e-5 --out-name model --seed "$seed"
if ((steps>2));then
 python -u -m configs.experiments.motion_alignment.bidiflow_study eval-val "$cache" "$out" "$codec" "$out/model.pt" --corpus "$ds" --steps-ode 4 --cfg-scale 1 --tag "$arm"
fi
