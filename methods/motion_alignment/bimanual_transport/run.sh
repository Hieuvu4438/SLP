#!/bin/bash
set -euo pipefail
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
ds=$1; arm=$2; steps=${3:-600}; seed=${4:-0}
o=outputs/motion_alignment
out=$o/bimanual/${ds}_${arm}_${steps}_$seed
mkdir "$out"
codec=$o/unipropflow/uni_codec_cget.pt
init=$o/bidiflow_llm/multi/bidiflow_qwen_multi_s1.pt
opts=()
case $arm in
 noenv) opts+=(--env-weight 0);;
 norep) opts+=(--es-beta 0);;
 neither) opts+=(--env-weight 0 --es-beta 0);;
esac
variant=$arm
if ((${#opts[@]}));then variant=base;fi
if [[ $ds = phoenix ]];then opts+=(--contrast-weight 0.02);fi
git rev-parse HEAD >"$out/revision"
sha256sum "$codec" "$init" methods/motion_alignment/bimanual_transport/{train,pairs,proposal13/pair_loss}.py >"$out/source.sha256"
set -x
python -u -m methods.motion_alignment.bimanual_transport.train "$o/bind/$ds" "$out" "$codec" "$init" --steps "$steps" --seed "$seed" --batch 2 --grad-accum 4 --grad-ckpt --out-name model --arm "$variant" --corpus "$ds" "${opts[@]}"
if ((steps>2)); then
 python -u -m methods.motion_alignment.bimanual_transport.evaluate "$ds" "$out"
fi
