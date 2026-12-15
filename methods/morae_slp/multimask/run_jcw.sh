#!/usr/bin/env bash
# Resumable supervisor for MoRAE V3 + Multi-Mask (J-C_h-W) training (Stage 1 JEPA -> Stage 2 AE -> Stage 3 Flow).
set -euo pipefail

if (( $# < 1 )); then
  printf 'Usage: %s OUTPUT [POLICY=J-C_h-W] [SEED=0] [TARGET_DATASETS=phoenix_smplx] [EXTRA_OVERRIDES...]\n' "$0" >&2
  exit 2
fi

repo=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$1"
job=$(cd "$1" && pwd)
policy=${2:-J-C_h-W}
seed=${3:-0}
targets=${4:-phoenix_smplx}
shift $(( $# >= 4 ? 4 : $# ))

pretrain_datasets=${MORAE_MULTIMASK_PRETRAIN:-phoenix_smplx,csl_smplx,how2sign_smplx_soke}
python_bin=${MORAE_MULTIMASK_PYTHON:-$(command -v python)}
min_free_mib=${MORAE_MULTIMASK_FREE_MIB:-8192}
gpu_id=${MORAE_MULTIMASK_GPU_ID:-0}

mkdir -p "$job/logs"
exec 9>"$job/.supervisor.lock"
flock -n 9 || { printf 'A supervisor already owns %s\n' "$job" >&2; exit 3; }

cd "$repo"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=${MORAE_MULTIMASK_CPU_THREADS:-4}
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'printf "[%s] exit=%s\n" "$(date -Is)" "$?" >> "$job/logs/job.log"' EXIT

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$job/logs/job.log"; }

wait_gpu() {
  local required=$1 available
  while true; do
    available=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( available >= required )); then
      log "CUDA GPU $gpu_id has ${available} MiB free (>= ${required} MiB)"
      return
    fi
    log "Waiting for CUDA GPU $gpu_id (${available}/${required} MiB free)"
    sleep 60
  done
}

wait_gpu "$min_free_mib"
log "Starting MoRAE V3 Multi-Mask ($policy, seed=$seed, pretrain=$pretrain_datasets, targets=$targets)"
"$python_bin" -u -m methods.morae_slp.multimask.train \
  --policy "$policy" \
  --stage all \
  --pretrain-datasets "$pretrain_datasets" \
  --target-datasets "$targets" \
  --out "$job/run" \
  --seed "$seed" \
  "$@" 2>&1 | tee -a "$job/logs/train.log"
log "Completed MoRAE V3 Multi-Mask ($policy, seed=$seed)"
