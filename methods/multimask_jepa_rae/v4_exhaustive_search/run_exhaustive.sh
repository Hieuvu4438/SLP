#!/usr/bin/env bash
# Run the protocol 08 study from a content-verified source snapshot.
set -euo pipefail

if (( $# < 1 || $# > 3 )); then
  printf 'Usage: %s OUTPUT [CONFIG.yaml] [audit|reference|calibration|L1|L2|L3|L4|L5|forks]\n' "$0" >&2
  exit 2
fi

repo=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$1"
job=$(cd "$1" && pwd)
source_snapshot="$job/code"
until_phase=${3:-L5}
config="$job/config.yaml"
python_bin=${SLP_EXHAUSTIVE_PYTHON:-$(command -v python)}
mkdir -p "$job/logs"
exec 9>"$job/.supervisor.lock"
flock -n 9 || { printf 'A supervisor already owns %s\n' "$job" >&2; exit 3; }
if [[ -n ${2:-} ]]; then
  if [[ -e "$config" ]]; then
    cmp -s "$2" "$config" || { printf 'Job config changed: %s\n' "$config" >&2; exit 2; }
  else
    cp "$2" "$config"
  fi
elif [[ ! -e "$config" ]]; then
  printf '{}\n' > "$config"
fi

if [[ ! -d "$source_snapshot" ]]; then
  tmp=$(mktemp -d "$job/code.XXXXXXXX")
  mkdir -p "$tmp/methods"
  rsync -a --exclude='__pycache__' "$repo/methods/multimask_jepa_rae" "$tmp/methods/"
  rsync -a --exclude='__pycache__' "$repo/src" "$tmp/"
  for name in configs data third_party results; do
    ln -s "$repo/$name" "$tmp/$name"
  done
  git -C "$repo" rev-parse HEAD > "$tmp/GIT_HEAD"
  (cd "$tmp" && find methods src -type f -print0 | sort -z | xargs -0 sha256sum > source.sha256)
  mv "$tmp" "$source_snapshot"
fi
(cd "$source_snapshot" && sha256sum --quiet -c source.sha256)

cd "$source_snapshot"
export PYTHONPATH="$source_snapshot/src:$source_snapshot"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=${SLP_EXHAUSTIVE_CPU_THREADS:-4}
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'printf "%s exit=%s\n" "$(date -Is)" "$?" >> "$job/logs/job.log"' EXIT

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$job/logs/job.log"; }
wait_gpu() {
  local required=$1 available compute_count limit=${SLP_EXHAUSTIVE_MAX_OTHER_GPU_PROCS:-0}
  while true; do
    available=$(nvidia-smi --id="${SLP_EXHAUSTIVE_GPU_ID:-0}" \
      --query-gpu=memory.free --format=csv,noheader,nounits)
    compute_count=$(nvidia-smi --id="${SLP_EXHAUSTIVE_GPU_ID:-0}" \
      --query-compute-apps=pid --format=csv,noheader,nounits | awk '/^[0-9]/{n++} END{print n+0}')
    if (( compute_count <= limit && available >= required )); then
      log "CUDA has ${available} MiB free and ${compute_count} other compute processes"
      return
    fi
    log "Waiting for CUDA (${compute_count}/${limit} other compute processes, ${available}/${required} MiB free)"
    sleep 60
  done
}

cli=("$python_bin" -m methods.multimask_jepa_rae.v4_exhaustive_search exhaustive
  --output "$job/study" --config "$config" --cpu-threads "${SLP_EXHAUSTIVE_CPU_THREADS:-4}")
if [[ ${SLP_EXHAUSTIVE_RETRY_FAILED:-0} == 1 ]]; then cli+=(--retry-failed); fi
if [[ ! -e "$job/study/shared/policy_mask_audit.json" ]]; then
  wait_gpu "${SLP_EXHAUSTIVE_AUDIT_FREE_MIB:-6144}"
  log "Native train/dev and mask audit"
  "${cli[@]}" --until audit 2>&1 | tee -a "$job/logs/audit.log"
fi
if [[ "$until_phase" != audit && ! -e "$job/.reference.done" ]]; then
  wait_gpu "${SLP_EXHAUSTIVE_REFERENCE_FREE_MIB:-8192}"
  log "Training REF5 and measuring the L0 bank"
  "${cli[@]}" --until reference 2>&1 | tee -a "$job/logs/reference.log"
  touch "$job/.reference.done"
fi
if [[ "$until_phase" != audit && "$until_phase" != reference ]]; then
  wait_gpu "${SLP_EXHAUSTIVE_FREE_MIB:-12288}"
  log "Running protocol 08 until $until_phase"
  "${cli[@]}" --until "$until_phase" 2>&1 | tee -a "$job/logs/search.log"
fi
log "Completed $until_phase"
