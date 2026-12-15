#!/usr/bin/env bash
set -Eeuo pipefail

if (( $# < 2 || $# > 3 )); then
  printf 'Usage: %s JOB_DIR PRECEDING_JOB_LOCK|- [PYTHON]\n' "$0" >&2
  exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
job=$(cd -- "$1" && pwd)
previous_lock=$2
if [[ "$previous_lock" != - ]]; then
  previous_lock=$(realpath -e -- "$previous_lock")
fi
python=${3:-python}
madis_python="$root/third_party/MaDiS/.venv/bin/python"
snapshot="$job/source"

exec 9>"$job/.worker.lock"
flock -n 9
exec >>"$job/job.log" 2>&1

status() {
  printf '%s %s\n' "$(date -Is)" "$*" > "$job/.status.tmp"
  mv "$job/.status.tmp" "$job/status.txt"
}

trap 'rc=$?; if (( rc != 0 )); then status "stopped (exit=$rc)"; fi' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

export PYTHONPATH="$snapshot:$snapshot/src" PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$snapshot"
sha256sum -c --quiet "$job/source.sha256"
test -x "$madis_python"

if [[ "$previous_lock" != - ]]; then
  status "queued behind $previous_lock"
  flock --shared "$previous_lock" true
fi
status "running J-only on PHOENIX, CSL-Daily and How2Sign; seed=17"
"$python" -u -m methods.multimask_jepa_rae.v2 union \
  --output "$job/study" --config methods/multimask_jepa_rae/v2/union_j_only_seed17.yaml \
  --device cuda --cpu-threads 4 --csl-fps 30 &
worker=$!
printf '%s\n' "$worker" > "$job/worker.pid"
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" || true; exit 143' TERM INT
wait "$worker"
trap 'exit 143' TERM
trap 'exit 130' INT

status "running SiCLIP on the three locked test splits"
for corpus in phoenix csl how2sign; do
  eval_dir="$job/study/test/seed17/J-only-$corpus"
  (
    cd "$root/third_party/MaDiS"
    PYTHONPATH="$PYTHONPATH:$PWD" "$madis_python" -u \
      -m methods.multimask_jepa_rae.v2.siclip --evaluation "$eval_dir" \
      --packed "$root/data/processed/madis" --device cuda
  )
done
status "completed training, locked test and SiCLIP on all three corpora"
