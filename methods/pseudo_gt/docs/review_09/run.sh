#!/usr/bin/env bash
# Re-score the local cache without training models or writing over the archived logs.
set -euo pipefail
cd "$(dirname "$0")"
unset NAMES ONLY
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=4
for part in sgnify blur h2s; do
    python -u ../../src/benchmarks/audit_v8_slp_tableA_complete.py --part "$part" 2>&1 | tee "replay_${part}.log"
done
for audit in inventory checks rebuild depth how2sign intersection barrier sgnify common relations face csl soke hac sidecar duplicates parity; do
    python -u "$audit.py" 2>&1 | tee "$audit.log"
done
(cd ../../../.. && python -m pytest -q tests/test_metrics.py) 2>&1 | tee pytest.log
