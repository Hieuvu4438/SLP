# Motion Alignment (`methods/motion_alignment`)

status: exploring

Structured multi-part continuous motion representations and text-to-sign generative models for 3D Sign Language Production (PHOENIX-2014T, CSL-Daily, How2Sign under the SOKE 133-D SMPL-X protocol).

## Subpackage Layout (Organized by Method)

| Folder | Role / Method | Key Modules |
|---|---|---|
| [`core/`](core/README.md) | Shared foundation (data, mBART, sparse exact SMPL-X FK, teachers, codecs, duration, optim, probes) | `data/`, `geometry/`, `teachers/`, `codec/`, `optim.py`, `probes.py` |
| [`a4_latent_flow/`](a4_latent_flow/README.md) | **Method 1:** A4 teacher-aligned parted codec + Latent Flow DiT (F0 / REPA F1 / REPA-E F2) | `flow.py`, `stages.py`, `experiments.py` |
| [`a4_phase_planner/`](a4_phase_planner/README.md) | **Method 2:** A4 Flow + `PhasePlanner` slow-trajectory blending (5/6 Euler steps) | `planner.py` |
| [`ordered_path_field/`](ordered_path_field/README.md) | **Method 3:** 1-pass `PathField` (1.3M) + linear Ridge semantic pullback & noise conditioning | `ordered_path.py`, `semantic_path.py`, `inference.py` |
| [`articulated_bridge_field/`](articulated_bridge_field/README.md) | **Method 4 (Novel SOTA Target):** Articulated Semantic-Bridge Path Field (`BridgePathField`) + 3D Banded Soft-DTW Divergence + Contrastive Linear-Path Reader + Woodbury Bridge | `bridge_path.py`, `soft_dtw.py`, `semantic_reader.py`, `inference.py` |
| `docs/` | Empirical diagnostics, literature review, and official frozen test reports | `01_diagnosis.md` – `04_phoenix_test.md` |

Root entrypoints kept for repository registry compatibility (`slp.registry` / `scripts/run.py`):
- `method.py` (`class Method(BaseMethod)`), `config.yaml`, `__main__.py`, and `__init__.py` (with transparent legacy import redirection).

## Quick Commands

```bash
# Run full test suite
OMP_NUM_THREADS=4 python -m pytest -q tests/motion_alignment tests/test_methods.py

# Run through repository entrypoint
python scripts/run.py --method motion_alignment --data phoenix_smplx --name debug --seeds 0

# Run CLI utilities
python -m methods.motion_alignment --help
```
