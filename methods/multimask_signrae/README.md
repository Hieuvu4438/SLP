# Multi-Mask SignRAE

status: ready

Complete implementation of structured multi-masking strategies (`C0..C8` + baselines) and the
resource-efficient 6→4→2 multi-fidelity candidate selection protocol integrated into **SignRAE**
for 3D Sign Language Production (SLP), following:
- [04_SSL_SLP_MultiMask_Integration.md](docs/04_SSL_SLP_MultiMask_Integration.md)
- [05_Fast_Candidate_Selection_Protocol.md](docs/05_Fast_Candidate_Selection_Protocol.md)

## Architecture & Experimental Tracks

### Package Structure

Modules are organized into isolated subpackages (legacy flat imports `methods.multimask_signrae.<module>` stay transparently aliased via `__init__.py`):

| Subpackage | Scope |
| --- | --- |
| `data_and_masking/` | Data contract, layers, text encoders, Mask Library v2, resumable training loop (`data`, `layers`, `text`, `masking`, `training`) |
| `architecture/` | R0/R0N/R1 Frame & R2 Joint-Time JEPA, Compact AE, Velocity DiT, stages and `BaseMethod` (`jepa`, `autoencoder`, `dit`, `stages`, `method`) |
| `evaluation_and_selection/` | Official-compatible SOKE evaluator, frozen teacher probes & candidate selection (`evaluate`, `probe`, `select`) |
| `study_cli/` | Multi-fidelity study orchestrator & unified CLI (`study`, `cli`) |

| Track | Encoder | Mask Policy | Face Policy | Purpose |
| --- | --- | --- | --- | --- |
| **R0** | FrameEncoder (266D→768, 8L/12H) | `R0_TRAJ` / `legacy` (42 groups) | `full` (133D) | Exact SignRAE legacy parity |
| **R0N** | FrameEncoder (266D→768, 8L/12H) | `R0N_TRAJ` (40 manual groups) | `neutral` (raw face=0) | Controlled manual-only bridge |
| **R1** | FrameEncoder (266D→768, 8L/12H) | Temporal v2 (`J-only`, `R-only`, `C0..C8`, `J95`, `T95`) | `neutral` | Main test of multi-mask geometry |
| **R2** | JointTimeEncoder (40-joint rot6d, patch=2, 192D) + trainable Adapter (`part_attn` / `mean_repeat`) | Temporal v2 (`p=2`) | `neutral` | Joint-time encoder swap into SignRAE codec/flow |

### Critical Engineering Guarantees
1. **Zero Velocity Endpoint Leakage (`jepa.py`)**: For temporal group masks `[B, T, 42]`, pose channel mask `pm` and velocity channel mask `vm` are computed separately with `vm[:, 1:] |= pm[:, :-1]`, so mutating any hidden `pose[t]` produces bit-identical masked online inputs (zero leak via `delta[t]` or `delta[t+1]`).
2. **Strict Neutral Face Contract (`data.py`, `autoencoder.py`)**: Raw jaw/expression (13D) are zeroed before SOKE release normalization, face velocity is identically zero, face groups `(40, 41)` are never masked, and `MotionDecoder(manual_only=True)` predicts 120D manual poses + constant normalized raw-zero face buffer.
3. **Full-Horizon Schedule Preservation (`training.py`, `stages.py`)**: Multi-fidelity rung resumes (`8k → 20k → 40k → 60k`) preserve optimizer, RNG states, and full cosine LR & EMA horizons without restarting.
4. **Official-Compatible SOKE Evaluator & Parity (`evaluate.py`)**: Computes `soke_dtw_jpe_body`, `soke_dtw_jpe_hand`, `soke_dtw_pa_jpe_body_ua`, `soke_dtw_pa_jpe_body_full`, `soke_dtw_pa_jpe_hand`, path lengths, native physical speed/accel ratios, duration MAE/quartile bias, neutral-reference track, and direct FP64 parity against `third_party/SOKE` (`max_abs <= 1e-5`).
5. **Caption-Independent Noise & Guardrails (`method.py`, `select.py`, `study.py`)**: Flow noise is keyed strictly by `(seed, lang, name)` so true vs shuffled caption tests share identical initial noise; selection enforces representation + generation guardrails, 2,000-draw paired cluster bootstrap, and `final_lock.json` gating before any test evaluation.

## Quick Start (from `/home/haipd/SLP`)

```bash
# 1. Verify upstream SOKE DTW/Procrustes/FK parity
python -m methods.multimask_signrae parity --dataset phoenix_smplx --device cuda

# 2. Estimate 6 -> 4 -> 2 multi-fidelity study budget
python -m methods.multimask_signrae study --estimate

# 3. Phase 0: train-only motion bank calibration + 13-family mask simulator audit
python -m methods.multimask_signrae mask-audit --datasets phoenix_smplx \
  --clips 1024 --draws 8 --out outputs/multimask_signrae_audit

# 4. Run multi-fidelity candidate search (audit -> A -> B -> C -> D)
python -m methods.multimask_signrae study --out outputs/multimask_signrae_study --until A --device cuda
python -m methods.multimask_signrae study --out outputs/multimask_signrae_study --until B --device cuda
python -m methods.multimask_signrae study --out outputs/multimask_signrae_study --until C --device cuda
python -m methods.multimask_signrae study --out outputs/multimask_signrae_study --until D --device cuda

# 5. Standalone stage-by-stage training (e.g. R1-C4 on PHOENIX or union)
python -m methods.multimask_signrae pretrain jepa --datasets phoenix_smplx \
  --policy C4 --face-policy neutral --mask-bank outputs/multimask_signrae_audit/mask_bank.json \
  --seed 17 --out outputs/r1_c4_s17/jepa --device cuda
python -m methods.multimask_signrae pretrain ae --datasets phoenix_smplx \
  --jepa outputs/r1_c4_s17/jepa/jepa.pt --face-policy neutral \
  --seed 17 --out outputs/r1_c4_s17/ae --device cuda
python -m methods.multimask_signrae train phoenix \
  --ae outputs/r1_c4_s17/ae/ae.pt --face-policy neutral \
  --seed 17 --out outputs/r1_c4_s17/phoenix --device cuda
python -m methods.multimask_signrae predict --run outputs/r1_c4_s17/phoenix \
  --split val --out outputs/r1_c4_s17/phoenix/val_preds.npz --device cuda
python -m methods.multimask_signrae evaluate phoenix_smplx \
  --predictions outputs/r1_c4_s17/phoenix/val_preds.npz --split val --expect-neutral-face --device cuda

# 6. Locked final test evaluation (ONLY after Rung D writes final_lock.json)
python -m methods.multimask_signrae locked-test \
  --study-dir outputs/multimask_signrae_study --candidate C4 --seed 17 --device cuda
```
