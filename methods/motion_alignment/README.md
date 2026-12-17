# Motion Alignment (`methods/motion_alignment`)

status: exploring

Implementation of the research proposal in `docs/proposal11_motion_alignment/`:
**Structured multi-part continuous motion codec + teacher-guided representation alignment + latent flow matching (F0 / REPA F1 / REPA-E F2)** for multilingual 3D Sign Language Production (PHOENIX-2014T, CSL-Daily, How2Sign under the SOKE 133-D SMPL-X protocol).

## PHOENIX experiments, 2026-12-17

The best measured variant on the 519 validation clips reuses the existing A4 codec and EMA flow. A small text planner corrects the slow part of each sampled trajectory. At seed 0 and five Euler steps, Body/Hand DTW-JPE changed from 5.338/6.998 to 4.792/6.689 and SiCLIP R@1 from 66.86% to 71.87%. Six steps retained more of the original hand speed. These are exploratory validation results. The compact F0/F1 comparison did not establish a gain from REPA.

- [Frozen test results on all 642 PHOENIX clips](docs/04_phoenix_test.md)
- [Run diagnosis and paired results](docs/01_diagnosis.md)
- [Research review and THMR checkpoint verification](docs/02_review.md)
- [Method, bundled models, reproduction commands and ablations](docs/03_method_and_runs.md)

For inference load `outputs/motion_alignment/phase_v2/combined6/checkpoints/model.pt` on this workspace. The bundle uses the frozen mBART snapshot. No motion teachers are needed at inference. To apply a training preset, use `python3 -m methods.motion_alignment train --preset ...`. The original A0 defaults remain available.

## Architecture Overview

1. **Data & Text (`data/`)**
   - SOKE 133-D pose split/join (`body+face: 43`, `lhand: 45`, `rhand: 45`) with valid-prefix masking and delta features.
   - Multi-corpus union dataset with $p_d \propto N_d^\alpha$ ($\alpha=0.5$ default) source sampling and ceiling length bucketing `[64, 96, 128, 192, 256, 320, 400]` without dropping rare buckets.
   - Reproducible `sentencepiece.bpe.model -> convert_tokens_to_ids -> [eos, lang]` tokenization for `facebook/mbart-large-cc25` (max 288 tokens) plus offline byte fallback for unit tests.

2. **Geometry & Differentiable FK (`geometry/`)**
   - Differentiable FP32 chunked SMPL-X forward kinematics matching `slp.evaluation.smplx_fk.SMPLXJoints` within $<10^{-5}$ m.
   - Reconstruction loss $L_{rec} = L_{par} + 0.1 L_R + 0.25 L_B + 0.35 L_H + 0.2 L_C + 0.05 L_P$ with 4-region SmoothL1 + velocity/acceleration, 41-joint chordal rotation loss, upper-body FK, fingertip-weighted hand FK, wrist relations, and palm normal cosine loss.

3. **Teachers & Guidance (`teachers/`)**
   - Frozen teacher adapters: MaDiS/SOKE ResNet1D (`s2` and `s4`), Uni-Sign Stage-1 pose-only ST-GCN (`spatial -> wrist fusion -> temporal`), MotionBERT DSTformer (243-frame sliding window with triangular overlap weighting), plus random-init, shuffled, and circular-shift controls.
   - Sharded FP16 feature cache + FP64 train feature statistics (std floor $10^{-4}$, excluding near-constant channels from cosine alignment).
   - Part-wise alignment $A_p$, direct-latent relational loss $G_p$ (64 pairs/clip: half 1–4 steps, half $\ge 5$ steps), temporal direction loss $V_c$, adaptive gradient-norm balancing $w$ (EMA 0.9, interval 20, clip $[0.1, 10]$), and SIGNTOK-inspired text alignment ($T$).

4. **Models (`models/`)**
   - `PartedMotionCodec` & `FlatMotionCodec`: AE and VAE variants, stride $s \in \{1, 2, 4\}$, shared or independent hand trunks, 4-part fusion (`coord` token + part attention + shared temporal blocks), architecture ablations (i)–(v) + no-cross-part control, decoder latent noise robustness, and masked-view SSL / EMA-JEPA predictor.
   - `DurationPredictor`: frozen multilingual duration head ($1057 \to 256 \to 1$, SmoothL1 $\beta=0.2$ on $\log(T/4)$).
   - `LatentFlowDiT`: 10-block 512-width RoPE + cross-attention + adaLN-Zero flow transformer supporting velocity and endpoint parameterizations, Euler/Heun/RK4 solvers, CFG null-token dropping, REPA (F1), REPA-E two-forward stop-gradient boundary (F2), and direct 133-D flow.

5. **Training, Experiment Matrix & Diagnostics (`training/`, `diagnostics/`)**
   - Full experiment presets (`D`, `A0`–`A7`, `T`, `V`, `J`, `F0`/`F1`/`F2`, `decoder_ft`, swapped-teacher control) for pilot and full budgets.
   - Representation probes: PCA spectrum & effective rank, decoder noise sensitivity, text-shuffle predictability $Q_p(t)$, PC-band substitution, part-intervention leakage, cross-signer retrieval, and paired cluster bootstrap.

## Quick Usage

Run through the shared repo entrypoint:

```bash
python scripts/run.py --method motion_alignment --data phoenix_smplx --name debug --seeds 0
```

Run union CLI workflows (teacher caching, codec, duration, flow, diagnostics):

```bash
python -m methods.motion_alignment --help
```

Run tests:

```bash
python -m pytest -q tests/motion_alignment
```
