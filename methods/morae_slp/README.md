---
status: exploring   # exploring | promising | final | abandoned
created: 2026-11-24
---

# SignRAE: MoRAE representation autoencoders for sign language production

Text-to-sign (Phoenix-2014T, CSL-Daily, How2Sign; SOKE SMPL-X 133-D) generated in the compact
latent of a self-supervised **Sign-JEPA** encoder, following
[MoRAE](https://arxiv.org/abs/2607.29180) (`third_party/MoRAE`, inference-only release). The full
design, the paper-vs-ours decisions, the experiment plan and the risks are in
[PLAN.md](docs/PLAN.md) (Vietnamese).

**V5 proposal (2026-12-02):** [RESEARCH_V5.md](docs/RESEARCH_V5.md), MBF-Sign (Metric-Bayes Manifold Flow),
with the evidence from the V5 pilots (`configs/experiments/morae_slp/pilot_v5_*.py`, outputs in
`outputs/morae_slp/v5_probes/`).

The follow-on research keeps SignRAE as a baseline. See the
[timing study](docs/RESEARCH_REPEAT_TIMING_FLOW.md) and the
[conditional handshape and palm orientation study](docs/RESEARCH_CONDITIONAL_HANDSHAPE_FLOW.md).

## Package structure

`methods/morae_slp/` is organized into isolated method subpackages (legacy flat imports
`methods.morae_slp.<module>` stay transparently aliased via `__init__.py`):

| Subpackage | Scope |
| --- | --- |
| `core/` | Shared SignRAE/MoRAE backbone (`data`, `layers`, `jepa`, `autoencoder`, `dit`, `flow`, `text`, `training`, `stages`) |
| `v3/` | MoRAE / SignRAE V3 method (`method`, `pretrain`, `gloss`, `retrieval`, `decode`, `diagnostics`, `frontier`, `sweep`, `select_best`, `job`, `smoke`) |
| `multimask/` | Direction 1 (R1) time-varying multi-masking (`J-C_h-W`, etc.) for Sign-JEPA with strict velocity closure (`policies`, `jepa`, `train`, `run_jcw.sh`) |
| `guided_vae/` | VA-VAE guided codec alignment (`alignment`, `representation_probe`) |
| `system_redesign/` | Phoenix assignment & redesigned codec/flow (`assignment`, `redesign_*`) |
| `latent_flow/` | Latent-flow continuation & transport pilots (`latent_flow_pilot`, `latent_transport`, `articulation_transport`, `proximal_transport`) |
| `handshape_timing/` | Conditional handshape, timing & segmental grounding (`receiver_slot_flow`, `segmental_grounding`, `rollout_hand`, `endpoint_readout`, `decoder_subspace`, `articulator_clock`, `gloss_posterior`, `hand_consensus`, `retimed_flow`, `timing_loss`) |

### Multi-Mask Sign-JEPA (`multimask/`, Direction 1 — `J-C_h-W`)

Replaces Stage 1 Sign-JEPA's whole-trajectory masking with time-varying `[B, T, 42]` masks
(`J`: whole-joint stratified 8–12/40, `C_h`: hand-only 15 fingers with 2-sided hand anchors,
`W`: nested arm chain) and strict velocity dependency closure (`v_t` hidden whenever `x_t` or
`x_{t-1}` is hidden or invalid; face groups 40–41 untouched). Saved `jepa.pt` checkpoints are
100% compatible with MoRAE V3 Stage 2 AE and Stage 3 Flow:

```bash
bash methods/morae_slp/multimask/run_jcw.sh outputs/morae_slp/multimask/v3_jcw_seed0 J-C_h-W 0 phoenix_smplx
```

## Hypothesis

A latent learned by *predicting* hidden joint trajectories keeps cross-joint coordination
(handshape, arm configuration) on its high-variance directions and pushes joint-specific residuals
(including SMPL-X fitting jitter) into the low-variance tail. A flow transformer recovers
high-variance directions most accurately. So SignRAE should generate more coherent hands and arms
than the same DiT on a reconstruction latent or on raw poses. Paper evidence (HumanML3D FID):
prediction 0.0253 vs AE 0.0349 vs raw 0.25.

## Method

1. **Sign-JEPA** (`jepa.py`): 8×768 RoPE encoder, 6×384 predictor, and an EMA teacher
   (momentum 0.996→1).
   - Input is the 133-D pose plus per-group velocity.
   - Masking hides 30% of the 42 groups (41 joints plus expression) across all frames. A masked
     group can be a joint, a kinematic chain (a finger, an arm, the head) or a whole hand.
   - Loss: smooth-L1 between the predictor output and LN(teacher).
2. **Compact latent** (`autoencoder.py`): one 3072-wide attention layer turns
   H = LN(Σ last 4 teacher layers) into a diagonal Gaussian with d = 64.
   - A 4×512 RoPE decoder maps it straight back to the pose.
   - Loss: MSE + 1e-4 KL. The checkpoint with the lowest validation MSE is kept.
   - Controls include `latent.kind=vae` and `latent.kind=random` for the Sign-JEPA ablation.
3. **Latent flow** (`dit.py`, `flow.py`): DiT-M (12×512, adaLN-zero on time + pooled mBART +
   language) plus token cross-attention to frozen SOKE mBART.
   - Linear-path velocity MSE in per-channel standardised coordinates, 10% text dropout, EMA 0.9999.
   - A duration head predicts log T.
   - Sampling: RK4 with 5 steps and CFG.

Running all three stages on a single dataset is self-contained (`fit`). The recommended route is
to pretrain stages 1–2 once on the **union of the three train splits** (`pretrain.py`), then
train only the flow for each dataset (`method.init_ae`).

## How to run (from the SLP root)

```bash
# 1-2. Self-supervised stages on the union of train splits (no text; val only for AE selection)
python -m methods.morae_slp.pretrain --stage jepa \
  --datasets phoenix_smplx,csl_smplx,how2sign_smplx_soke --out outputs/morae_slp/pretrain/jepa_union
python -m methods.morae_slp.pretrain --stage ae \
  --datasets phoenix_smplx,csl_smplx,how2sign_smplx_soke --out outputs/morae_slp/pretrain/ae_union_jepa_d64 \
  --init-jepa outputs/morae_slp/pretrain/jepa_union/jepa.pt
# Representation gate (spectrum, C/P loadings, reconstruction ceiling, gloss probe)
python -m methods.morae_slp.diagnostics --data phoenix_smplx \
  --ae outputs/morae_slp/pretrain/ae_union_jepa_d64/ae.pt --spectrum --recon 519 --probe --out g1.json
# 3. Flow on one dataset, scored on dev
python scripts/run.py --method morae_slp --data phoenix_smplx --name morae_phoenix --seeds 0 \
  method.init_ae=outputs/morae_slp/pretrain/ae_union_jepa_d64/ae.pt
# Sampler selection on dev (guidance, steps, noise temperature)
python -m methods.morae_slp.sweep --run outputs/runs/morae_phoenix/morae_slp/<run_id> \
  --cfg 1.5,2.5,3.5,4.5,6.5 --steps 5,8 --temperature 1.0,0.8
```

`configs/experiments/morae_slp/run.sh {g0,g1,g2,sweep,ablations,scale}` scripts the phases of
PLAN.md §7. It runs one process at a time, seed 0, on dev.

- **Other datasets:** use `--data csl_smplx` or `--data how2sign_smplx_soke` (the SOKE How2Sign
  protocol).
- **CPU smoke run:** `method.device=cpu method.debug_limit=8 method.{jepa,ae,flow}.updates=2`
  with small widths. `method.text.backend=bytes` avoids loading mBART.
- **Tuning budget:** every arm (jepa / ae / raw latent) gets the same sampler grid
  {w ∈ 1.5…6.5, steps ∈ {5, 8}, τ ∈ {1.0, 0.8, 0.6}} and the same number of updates.

## Guided VAE (VA-VAE alignment to Sign-JEPA)

`method.align` (`alignment.py`) adds the VA-VAE vision-foundation loss to a codec that trains its
own encoder (`latent.kind` vae or ae): a linear map of the per-frame posterior mean is aligned to
the frame features of a frozen guide with the marginal cosine and marginal distance-matrix losses
(margins 0.5 / 0.25) and the adaptive weight. The guide is the Sign-JEPA teacher
(`align.target=jepa`, `align.teacher=<jepa.pt>`) or a frozen random encoder of the same
architecture (`align.target=random`). The guide and the projection are not saved in `ae.pt`, so a
guided codec is used downstream exactly like a plain VAE. The default (`align.weight` unset or 0)
changes nothing.

`representation_probe.py` probes frozen encoders and codec latents (gloss mAP with label fractions
and equal-width PCA, frame R^2 from the local pose, codec joint error by hand-speed quartile).
`python -m configs.experiments.morae_slp.guided_vae --name <id>` runs the whole study (probes,
two guided codecs, Table-3 flows on the three datasets, summary against the archived Table-3 arms).
Design and decision rules: [RESEARCH_GUIDED_VAE.md](docs/RESEARCH_GUIDED_VAE.md).

## Sign-JEPA ablation

### MoRAE Table 3 in SignRAE V3

Use `--table3` for the objective comparison in [MoRAE §4.3 and Appendix D](https://arxiv.org/pdf/2607.29180).
JEPA learns by masked feature prediction for 60k updates, then fits the compressor and decoder
for 30k updates with the teacher frozen. AE and VAE train the same motion encoder, compressor
and decoder jointly from random initialization for 30k updates. AE decodes the deterministic
latent and minimizes pose MSE. VAE and the JEPA codec decode posterior samples during training
and add a KL penalty with weight `1e-4`. All codecs train on the three-dataset union and are
selected by validation pose MSE using the latent mean. The comparison estimates the effect of
the representation training recipe, including JEPA's additional pretraining budget.

All three arms use V3's framewise 64-D bottleneck, per-dataset train-only normalization,
DiT-M velocity flow, mBART fine-tuning, and fixed Euler-5 sampling without guidance
(`cfg_scale=1`). The seed-0 dev queue trains one stage at a time, with 30k flow updates on
PHOENIX, 60k + 40k on CSL-Daily, and 40k on How2Sign. All arms in a dataset share a noise
temperature of 1.0 (PHOENIX and How2Sign) or 0.7 (CSL-Daily).

```bash
python -u -m configs.experiments.morae_slp.sign_jepa_ablation \
  --name table3_v3_seed0 --table3 --seeds 0 \
  --data phoenix_smplx,csl_smplx,how2sign_smplx_soke --matched-length
```

The primary comparison is hand DTW-JPE on the full dev split, with each arm predicting its
own lengths. Read it alongside body and hand speed ratios, using V3's minimum of 0.5 for
both. `--matched-length` also evaluates both controls at JEPA's predicted lengths with the
same per-clip sampling seed. The paired bootstrap interval reflects the dev clips
conditional on seed 0. `--plan` prints the resolved recipe without starting training.

### Frozen random encoder comparison

| Arm | Stage 1 | Stage 2 on the three training splits |
| --- | --- | --- |
| JEPA | 60k masked-prediction updates | Freeze the EMA teacher and fit compressor + decoder |
| Reconstruction VAE | Skip | Fit the same encoder architecture, compressor and decoder jointly |
| Frozen random | Skip | Freeze the randomly initialized encoder and fit compressor + decoder |

Every codec receives 30k updates with pose MSE and KL weight `1e-4`. All three arms use the
same pose and velocity inputs, the same layer aggregation and a 64-D posterior per frame.
Each flow learns on the posterior mean standardized with that codec's target-dataset train
statistics. All arms use DiT-M and the same mBART fine-tuning, seed, dataset-specific update
schedule and inference settings. PHOENIX uses 30k flow updates, How2Sign 40k, and CSL-Daily a full
60k first phase followed by 40k from its validation-selected checkpoint. Each sampler uses one
draw and Euler-5 with CFG 1. Temperature is 0.7 for CSL-Daily and 1.0 for the other two datasets.

The command below runs the first comparison on PHOENIX dev with the archived seed-0 JEPA codec.
Run it from the repository root.

```bash
python -m configs.experiments.morae_slp.sign_jepa_ablation \
  --name ssl_phoenix_pilot --main-only --reuse-seed0-codec --matched-length
```

Omit `--main-only` for all three arms. Use `--seeds 0,1,2` for a repeated ablation, or
`0,1,2,3,4` for the main table. Use `--data phoenix_smplx,csl_smplx,how2sign_smplx_soke`
for the full matrix. For reportable runs, omit `--reuse-seed0-codec` to rebuild every codec from
the committed source. Choose `--split test` from that source after fixing the recipe on dev.
`--matched-length` is a dev diagnostic that gives both controls the JEPA arm's predicted lengths
for the same seed and clips. Append `--plan` to inspect the recipe, or use `--smoke` with a
separate experiment name to verify the training and evaluation paths on CPU.

Results are under `outputs/morae_slp/ssl_ablation/<name>/`. The runner reuses completed stages
when repeated with the same recipe. `summary.csv` reports mean and sample SD across training
seeds. `summary.json` also reports codec reconstruction, gloss probe mAP on PHOENIX and
CSL-Daily dev, and timings. For hand DTW-JPE (primary) and hand DTW-PA-JPE, the effect is
control minus JEPA, so a positive value favors JEPA. The clip-cluster bootstrap averages
the paired seed effects for each clip before resampling sentence clusters. Its interval is
conditional on the fitted seeds. The seed deltas and their SD show training variability.
Use body and hand speed ratios to check for differences in motion magnitude.

JEPA versus VAE measures the end-to-end value of the JEPA training recipe relative to
reconstruction on the same data. JEPA versus frozen random measures the value of the learned
frozen features. JEPA receives an extra pretraining stage in these comparisons. A claim about
performance at equal compute would require a budget-matched comparison.

### Time budget on one RTX 5880 Ada

A full-width BF16 timing check on the union used batch 128, microbatch 32, and 40 measured
updates per arm after 10 warm-up updates. With other processes using the GPU and data loaded
with zero workers, frozen random averaged 0.289 s/update (2.4 h projected for 30k) and
VAE averaged 0.551 s/update (4.6 h). These projections cover training steps. The staged
estimates include validation and train-latent calibration. Historical runs took 6 h 25 min
for JEPA, 1 h 37 min for its codec, 1 h 33 min for PHOENIX flow plus scoring, and 7 h 31 min
for How2Sign flow plus scoring. The full CSL budget projects from the historical first 20k
and the completed 40k continuation.

| Experiment, run serially | Approximate elapsed time |
| --- | --- |
| PHOENIX dev, JEPA vs VAE, seed 0, archived JEPA codec | 7–11 h |
| PHOENIX dev, all three arms, seed 0, archived JEPA codec | 10–17 h |
| All three datasets, JEPA vs VAE, three seeds, fresh codecs | 135–175 h (about 6–7 days) |
| All three datasets, all three arms, three seeds, fresh codecs | 190–245 h (about 8–10 days) |

These are estimates for a busy single GPU and exclude time waiting for GPU access. A full
three-arm matrix with three seeds writes 36 flow checkpoints including CSL first phases,
about 45 GiB before union codecs and prediction exports.

## v3 options (PLAN_V3.md; implemented, not yet run)

All defaults reproduce v2. Plan: `python -m methods.morae_slp.job --plan v3` (27 stages, one process
at a time; starts with real-data smoke tests). Not started.

| Plan | Key | Meaning |
|---|---|---|
| C1 | `flow.prediction: target`, `flow.target_weighting`, `sampler.solver: replan_implied \| replan_anchored` | x1 prediction (SignNMFlow Eq. 13) and its re-planned samplers (App. C.5: expression-channel rule / pose-channel rule re-anchored on the kept noise). Checkpoints record the parameterisation |
| C2 | `flow.fk_weight_{body,hand}`, `fk_t_min`, `fk_frames` | smooth-L1 (cm) of SOKE-frame joints of decode(x1) vs the GT pose (body rel. pelvis, hands rel. wrists); decoder frozen |
| C3 | `gloss.recognizer`, `flow.gloss_weight`, `gloss_t_min`, `gloss_start` | CTC of a frozen gloss recognizer on x1; recognizer from `python -m methods.morae_slp.gloss train` (train-only, hold-out selection, x1-like corruptions), gate `gloss check` |
| C4 | `retrieval.*` | train-only TF-IDF char-n-gram retrieval (own / verbatim sentences excluded for train queries, text-length term) -> memory tokens in the DiT cross-attention; `retrieval.pt` next to the checkpoints |
| C5 | `sampler.decoder: medoid \| dba`, `sampler.ensemble` | DTW medoid (one real sample) or DTW barycenter of K samples, aligned on SOKE-frame FK points (metric-aware decoding) |
| C6 | `duration.token_count`, `duration.loss: l1 \| l2`, `duration.calibrate` | duration head features / loss; median log-length bias on the fit's val (tune) clips |
| P0.2 | `sampler.length_scale` | duration sensitivity analysis only |

Tools: `sweep.py --decoder --confirm --drop-train-duplicates --length-scale` (`--confirm` scores the
dev clips outside the `--limit` tuning subset), `frontier.py` (matched-speed effect vs a reference's
shrink-to-mean frontier, sentence-clustered bootstrap, Holm), `smoke.py` (real-data smoke test).
Shared: `slp.evaluation.metrics.cluster_bootstrap_ci` (with test).

## Outputs

- `checkpoints/jepa.pt` (when stage 1 runs): the Sign-JEPA online encoder, predictor and teacher.
- `checkpoints/ae.pt`: encoder + compressor + decoder + flow statistics for this train split.
  It can be reused with `method.init_ae`.
- `checkpoints/model.pt`: the EMA generator (DiT, duration head) + decoder + statistics. It is
  restored with `Method.load(run_dir / "checkpoints")`. `model_stepXXXXXX.pt` are the optional
  `flow.snapshot_steps`.
- `predictions.npz` contains normalised `[T, 133]` arrays by clip name. `metrics.json` holds the
  SOKE DTW-JPE / DTW-PA-JPE and kinematic ratios from the shared evaluator.
  `metrics_history.jsonl` holds the stage losses (`jepa/val_target_std` monitors collapse).

## Verification

- `pytest tests/morae_slp` covers:
  - group and unit partitions; masks hide whole units;
  - velocity input and padding invariance of every encoder and decoder;
  - JEPA masking, gradient flow and EMA;
  - all four latent kinds;
  - samplers against the Gaussian reference flow of the paper's Eq. (S7);
  - DiT zero-init and CFG null text;
  - fit → predict → export → reload, and reuse via `init_ae` with locked durations;
  - sampler knobs; diagnostics.
- The shared helpers `latent_spectrum`, `directional_loadings` and `multilabel_average_precision`
  in `slp.evaluation.metrics` have their own tests.
- CPU smoke runs (2 updates per stage, tiny widths) on real data passed through every entry point:
  - `fit`/`predict` + SOKE scoring on Phoenix with the real mBART;
  - `pretrain` on the 56,429-clip union of the three train splits;
  - `sweep`;
  - `diagnostics`.
- An independent code review (2026-11-24) found no serious bugs. Its four minor findings were fixed,
  each with a regression test:
  - `part_mse` now equals the plain MSE when all part weights are equal;
  - the duration head runs in FP32;
  - the flow refuses an uncalibrated `init_ae` when `recalibrate=false`;
  - teacher features are summed in FP32.
- First full-size run finished 2026-11-25 (see Results); flow val loss bottomed at ~26k updates and rose afterwards (overfitting on Phoenix).

## Results

All numbers are DEV (`val`), seed 0, evaluated by the shared SOKE evaluator. Test was not run.
"1 sample" = one generated sequence per sentence (the protocol of the papers). "K=8" = pose-space mean of
8 samples, a different inference procedure (point estimate, heavily damped motion): compare it to the
replica only at matched speed (`frontier_*` stages), never as a head-to-head with the papers.

| Experiment | Data (dev clips) | Inference | JPE body / hand | PA body(ua) / hand | speed ratio b / h | Run dir |
|---|---|---|---|---|---|---|
| v1 control: flow on Phoenix only, 60k last EMA | Phoenix (519) | 1 sample, w=4.5 | 5.55 / 7.35 | 4.89 / 1.50 | 1.02 / 1.09 | outputs/runs/morae_phoenix_main/morae_slp/seed0_20261125-062634-648119 |
| v2: union flow pre-training + fine-tune | Phoenix (519) | 1 sample, w=2 | 5.53 / 7.19 | 4.88 / 1.45 | 0.89 / 0.89 | outputs/runs/morae_v2_phoenix/morae_slp/seed0_20261125-204835-009309 |
| v2 (frontier vs replica, 519 clips) | Phoenix (519) | K=8, w=1.5 | 4.74 / 6.58 | 4.20 / 1.29 | 0.47 / 0.49 | same run, `sweep/rk45_w1.5_tau1_ens8` |
| **v2 recipe, Phoenix only (control)**: mBART fine-tune, token drop 0.1, best-val checkpoint, 30k | Phoenix (519) | 1 sample, w=2 | 5.32 / 6.97 | 4.68 / 1.39 | 0.78 / 0.82 | outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792 |
| same, noise temperature 0.7 | Phoenix (519) | 1 sample, w=1.5, tau=0.7 | 5.20 / 6.94 | 4.58 / 1.37 | 0.66 / 0.68 | same run, `sweep/rk45_w1.5_tau0.7` |
| v2 | CSL-Daily (1,077) | 1 sample, w=2 | 6.28 / 7.99 | 5.58 / 1.49 | 0.91 / 0.91 | outputs/runs/morae_v2_csl/morae_slp/seed0_20261125-235907-455087 |
| v2 | How2Sign, SOKE protocol (1,716) | 1 sample, w=2 | 7.90 / 10.97 | 7.04 / 2.46 | 0.84 / 0.88 | outputs/runs/morae_v2_how2sign/morae_slp/seed0_20261126-023211-910196 |
| replica SignNMFlow v2 (reference) | Phoenix / CSL / How2Sign | 1 sample | 5.17 / 6.98 · 5.72 / 7.38 · 7.50 / 10.85 | 4.59 / 1.37 · 5.06 / 1.33 · 6.73 / 2.35 | 0.65 / 0.77 (Phoenix) | outputs/runs/signmflow_v2_main_* (val) |

Matched-speed comparison against the replica's shrink-to-mean frontier (Phoenix dev, 519 clips, paired
bootstrap 95% CI of arm minus frontier; negative = better than merely shrinking the replica to that speed):
K=8, w=1.5: body -0.18 [-0.25,-0.12], hand -0.29 [-0.37,-0.20], PA-hand -0.047, PA-body(ua) -0.17.
K=8, w=3.5: body +0.13, hand -0.08 [-0.18,+0.01], PA-hand 0.000, PA-body(ua) +0.09: not better than the frontier.
Full JSON: `outputs/morae_slp/diagnostics/frontier_v2_phoenix_dev519.json`.

Phoenix-only control, single sample, w=1.5, tau=0.7 (speed 0.66 / 0.68 vs replica 0.65 / 0.77): raw numbers equal the
replica within 0.03 on three of four columns (hand 6.94 vs 6.98 is lower). At matched hand speed: body +0.02
[-0.06,+0.11], hand +0.12 [+0.01,+0.22], PA-hand +0.03 [+0.01,+0.05], PA-body(ua) -0.02 [-0.09,+0.06]: parity, not a
win. Union pre-training of the flow (v2 rows above) did NOT improve single-sample DTW over this Phoenix-only recipe,
although it lowered the validation flow loss (0.921 vs 0.973)
(`outputs/morae_slp/diagnostics/frontier_ctrl_phoenix_dev519.json`).

## Notes / log

- 2026-11-26: **v3 plan** in [PLAN_V3.md](docs/PLAN_V3.md) (Vietnamese): gap analysis against the SignNMFlow paper and a gated
  improvement plan (target prediction, metric-frame FK loss, gloss-consistency, train-only retrieval, MBR/DBA decoding),
  revised after an independent read-only review.

- 2026-11-25: **v1 diagnosis and v2 plan** in [PLAN_V2.md](docs/PLAN_V2.md) (Vietnamese).
  - The v1 flow memorised the Phoenix sentences. On train clips it reaches JPE 2.24 / 3.26. On dev, the
    latent flow loss *with* text is worse than with null text (1.31 vs 0.94 at 60k; +0.011 gain at 20k).
  - DTW-JPE rewards shrinkage toward the mean.
    - A static Phoenix-mean pose scores body 4.76 on 256 dev clips.
    - The replica moves at 0.66 of GT speed.
    - At a matched shrinkage (w = 1, τ = 0.3), v1 is about level with the replica: 5.19 / 6.87 · 4.57 / 1.36
      vs 5.11 / 6.84 · 4.53 / 1.35.
  - v2 (`python -m methods.morae_slp.job --plan v2`):
    - pretrain the flow on the 56k-sentence union with a fine-tuned mBART, text-token dropout and
      best-val selection, then fine-tune per dataset;
    - sweeps report a single-sample (natural) and a K-sample mean (point estimate) operating point.
  - New keys: `init_flow`, `text.finetune`, `text.lr_scale`, `flow.token_drop`, `sampler.ensemble`.
    New sweep flags: `--ensemble --data --lengths --subset --device`. All defaults reproduce v1.

- 2026-11-24: created. MoRAE ships inference code only, so the training code is ours, written
  from Table S14.
  - The released checkpoint uses DiT-XL, a two-stage decoder and Euler 24 steps. We follow the
    paper's main configuration instead: DiT-M, a single-stage decoder and RK4-5.
  - Paper-silent choices are listed in PLAN.md §2.3.

## Phoenix assignment pilot

[RESEARCH_SYSTEM_REDESIGN.md](docs/RESEARCH_SYSTEM_REDESIGN.md) defines the pair assignment objective,
the codec links and the velocity difference target. Run the single-process seed-0 pilot from the
repository root.

```bash
python -u configs/experiments/morae_slp/system_redesign_phoenix.py --name phoenix_seed0
```

Use `--plan` to print the recipe or `--smoke --name phoenix_smoke` to exercise every branch on a small
train/dev subset. The main pilot uses the 64-channel codec. `--rate` also accepts 32 and 96 for separate
rate runs. The job uses the released Phoenix train/dev manifests and keeps calibration and independent
scorer broadcasts out of encoder, codec and flow training. Because the official dev broadcasts
also occur in train, the pilot reserves a sixth group partition for the official dev assignment
and direction audits. Geometry is measured on all official dev clips. Generated outputs use shared predicted
durations, one Gaussian sample per sentence and Euler with 5 or 20 velocity evaluations.

The job fits three cross-fitted clean teachers and an independent convolutional scorer. It compares
four encoder/codec combinations, then tests the codec link and the gradient loss in a 2×2
generator experiment. Reverse-gradient, hard-label critic and shuffled-posterior branches use the
same flow budget. The job selects time bins on train calibration for both codecs before directional
training and records dev confirmation for each bin. If no bin is shared, both CFM controls still
produce dev predictions. The reported clean-scorer and codec gates indicate whether the pilot
supports increasing the training budget.

Under `outputs/morae_slp/system_redesign/<name>/`, `plan.json` contains input and code hashes.
`status.json` and `progress.jsonl` track the stages. `results.json` contains gate results,
per-branch metrics and paired comparisons. `pairs.npz` records the held-out clip assignments.
Each generator branch saves its checkpoint and predictions at both NFE budgets. Load a checkpoint
with `methods.morae_slp.redesign_flow.RedesignGenerator` and call
`predict(inputs, nfe=5, seed=0)`. Inputs use the repository's named text format with language or
source metadata. The report's assignment scores are a one-seed automatic diagnostic.

After the shared codec and critic checkpoints are ready, a stopped pilot can continue on up to
two processes. Run `configs/experiments/morae_slp/resume_redesign_phoenix.py` with the same job name,
distinct `--lane` values (1 or 2), and disjoint `--arms` lists. Continuation verifies the original
source hashes and reuses fitted heads, saved generators and completed dev evaluations. The lane
directories record individual progress and both lanes publish to the original `results.json`.
