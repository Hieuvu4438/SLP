# affinity_v3: affinity-guided multi-mask selection (protocol 07)

This package implements `docs/07_Affinity_Guided_MultiMask_Experiment_Protocol_SLP.md` for
Method C (JEPA encoder, compact RAE codec, latent flow matching, duration head). Architecture,
losses, optimizer, data contract, evaluator and selection score come from `../v2` unchanged.
The new parts are:

- the mask sampler (one family per example, equal mixtures, no hidden R5);
- the gradient-affinity measurement on a REF5 reference trajectory;
- the locked priority ranking;
- the rung logic built around constituent and parent contrasts.

Nothing here has been trained or run on data. The unit tests use tiny synthetic models.
`tests/multimask_jepa_rae/test_affinity_v3_tracks.py` runs the full `execute` path
(audit → reference → A → B → C → D → lock) and the tracks, with training and evaluation
stubbed.

`test_affinity_v3_integration.py` runs the real `AffinityTrainer` with SMPL-X geometry and the
v2 optimizer on synthetic clips. It covers three stages:
- SSL with PCGrad;
- the MAE stage, plus its gradient meter;
- the pose-space FLOW stage with the frozen-teacher regularizer.

`test_affinity_v3_ssl.py` covers R1/R2:
- the frame policy: core draws, no face masking, no masking in padding, keyed by crop;
- C_h keeps hand context on both sides; R reproduces the per-part counts of a bank row;
- a hidden-pose change does not leak into the masked inputs, including through velocity;
- the frame-model affinity matches the TAG and ETAP definitions;
- the R2 provider: strict loading, a frozen teacher, a save/load round trip;
- provenance of the pinned copy;
- an end-to-end run of the real R1 pipeline (J-only, R-only, H-C_h) and R2 pipeline, from
  JEPA through codec, calibration, flow and dev scoring, then the paired report, on
  synthetic clips on CPU.

## Commands

```bash
# A0: pose stats, loader parity, R bank and family-law audit (no training)
python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until audit
# A1a: REF5 to 12k, affinity bank at 2/4/8/12k, finite TAG, priority lock
python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until reference
# A1-A4 pilots at 8k, then B/C/D
python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until A   # or B, C, D
# conditional tracks after rung A (extension, legacy, rmatch, exposure, intervention, cka,
# mae, pose, or all); each reuses the cached core reports
python -m methods.multimask_jepa_rae.affinity_v3 track --output OUT --name rmatch
# SSL_SLP R1/R2 transfer (§10.3-10.4), dev split only, after the lock:
python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage plan
python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage r1 [--arm J-only]
python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage r1-audit
python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage r2-compat
python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage r2 [--arm J-only]
python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage report --track r1
# optional: the same arms as multimask_signrae study configs
python -m methods.multimask_jepa_rae.affinity_v3 export-signrae --output OUT --dest DIR
# candidate weights and the matched extension rows for a background (no data access)
python -m methods.multimask_jepa_rae.affinity_v3 policies --background H-C_h-T
# sealed test of a checkpoint listed in final_lock.json (v2 evaluator and access log)
python -m methods.multimask_jepa_rae.affinity_v3 test --output OUT --seed 17 --candidate X
```

Each stage resumes from its persisted artifacts. A single worker owns `OUT` through
`.study.lock`. Every artifact is keyed by the frozen `recipe.json` and `manifest.json`, so any
config or code change after launch is refused.

## Protocol sections and the code that implements them

| 07 § | What | Where |
|---|---|---|
| 2.1 | native PHX25, dev_screen 128 / dev_confirm 391, crop 64/96/128/192 | `study.AffinityStudy.__init__`, `study.yaml` |
| 2.2 | locked Method C modules; only the sampler changes | `study.AffinityTrainer` (reuses `v2.optimize.StudyTrainer`) |
| 3 | J/H/W/T/R exactly as v2; new C_h (one hand's 15 finger rotations, .20–.50 span, anchors on both sides); fallback flagged | `families.py` |
| 3.3 | no-training audit: per-family geometry, JSD between family laws, matched/independent Jaccard, common eligible pool | `mask_audit.py`, `study.AffinityStudy.mask_bank` → `shared/mask_audit.{json,parquet}` |
| 4.1 | REF5 20% each, snapshots 2/4/8/12k on the 80k schedule; 12 paired B/B' batches × 2 draws, length-stratified | `study.AffinityStudy.reference`, `measure.build_bank` |
| 4.1 | encoder-only gradients, frozen predictor, cached LayerNorm'd EMA targets, eval mode, FP32, forked RNG, no `.grad`, state hash | `measure.Meter`, `measure.jepa_loss`, `measure.frozen_measurement` |
| 4.2 | Gram `K`, `K_Bval`, `K_V`, per layer; cosine, GCR, magnitude similarity; `‖g_S‖² = pᵀKp`, `cos(g_i, g_S)`, leave-one cosine, cancellation ratio | `affinity.py`, `analysis.pair_table`, `analysis.group_table` |
| 4.2–4.3 | first-order `A_{i→j} = η g_i·g_j / L_j`; incoming `a_j(S) = Σ_{i≠j} p_i A_{i→j}/(1−p_j)`; exact TAG `1 − L_j(θ−ηg_i)/L_j(θ)`, same-batch and held-out, direction-only, η/2 and 2η | `affinity.first_order`, `affinity.incoming`, `measure.Meter.finite_pairs`, `analysis.finite_tables` |
| 4.3 | direct group checks `A_{S→j}`, leave-one `A_{−j→j}` vs pairwise prediction, proxy lookahead | `measure.Meter.finite_group`, `measure.Meter.finite_proxy`, `analysis.group_direct` |
| 4.5 | `P_geo` ridge readout on online features (components over constant-pose scales); `P_txt` language-aware multi-positive InfoNCE heads with length-only and permuted-caption controls | `proxies.py` |
| 5.1 | 30 core subsets, immutable IDs, equal weights | `families.core_subsets`, `families.registry` |
| 5.2 | within-size midrank `R_tag`, `R_proxy`, `P_priority`, .25/.75 sensitivity, P-best, P-discord, adaptive triple/quad, lock before pilots | `ranking.py` → `seedS/group_priority.{json,csv}` |
| 5.3, 7.3 | `Δ_i`, `Δ_best`, `Δ_global`, MC/LOO per parent; positive, negative, redundant, uncertain, marginal harm | `transfer.group_contrasts`, `transfer.classify` |
| 6.1 | A1 singles, A2 pairs, A3 triples (+ adaptive), A4 ≤1 quad (+ optional C0); Full-H 1k, codec 4k, flow 8k, Heun25, predicted length plus oracle-length and caption-shuffle diagnostics; uniform pilot extension | `study.AffinityStudy.screening`, `pilot`, `extend_pilots` |
| 6.1, 6.3 | B ≤6 / C ≤5 arms, required controls inside the cap, rescue counterexample, cap +1 if Spearman < .5; D 80k/50k/40k, seeds 17/29/43, dev_confirm | `study.AffinityStudy.promote`, `rescue`, `later_rung`, `final_teacher` |
| 7.2 | `E_geo` vs J (v2 `GEO` weights), guards (v2 `generation_guards`), margin `−log .98`; within 2% prefer fewer families | `study.AffinityStudy.judge`, `lock` → `final_lock.json` |
| 8 | Cs; Uj/Mj (shared counts, part allocation and Gumbel noise; η=1 vs η=.5); KA/KB with K0A/K0B; saliency and SLERP-error anchors; matched replacement rows and X08 cells | `extensions.py`, `sidecar.py`, `study.extension_policies` |
| 4.1 | secondary encoder+predictor audit (shared predictor in the measured parameters) | `measure.Meter(scope="encoder+predictor")`, `measure.split_params` |
| 5.3 | `Rmatch(S)`: random mask with the realized per-part counts of S's draw on the same key | `families.rmatch`, candidate `Rm@<group>`, `track rmatch` |
| 5.3 | exposure-matched group at 2× updates (per-family exposure of singles, not compute-fair) | `track exposure` |
| 6.3 | linear CKA per part between a group's teacher and each constituent's teacher (same clean clips/positions) | `tracks.cka`, `track cka` |
| 7.3 | PCGrad (Yu et al. 2020: conflicting pairs projected in random order) and fixed per-family loss reweighting on the same group | `tracks.pcgrad`, `tracks.surrogate`, `AffinityTrainer.intervened`, candidates `<group>+pcgrad`/`+reweight`, `track intervention` |
| 8.3 | GRM `G0`/`Gnear` (HH/HB hide one arm chain, FF one finger chain; .16/.24/.32 s; Gnear = .5 uniform + .5 softmax(−d/τ) of train-normalized FK distance; shared family/span/Gumbel noise) | `relations.py`, `extensions.proposal`, sidecar `relations` |
| 8.4 | exact v2 C0–C3 rows and the awareness interaction `Q(C0) − Q(C2) − Q(C3) + Q(C1)`; X08 `Q11 − Q10 − Q01 + Q00` (paired cluster bootstrap) | `transfer.linear_contrast`, `transfer.factorial`, `track legacy`, `track extension` |
| 10.1 | Method B: raw-pose FM (body 120D padded to 180, hands 180 per two-frame token) with `λ·ramp·SmoothL1(LN(E(Π x̂)), sg LN(E(x)))`, x̂ = x_τ + (1−τ)v, gated τ ≥ .5, λ = .1, 5k ramp; no-teacher and random-teacher controls; the teacher is frozen but differentiable w.r.t. its input | `tracks.PoseCodec`, `tracks.teacher_regularizer`, `AffinityTrainer.pose_flow_objective`, `track pose` |
| 10.2 | Method A: MAE codec (trainable E → C → D on masked input), 20% clean examples, `rot6(S) + .25 rot6(O)` plus the shared geometry terms; MAE gradient bank with `g_total = .2 g_clean + .8 Σ p_i g_i`; the MAE codec feeds the same latent flow pilot | `tracks.MAECodec`, `tracks.mae_loss`, `measure.MAEMeter`, `track mae` |
| 10.3 | R1 runs here: pinned SSL_SLP frame model (`ssl_slp/`, provenance in `ssl_slp/SOURCE.md`); only the mask changes. Core families at p = 1 on `M[T, 40]`, face groups never hidden, original frame teacher loss; frame-level R bank from the core law; arms J-only, R0N_TRAJ, R-only, selected, best constituent, parents | `frame_policy.py`, `ssl_transfer.run_arm`, `ssl --stage r1` |
| 10.3 | gradient/TAG audit repeated on the frame model (shared online frame encoder, same keyed masks per family, exact lookahead and first-order) at R1 J-only snapshots | `frame_measure.py`, `ssl --stage r1-audit` |
| 10.4 | R2 runs here: the frozen core EMA teacher of each arm + SignRAE `JointTimeAdapter` `[K,40,192] → [T,768]`, codec and flow fresh with one recipe; reuse only after the data/rotation/normalizer/cadence check | `ssl_slp/v2_teacher.py`, `ssl_transfer.r2_compatibility`, `ssl --stage r2-compat|r2` |
| 10.3–10.4 | paired dev contrasts against J-only of the same track (`E_geo`, cluster bootstrap) | `ssl_transfer.compare`, `ssl --stage report` |
| 10.3–10.4 | optional handoff of the same arms as `multimask_signrae` study configs (`C_h → C_hand`, parity notes) | `signrae_export.py`, `export-signrae` |
| 10.3 | patch mask → frame mask; velocity closure `v_t` hidden when `x_t` or `x_{t−1}` is hidden or invalid (`v_0` follows `x_0`, identical to the R1 `channel_mask`) | `tracks.frame_mask`, `tracks.velocity_closure` |
| 8.4 | FAST lexical boundaries for the exact C0–C3 rows: validated boundary file with provenance, crop-local events under the v2 legality rule, S/B template bank recalibrated from those events, coverage audit | `boundaries.py`, `legacy_boundaries` in `study.yaml`, `AffinityTrainer.boundary_masks` |
| 9 | Spearman/Kendall/Pearson, sign F1/AUROC, regret, top-k recall per size and pooled | `transfer.signal_validity`, `transfer.regret_and_recall` |
| 11.3 | `mask_audit.parquet`, `affinity_observations.parquet`, `group_priority.csv`, `representation_metrics_*.csv`, `generation_per_clip_*.parquet`, `transfer_summary_*.csv`, `signal_validity_*.csv`, `gpu_hours.jsonl` | `study.py` writers |

## Choices where the protocol is silent or loose

These are recorded in `recipe.json`. Change them only in a config before launch.

- **R severity bank.** Calibrated from equal J/H/C_h/W/T draws (the REF5 law). R itself is
  never in the calibration law. The legacy v2 bank (C0 law) is used only for legacy rows such
  as C0.
- **Ranking basis.** The default basis is held-out first-order affinity, with pairs
  time-averaged first (TAG §4.2 / ETAP Eq. 7 order) and equal weight per checkpoint.
  - The basis switches to exact held-out TAG pairs when exact and linear signs agree less
    often than `sign_agreement_floor` (0.8). The switch is flagged in the lock.
- **Direction-only lookahead.** Step size is δ = median over the checkpoint of η‖g_i‖.
- **Group checks.** They cover P-best, P-discord, HCT, HWT and the top-priority quad, on the
  finite-TAG checkpoints and batches.
- **Proxy fitting.** Proxies are refit at every reference checkpoint on the online encoder,
  using train clips (probe cohort). Their validity is checked on dev_screen.
  - Proxy gradients use full clean B' clips with SOKE paired indices.
  - A proxy is used for a group size only if it is valid for every group of that size.
- **Screening teachers.** A screening rung uses the fixed-step teacher at the rung budget.
  - A and B pilots use the final codec/flow step. C and D use dev early stopping on the
    checkpoint cohort.
  - The D teacher is 80k unless its probe is >2% worse than 40k (v2 rule).
- **Pilot extension.** It is triggered only when every A1 single is inadequate:
  - codec inadequate: compact-Z hand error > 1.25× Full-H;
  - flow inadequate: no positive shuffle-gap CI or speed ratio < .5.
  - The extension then applies to all A/B pilots.
- **Global best single.** `Δ_global` uses the core singles only; R-only is a
  non-semantic baseline and is reported separately.
- **Adaptive triple.** Its parent pair must not be clearly worse than its best constituent.
  The quad needs a triple with a positive parent MC whose CI excludes 0.

## Track choices

- **Track fidelity.** Tracks run at the rung-A fidelity (8k SSL, codec 4k, flow 8k, dev_screen,
  Heun25, predicted length). They are judged in the same pool as the core rung-A arms, so the
  contrasts are matched.
  - Track rows persist in `seedS/tracks/arms.json`; `rung_A.json` is never rewritten.
  - `background: auto` is the best feasible core arm at A. `groups: auto` are the best one or
    two core groups.
- **Promotion controls.** A later rung keeps a group's best constituent fixed at rung A, where
  every constituent was measured. Without this, a group would lose its Δ_best control at C/D.
- **PCGrad scope.** PCGrad projects the per-family losses of each microbatch; v2 accumulates
  microbatches into one update. The surrogate loss has the plain loss value and the projected
  gradient, so logs stay comparable.
  - The projection matches the reference code (tianheyu927/PCGrad and
    WeiChengTseng/Pytorch-PCGrad): the running `g_i` is projected against the *original*
    `g_j`, in a fresh random order per task, only when `g_i·g_j < 0`.
  - Projected gradients are summed, as in the paper and the TF code.
- **ETAP first-order score.** The source is Ayman, Mukhopadhyay & Laszka, "Ensemble Prediction
  of Task Affinity for Efficient Multi-Task Learning", ICLR 2026, arXiv:2602.18591, §3.1.
  - `affinity.first_order` is Eq. 5 with no momentum (β = 0): `z_{i→j} = η g_i·g_j / L_j` on
    the shared parameters only.
  - `affinity.incoming` with equal weights is Eq. 7: the mean over `G∖{t}`, normalized by
    `|G|−1`.
  - Protocol 07 generalizes Eq. 7 to the sampling weights `p`.
  - Eq. 6 averages over every step; we average equally over the predeclared checkpoints
    instead (protocol §4.3).
- **TAG normalization.** The official TAG code reports `(1 − L_after/L_before)/lr`. Protocol 07
  §4.3 defines `Z` without the `/lr`, and we keep that. At a fixed η the factor is a constant,
  so it does not change any ranking.
- **Method A.** The MAE uses the same encoder, compressor and decoder widths as Method C, with
  no EMA. Candidates: clean-only, R-only, J-only and the top core groups. Its ranking is
  measured on an MAE REF5 trajectory; no JEPA affinity is transplanted.
- **Method B.** The pose "codec" is a parameter-free packing, so the v2 latent flow, sampler
  and evaluator run unchanged in raw pose space. Arms:
  - no teacher (the reference);
  - a random teacher (the control);
  - the J teacher;
  - the selected group's teacher.

## SSL_SLP R1/R2 (§10.3–10.4)

- **Pinned copy, no cross-method import.** `ssl_slp/` is the committed SignRAE frame model
  from `methods/multimask_signrae` at d153337. It has three marked hooks, listed in
  `ssl_slp/SOURCE.md`, and a test re-checks the hashes against git.
- **R1 masks come from the core sampler.** `C_h` therefore keeps hand context on both sides,
  as in Method C. The `C_hand` of the other package does not.
- **R2 needs a passing compatibility check first.** `r2-compat` compares the core rotations
  with what the R2 provider rebuilds from SignRAE's normalized poses, on train clips. It checks
  values and cadence; clips resampled by the MaDiS crop are skipped. `r2` refuses to run
  without a passing report.
- **Choices where the protocol is loose:**
  - Every arm uses the SignRAE PHOENIX flow recipe (`runs.phoenix`).
  - The frame audit measures the R1 J-only arm at 5/25/50% of its JEPA schedule, at the
    core η, with the core direction-only option.
  - Groups are scored by weighted incoming affinity, as in the core study.

## Not implemented here

- **The FAST segmentor itself.** FAST is an external model; `boundaries.py` consumes its
  output. Without a boundary file, C0–C3 use the v2 motion-event heuristic and are labelled
  as such.
- **Excluded by the protocol.** Native signer evaluation, the official SOKE back-translation
  BLEU, and any test-split access during search.
