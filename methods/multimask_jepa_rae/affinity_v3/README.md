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

## Commands

```bash
# A0: pose stats, loader parity, R bank and family-law audit (no training)
python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until audit
# A1a: REF5 to 12k, affinity bank at 2/4/8/12k, finite TAG, priority lock
python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until reference
# A1-A4 pilots at 8k, then B/C/D
python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until A   # or B, C, D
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

## Not implemented here (out of scope or conditional)

- §10 transfer to Methods A, B and SSL_SLP R1/R2, which live in other method folders.
- GRM and FAST (C1–C3 / X08 beyond the policy rows) runs. The exact v2 C0 and other legacy
  rows are supported through `search.optional_c0` and `search.legacy`.
- The secondary measurement over shared encoder+predictor parameters, PCGrad or reweighting
  interventions, exposure-matched 2× runs, `Rmatch(S)` and CKA.
- Native signer evaluation, the official SOKE back-translation BLEU, and any test-split access
  during search.
