# B. Techniques from monocular 3D human and hand reconstruction that could improve the pseudo-ground truth

Literature note, 27-28 Dec 2026. Setting: one front camera, upper body, 210x260 to 1280x720, about 60k clips and 5-6M frames, one 48 GB GPU.
Pipelines built for signing (KEEPSIGN, SOKE, MV-Sign and others) are covered in `A_pose_pipelines.md`. They appear here only where their ablations test a general technique.

**Evidence tags**
- [full text]: I opened the paper and read the method and the tables cited. Appendices were not always read.
- [abstract only]: abstract, project page or search hit.
- [code]: read in released code or files.
- [inference]: my reasoning, not stated by a source.

All errors are in mm unless marked. PA = Procrustes-aligned. "Not found" means not found with the queries in section 6.

## 1. Ranking: what is worth transferring

| # | Mechanism | Best evidence | Main doubt for signing | Strength |
|---|---|---|---|---|
| 1 | **Contact as its own term.** Fitting to 2D points alone cannot place a hand in depth. | BioTUCH Table 2: 2D-only fitting makes arms worse (57.5 to 77.4), adding contact makes them better (50.2). Goliath-SC Table 4 shows the same for hands. | Contact must be known. Image-based hand-face contact detection finds only 39-57% of contact vertices. | Strong, two independent datasets |
| 2 | **Gated repair from sharper frames.** Copy a handshape only when the frames on both sides agree. | KEEPSIGN Table 10: gated copying helps on real blur (-0.14/-0.18), ungated copying hurts (+0.41). | Gain in mm is small, and nothing is repaired when the blur lasts the whole handshape. Already published for signing. | Strong for the gate, moderate for the size |
| 3 | **Corpus-adapted denoiser and strict selection.** Learn from the whole corpus, then re-annotate. | CycleAdapt Table 1: a mocap-trained denoiser makes poses worse (98.7 to 114.2), the same network adapted to the target video makes them better (96.2). | Rare handshapes look like noise. No paper tests this on fingers. | Moderate, body only |
| 4 | **Failure probability from disagreement**, fitted on a small labelled set. | Object pose (2608.03516): AUROC 83.0 against 66.3 for raw confidence. Hands (2509.01242): correlation with error 0.57-0.60. | Estimators share training data, so they can agree and be wrong. No calibrated hand model was found. | Moderate, needs our own check |
| 5 | **Repeated signs as extra evidence**: shared motion plus an instance-specific part. | NeMo Table 4: 78.0 with instance terms, 134.9 without. iMoCap Table 2: 62.6 with one video, 50.3 with four. | Sign corpora show every instance from the front, so repetition cannot fix a shared depth error. | Promising, untested for hands |
| 6 | **Points first, mesh second**, with separate 2D and 3D evidence. | FAH Table 5: direct MANO regression 6.79, mesh fitted to predicted points 4.09. | Shown on egocentric hands. | Moderate, single-author preprint |
| 7 | **Peak-preserving smoothing.** | CADENCE Table 2 on How2Sign: a Gaussian filter keeps 49% of peak amplitude, the learned refiner 98%. | The reference there is itself pseudo-GT. | Moderate |
| 8 | **Learned hand prior for hidden fingers.** | DPoser-X Table 4: hidden joints 14.5 without a prior, 5.2 with it. | The clean result uses true 3D points as input. | Moderate, weights are local |

**Three things the evidence argues against**
1. Per-frame SMPLify-style fitting to 2D points as the final step. It worsened good initial estimates in five papers: EFT Table 5, ProHMR Table 3, ScoreHMR Table 2, BioTUCH Table 2, and Goliath-SC Table 4 (hands). The exception is a fit that holds depth near the initial estimate: KEEPSIGN's body error rises from 34.8 to 46.7 when its depth term is removed (Table 12).
2. SMPL-X regressors as the hand source. SMPLest-X was acceptable in 0 of 15 hand occlusions and scored below MediaPipe on PHOENIX translation (2604.24609 Tables 2 and 4).
3. Reading spread, best-of-N samples or a small temporal jitter as confidence. None of these is a calibrated error estimate (section 4b).

**A point about ranking 1 and 5.** Ranking 1 adds information that the front view lacks, namely depth at the moment of touch. Ranking 5 only removes errors that differ between instances. They repair different faults and can be combined [inference].

## 2. Recommended stack and budget for 5.5M frames

Hours = 5.5M / fps. No speed was measured on the local RTX 5880 Ada: the GPU was busy and heavy jobs were not allowed. Every fps below comes from another GPU, so each figure is an estimate until the first run prints its own frames/s.

| Role | Choice | Published speed | Source | GPU time |
|---|---|---|---|---|
| 2D points, 133 | RTMW-x 384x288 (local) | GPU speed not found; RTMW-l at the same size: 17.7 GFLOPs, 48 ms on CPU | RTMW Tables 1 and 3 [full text] | not the bottleneck [inference] |
| Body and per-joint uncertainty | NLF-L (local) | 109 fps batched, 41 unbatched, RTX 3090 | NLF paper [full text] | 14 h |
| Hands, main | WiLoR (local) | 20 images/s, RTX A6000; 4.7 fps end-to-end unbatched, RTX 4070 Ti SUPER | Hand4Whole++ Table S3; FAH Table 1 [full text] | 3.2 days at 20/s, 13.5 days at 4.7/s |
| Hands, second opinion | FAH-L (not local) | 65 fps; 49 fps with part and contact heads, RTX 4070 Ti SUPER | FAH Table 1 and Sec. 4 [full text] | 24 h; 31 h with contact |
| Audit of flagged frames | SAM 3D Body (not local, gated) | 0.49 s per person, A100 | UniBody Table III [full text] | 7.5 h for 1% of frames |

- **Total: about 5-6 days** with WiLoR once per image at the published 20/s, plus FAH-L with contact, NLF-L and the 1% audit. Several crops per hand multiply the WiLoR line unless batching recovers the time. The WiLoR batched speed is the number to measure first.
- **The fit is the hidden cost.** KEEPSIGN's two fitting steps take 0.51 s per frame on an A100 (Table 14), which is 32 days for this corpus. That figure includes fixed costs per clip, so batching many clips should cut it. Its full pipeline at 6.13 s per frame would take 390 days.
- **Alternatives for the body.** FAB-L is faster (39 fps against 10.8 for NLF-L in the same unbatched test, FAB Table 1) and similar in accuracy, but it has no uncertainty output and is limited to research use. CADENCE gives body and hands at 71.5 fps in batches on an A100 (21 h), but fails on out-of-domain hands (ARCTIC hand PA 32).
- **Wrist.** Do not paste the hand model's wrist into the body. That raised full-body error from 84.8 to 90.7 and hand error from 52.3 to 100.6 (Hand4Whole++ Table 2). Solve elbow and forearm so that the arm reaches the hand.
- **Disk.** 87 GB were free (98% full). Rotations and 133 points in half precision need about 6 GB. Storing vertices would need about 345 GB, so do not store them [inference, arithmetic].

**Order of work [inference]:** (1) run the 2D points, NLF-L and WiLoR on validation and log the real speed; (2) test whether disagreement predicts error on SGNify; (3) only then decide whether a second hand network is worth downloading.

## 3. Checkpoints that really exist on this machine

Checked with `find` on 27 Dec 2026. File presence only; none was loaded.

| Present | Path under `/home/haipd/` |
|---|---|
| WiLoR, 2.6 GB, and its detector | `DexAvatar/WiLoR/pretrained_models/{wilor_final.ckpt,detector.pt}` |
| HaMeR, 2.7 GB; ViTPose+ huge whole-body, 3.8 GB | `DexAvatar/hamer/_DATA/` |
| SMPLer-X H32, 7.9 GB | `DexAvatar/checkpoints/smpler_x_h32.pth.tar` |
| DPoser-X body, hand, face, whole body; also a body prior fine-tuned on signing | `DexAvatar/DPoser-X/pretrained_models/`; `DexAvatar/DPoser-X/checkpoints/dposer/sign/sign_body_ft/` |
| Sapiens v1 1B: pose with 17, 133 and 308 points, and normals | `DexAvatar/sapiens/sapiens_lite_host/torchscript/` |
| Sapiens2 0.4B **segmentation and pointmap only** | `DexAvatar/sapiens2_host/` |
| NLF-L, two versions, about 0.5 GB each | `nlf_data/models/nlf_l_multi*.torchscript` |
| RTMW x-l at 384x288 and 256x192, l-m at 256x192; YOLOX | `.cache/rtmlib/hub/checkpoints/` |
| DWPose; AiOS; OSX-L; PyMAF-X; FrankMocap; MediaPipe hand model; RIFE | various folders |

**No weights found:** SMPLest-X and ScoreHMR (code only), Sapiens2 pose, Hand4Whole++, GVHMR, SAM 3D Body, FAH, FAB, HandFlow, OmniHands, CADENCE.
An earlier local report (`DexAvatar/docs/Experiments/Full_57Signs_Official_Benchmark_DexAvatar_SMPLerX_vs_SMPLestX_vs_Fused.md`) shows SMPLest-X was run before, so its weights were probably deleted [inference]. There, inside the DexAvatar fit on SGNify, its upper body was worse than SMPLer-X (36.6 against 26.2) and its hands were about equal.

**Licences** (GitHub and Hugging Face metadata; custom licence texts were not read):
- Permissive code: NLF, HaMeR, Dyn-HaMR, ScoreHMR, DPoser, Hand4Whole++, Fast SAM 3D Body and HandFlow are MIT. FAH, FAB and mmpose are Apache-2.0.
- Weights with separate terms: FAH ("other"), FAB (research only), SAM 3D Body (own licence, manual approval).
- Custom licence, read before release: WiLoR, Hamba, HaWoR, SMPLer-X, SMPLest-X, AiOS, Multi-HMR 1 and 2, PromptHMR, GVHMR, Sapiens 1 and 2, CADENCE, POCO.
- No licence file found: HaPTIC, OmniHands, WiLoR-mini, NeMo.
- Pseudo-GT inherits these terms, and those of MANO and SMPL-X. Check them before publishing poses.

## 4. Entries

Each entry gives: problem -> mechanism -> evidence -> assumption that may fail -> cheap test.

### 4a. Estimators

**Hand specialists on a common benchmark.** FreiHAND is PA-MPJPE / PA-MPVPE. HOT3D and speed come from FAH Table 1 (one GPU, unbatched, end to end).

| Model | FreiHAND | HOT3D PA | fps | Uncertainty or hypotheses |
|---|---|---|---|---|
| WiLoR (2409.12259) | 5.5 / 5.1 | 6.72 | 4.7 | none |
| HaMeR (2312.05251) | 6.0 / 5.7 | 9.46 | 4.6 | none |
| Hamba (2407.09646) | 5.8 / 5.5 | 9.28 | 5.0 | none |
| MaskHand (2412.13393) | 5.5 / 5.4 | - | 8 (0.12 s, A5000, Table 5) | samples; token confidence |
| SAM 3D Body, hand part (2602.15989) | 5.5 / 6.2 | 8.30 | 10 | none; accepts prompts |
| HaWoR (2501.02973) | - | 5.89 | 11 | none |
| FAH-L (2611.07711) | - | 4.31 | 65 | visibility and contact probability, no pose uncertainty |
| MediaPipe | - | 19.61 | - | detection score |

All rows [full text]. FreiHAND no longer separates these models: joint error is 5.5-6.0 for all five, and SAM 3D Body did not train on it. FAH's large lead is on egocentric object handling, close to its training data. On the EgoStandard test FAH-L and WiLoR are nearly equal (7.10 against 7.26).

**Whole-body models on one table** (UniBody 2612.24195, Table III, A100) [full text]

| Model | ms per person | EHF hands | Panoptic hands PA | COCO-WholeBody hand error % |
|---|---|---|---|---|
| UniBody | 58 | 10.7 | 8.5 | 29.3 |
| SAM 3D Body | 490 | 8.1 | 6.2 | 30.0 |
| Fast SAM 3D Body | 106 | 10.9 | 8.3 | 31.9 |
| AiOS | 337 | 12.7 | 15.6 | 37.9 |
| SMPLer-X-H | 29 | 13.8 | 14.1 | 59.7 |
| OSX-L | 51 | 16.2 | 15.4 | 64.4 |
| Multi-HMR 2 | 51 | - | 13.9 | 54.1 |

- SMPL-X regressors have about twice the 2D hand error of the crop-based models. No code release for UniBody was found.

**Body and motion models without useful hands**, from FAB Table 1 (one GPU, 3DPW PA / RICH PA / fps) [full text]: FAB-L 32.7 / 27.8 / 39; NLF-L 35.7 / 28.1 / 11; PromptHMR 37.1 / 37.1 / 7.9; GVHMR 38.4 / 38.0 / 9.2; SAM 3D Body 33.7 / 31.3 / 8.5.

**Temporal hand models** [full text]

| Model | What time adds | Cost | Doubt |
|---|---|---|---|
| Dyn-HaMR | InterHand 30 fps: 9.84 to 7.94, acceleration error 5.13 to 2.76 (Table 1) | about 4 min optimisation per clip (Table 11) | HandFlow Fig. 6 shows it over-smoothing fast gestures |
| HandFlow | DexYCB at 75-100% occlusion: 4.85 against 5.68 for WiLoR (Table 1) | 3.2 s per 150 frames, H100, features extra | cannot tell that a hand has left the image |
| HaWoR | same split: 5.07 (Table 1) | 40 ms per frame | needs good detections |
| HaPTIC | better trajectory, PA unchanged (0.53-0.55 cm, Table 4) | - | improves place, not fingers |
| OmniHands | two hands, relations between them | 16 fps | licence missing |
| ViDiHand | video-diffusion features | 5.5 fps on four A100s | far too slow here |

**2D detectors tested on signing or gestures** [full text]
- VERA-Hand (2610.32517, 10,690 verified hands, 13 people, Tables 3 and 6). No model wins everywhere:
  - WiLoR finds hands best (F1 0.978) and rarely swaps sides (0.11%), but its projected points are poor (PCK 0.47).
  - RTMW has the best joint score (0.477). It falls from 0.57 on sharp hands to 0.39 on blurred ones.
  - MediaPipe hands swaps left and right in 4.4% of cases.
  - Sapiens2-1B puts predictions of both hands on the same hand in 85% of frames in its default setup.
- 2604.24609 (PHOENIX, three runs, Table 2): BLEU-4 about 11.7 SDPose, 11.5 Sapiens, 10.9 MMPose, 10.3 MediaPipe, 9.7 SMPLest-X. Occlusion was judged by eye on 15 signs only. The smoothest poses were not the best ones.
- **Use:** WiLoR for detection, side and 3D; RTMW for 2D position. Sapiens v1 1B is local and strong under occlusion, but slow (3.3 fps on a V100), so keep it for audits.

**Points first, mesh second (FAH, Sec. 4.4, Tables 5 and 8)** [full text]
- Problem: MANO regression spreads one bad joint over the whole finger. Mechanism: predict 2D points, 3D surface points and visibility, then fit the mesh.
- Evidence: PA-MPVPE 6.79 to 4.09. Direct 2D points beat projected mesh points (PCK@0.05 0.83 against 0.77).
- May fail: egocentric training data; crossed or tiny hands are listed as hard.
- Test: on SGNify, compare WiLoR's mesh with the same mesh refined against RTMW finger points while limiting the change in depth.

### 4b. Uncertainty: what has been shown to be calibrated

"Ranks errors" means frames with high uncertainty tend to be worse. "Calibrated" means a stated 90% region contains the truth about 90% of the time. Weights in a fit need the first; dropping frames at a stated risk needs the second.

| Work | Test made | Result | Verdict |
|---|---|---|---|
| 2210.11179 (miscalibration, cGNF) | Expected calibration error (ECE), body | 0.42 when trained for best-of-N, 0.07-0.08 with likelihood | **Best-of-N training causes overconfidence** |
| Platypose 2403.06164 | ECE, Human3.6M | 0.03-0.09 with one view; 0.29-0.35 with four views (Table 3) | **Fusing views broke calibration** |
| CUPS 2412.10431 | Conformal coverage, target 90% | 81-85% plain; 86-89% weighted (Table 3) | Falls short when data shift |
| CHAMP 2407.06141 (key part) | Conformal coverage, target 90% | about 90% +-5 on Human3.6M (Fig. 12) | Calibrated in domain only |
| NLF 2407.07532 | Correlation with error, 3DPW | 0.54 joints, 0.40 vertices (Table 9) | Ranks |
| POCO 2308.12965 | Correlation with error | 0.52, against 0.31 for a Gaussian (Table 3) | Ranks |
| 2509.01242, hands on HaMeR | Correlation; error-rejection curve | 0.57 FreiHAND, 0.60 HO3D; 42.2 against 54.6 for a diagonal model (Table 2) | Ranks; weights not checked |
| 2311.17105 | 2D keypoint confidence | Heatmap maximum is miscalibrated; relearned confidence raises AP | 2D scores need refitting |
| ProHMR, MEGA, GenHMR, MaskHand, ScoreHMR, DPoser-X | Accuracy of best or guided samples | No calibration test found in the text | **Not shown** |

All [full text]. No calibrated 3D **hand** estimator was found.

**Failure classifier from self-consistency (2608.03516)** [full text]
- Problem: a network's confidence does not say whether this frame is wrong. Mechanism: logistic regression on geometric disagreement features, trained on a small labelled set.
- Evidence: AUROC 83.0 for errors over 5 degrees and 90.5 over 10, against 66.3 and 79.6 for raw confidence and 71.2 and 81.9 for conformal keypoints. This is object pose, not hands.
- May fail: crops of one hand through one network share its bias, so their spread misses confident errors. HaMeR and WiLoR share design and data, so they are only partly independent [inference]. SGNify has one signer and little blur, which breaks the exchangeability that conformal methods need.
- Test: on SGNify, original and with synthetic blur, use as inputs the crop spread, WiLoR against HaMeR, projected WiLoR against RTMW points, NLF wrist uncertainty, and the blur score. Report the error left after dropping 10, 20 and 30% of frames, and coverage per blur level. **Stop if the features do not beat the blur score alone.**

**Uncertainty-weighted fitting (NLF Table 11)** [full text]: weights of about sigma^-1.5 gave only modest gains. Expect the benefit from rejecting frames, not from fine weighting.

**Hypotheses plus guidance**
- ScoreHMR (Table 2): from the HMR 2.0 estimate, SMPLify worsens 54.3 to 60.1, diffusion guidance improves it to 51.1. Body only; no local weights.
- DPoser-X (Table 8, ARCTIC): SMPLer-X hands 11.2 to 7.3 with the prior, 10.3 without. These runs used **true 2D points**, so expect less from detected points. The authors warn that strong prior weights give plausible but unrelated poses (Fig. S-1).
- MaskHand (Table 4): when 80-90% of the hand is masked, PCK@0.05 on occluded joints falls from 29.4 to about 10. Sampling does not recover fingers that are not visible.
- GenHMR refinement on 2D points improves 3DPW MPJPE from 68.1 to 54.7 but takes 0.64 s per image.

### 4c. Pseudo-labels for a whole corpus

| Work | Lesson | Evidence |
|---|---|---|
| EFT 2004.03686 | Adapt the network per sample instead of adding a pose prior | Table 5: SMPLify with prior 51.6 to 60.2, EFT 51.6 to 50.4 |
| NeuralAnnot 2011.11232 | A network trained on the whole set beats per-sample fits | Tables 6-7: hands AUC 0.755 to 0.786; body 72.1 (EFT) to 65.1 |
| HSMR 2503.21751 | Periodic refitting of labels during training helps a little | Table 5: 3DPW MPJPE 81.1 to 76.7 |
| CameraHMR 2411.08128 | Alternate training and refitting; drop crops with high residual (2.8M of 4M kept, 3.2M after a second round); use a real camera model | Table 3: fixed to predicted focal length 138.7 to 72.9 on strong perspective, but only 64.8 to 64.4 on RICH |
| POCO 2308.12965 | Add only labels with low uncertainty | PVE 101.1 to 99.7; looser thresholds erase the gain |
| UniBody 2612.24195 | Distil a slow teacher without labels | about 14 GPU-hours |
| Motion-X++ 2501.05098 | Score-guided smoothing window plus manual checks | mechanism only, numbers not extracted |
| SMPLer-X 2309.17448, SMPLest-X 2501.09782 | More varied data helps more than a larger model; a separate hand decoder cuts hand error 13-15% (SMPLest-X Table 5) | still weak on signing hands, see 4a |

All [full text].

**Self-training with a denoiser learned on the corpus (CycleAdapt 2308.06554)** [full text]
- Problem: 2D evidence leaves depth free, and mocap priors have the wrong motion statistics. Mechanism: a masked motion denoiser is trained on the network's own noisy output and then supervises the network, in turns.
- Evidence: Table 1, quoted in the ranking. Table 2: 2D loss only 125.5; with denoiser targets 96.9; with both adapted in turns 87.7.
- May fail: the denoiser learns whatever is frequent. A systematic error, such as half-closed fingers under blur, is frequent, so it is reinforced. This is confirmation bias. It would show as fewer rare handshapes and lower between-sign variance while jitter improves [inference].
- Guards [inference]: train only on frames that pass 4b; never let a frame supervise itself; keep a fixed anchor to the image estimate; run at most two rounds; after each round track the handshape histogram on sharp frames.
- Test: blur sharp frames synthetically, restore them, and score against the sharp estimate. Split by frequent and rare handshapes. **Stop if rare handshapes get worse.**

No paper was found that measures collapse of rare hand poses under self-training.

### 4d. Repeated performances as extra views

**Precedent**

| Work | Who and what repeats | Evidence | What it warns about |
|---|---|---|---|
| NeMo 2212.13660 | Different people, same sports action, different views | Dynamic range 120.5 to 95.5; full model 78.0; without instance terms 134.9; without initial 3D 125.2 (Table 4) | 2D error can look good while 3D is wrong (PCK 98.4 at 125.2) |
| iMoCap 2008.07931 | Same person across videos, low-rank tie | PA 62.6, 59.4, 53.8, 50.3 for 1-4 videos (Table 2); alternating alignment and reconstruction 54.1 to 50.3 (Table 3) | One hard shared motion fits the images worse (Fig. 7) |
| Structure from Recurrent Motion 1804.06510 | One subject returns to the same pose | Works on frames that recur strongly | Needs a change of viewpoint |
| ProHMR 2108.11944 | Same instant, several cameras | Rotation averaging alone: PA 43.7 to 35.2, learned fusion 34.5; MPJPE only 65.1 to 64.8 (Table 4) | Averaging fixes articulation, not global orientation |
| RAC 2305.06351 | Many individuals of one category | Separates between-instance shape from within-instance motion; without regularisation, shapes look right from the input view only | Regularisation is needed, but on the right factor |

All [full text]. For signing, **no work was found that fuses the 3D poses of repeated signs from different signers**. Note A reaches the same conclusion with separate queries.

**What repetition can and cannot give [inference]**
- Let one observation be: sign mean + signer and context difference + shared estimator bias + independent noise.
- Repetition shrinks only the independent noise: blur at different moments, missed detections, jitter.
- It cannot shrink the bias of one estimator on one front view. The published gains rely partly on view changes, which these corpora lack.
- The right amount of pull towards the sign mean is noise variance / (noise variance + between-instance variance), per joint group and phase. Sharp frames should barely move.
- Averaging also makes the result look more certain than it is, as in Platypose.

**When it over-regularises**
- NeMo without instance terms: 73% more error.
- KEEPSIGN without its gate: worse on real signing, even when copying only from frames within 0.25 s of the target.
- Expected causes in signing: variants under one gloss, coarticulation, one- against two-handed forms, left-handed signers, inflected movement [inference].

**Building blocks**
- Robust rotation mean: elementwise median start, then Weiszfeld with outlier rejection (2004.00732). The paper reports accuracy equal to the prior art and 2-4 times the speed [full text].
- Non-rigid factorisation (2207.06262, 2405.04309): recent versions add rotation priors and smooth alignment. They need camera motion and clean 2D tracks, so direct use is unlikely to work here [inference].
- Retrieval-augmented reconstruction: no relevant paper found.

**Cheap test**
1. Use mocap with repeated signs. MySign has 1,000 glosses by 5 Deaf signers (see note A). Hide or noise the hands with the error pattern measured on SGNify.
2. Compare: own frames only; neighbour repair; mean of other signers; gated pull with instance terms; the same with a **wrong** sign as control.
3. Report error on damaged frames, change on undamaged frames, and distance between signers before and after.
4. **Stop if** the gated pull does not beat neighbour repair on long blur, or if signers become more alike than they are in the mocap.

### 4e. Contact and place of articulation

**Why 2D fitting is not enough** [full text]

| Source | Initial | + 2D fitting | + contact |
|---|---|---|---|
| BioTUCH 2512.04862 Table 2, Multi-HMR, arm PA-V2V | 57.5 | 77.4 | 50.2 |
| Same, AiOS | 72.2 | 86.6 | 62.8 |
| Goliath-SC 2509.23393 Table 4, hands, fine-tuned SMPLer-X | 56.7 | 65.7 | 54.6 (63.6 without body shape) |
| Decaf 2309.16670 Table 2, hand and face PVE | - | 17.4 (touch term removed) | 11.9 |

- BioTUCH measures contact with a skin sensor, so it is an upper bound for methods that must guess contact. Contact detection rate rises from 41% to 78%.
- Goliath-SC shows that contact depends on **body shape**. Removing shape from the prior costs 9 mm on hands. Hand-to-hand contact is still listed as hard.
- TUCH (2104.03176 Table 4): on contact poses 59.1 to 54.1, on poses without contact 61.7 to 58.6.
- BUDDI (2306.09337 Table 3): a contact prior between two people, 96 to 68 on joint alignment. Mechanism relevant, data not.

**Detecting contact from the image is the weak link.** Decaf finds 49% of face contact vertices and 39% on the hand, at 0.69 and 0.62 precision. DICE (2406.17988 Table 2) reaches 57% and 45%, at 20 fps. Both were trained on eight subjects or a few hundred web images. FAH's contact head was trained on objects only.

- Transfer: act only on confident contact. Evidence can be 2D overlap, a stop in hand speed, and agreement across repetitions of the sign. Move elbow and shoulder, not the fingers. Pull along depth and keep the image position fixed.
- May fail: a hand **in front of** the face looks the same as a hand touching it. Many signs are made near the face without touching it. False contact changes the sign.
- Test: SGNify mocap gives true contact. Measure precision and recall of the rule first. **Add the term only if precision exceeds about 0.8** [inference, chosen threshold].

**Moving to another body shape** [full text]

| Work | Result | Limit |
|---|---|---|
| Villegas 2109.07431 | Contact distance 3.87 against 5.26 for the best earlier method; 80% of users prefer it (Tables 1-2) | no released code found by ReConForM's authors |
| MeshRet 2410.20986 | Contact error 0.77 against 1.70 for copying rotations; real human bodies 0.28 against 0.39 (Table 1) | needs clean contact in the input |
| ReConForM 2502.21207 | 41 key points, 67 fps on a laptop RTX 3060; lower jerk than the source | evaluated on characters, few finger contacts |
| 2605.19355 | Contact precision / recall 0.42 / 0.35, against 0.30 / 0.28 for MeshRet (Table 1) | even the best loses most contacts |

- Copying joint rotations to one standard body is the weak baseline here, although human bodies differ less than cartoon characters do.
- For signing, store the hand's position relative to face and torso landmarks, and solve the arm on the target body so that it is kept.
- Test: replay SGNify mocap on the standard body with copied rotations. Count contacts lost and fingertip shift relative to the face. **If the median shift is under 1 cm, skip this** [inference, chosen threshold].

### 4f. Blur, low resolution and 25 fps

**What the evidence says is lost** [full text]
- **Blur breaks models trained on sharp hands.** BlurHandNet (2303.15417) Table 1: 15.3 on sharp images, 24.6 on blurred. Trained on blur: 16.1 on sharp images, 16.8 on blurred.
- **Deblurring first does not help.** Table 2: 17.3 with deblurring, 16.8 without, when both are trained on matching data.
- **One blurred image does not show the direction of motion.** The start and end poses can be swapped, so the paper uses an order-free loss. Neighbouring frames are needed to settle it.
- **Small hands are mostly prior.** REACH (2605.22231) Table III, all models fine-tuned on that data: at about 20 px HaMeR scores 16.2, while Body2Hands, which never sees the fingers, scores 17.5. So at 20 px the image adds about 1 mm [inference from the table].
- **Fingers under strong blur keep good detection but lose position** (VERA-Hand Table 6). A box or a high detection score is not evidence that the handshape was seen.
- **Halving the frame rate costs little on the body**: 40.2 to 42.1, and 45.0 at one third (CADENCE Table 15). No such test was found for fingers.

**Measured blur in the corpora** (KEEPSIGN Table 5): 61% of hand crops exceed its blur threshold on PHOENIX, 32% on CSL-Daily and 6.3% on SGNify. The only mocap benchmark is therefore far too sharp to validate a blur repair.

**What 25 fps, low-resolution video can and cannot tell [inference]**

| Usually recoverable | Usually not recoverable from the frame alone |
|---|---|
| Wrist path in the image; palm direction on slow frames | Finger pose during fast movement; the exact moment a handshape changes |
| Handshape held before and after a movement | Fingertip contact; thumb position in a closed fist |
| Which hand is active; coarse open or closed state | Depth of the hand along the camera axis |
| | Fast finger trills, whose rate approaches the 12.5 Hz limit of 25 fps |

The right column should be stored as **uncertain**, not filled in silently. Otherwise a generator learns the prior of the estimator.

**Gated neighbour repair (KEEPSIGN Sec. 3.5, Tables 10, 12, 13)** [full text]
- Uses frames within +-6, a blur score, agreement within 20 degrees per finger and 30 at the wrist, and keeps at least 20% of the original estimate.
- On synthetically blurred SGNify: -1.34 / -1.65. On real blur (TriViS): -0.14 / -0.18. The translation gains are in note A.
- Its lower overall error under blur against SOKE and DexAvatar compares whole pipelines. It must not be credited to this step alone.
- Test: reproduce Table 10 with and without the gate before adding anything new. This is the baseline that repeated-sign evidence has to beat.

**Smoothing**
- CADENCE (2611.26783) Table 2, sign video. Peak recall / peak amplitude, where 1 is ideal: Gaussian 0.62 / 0.49, Savitzky-Golay 0.83 / 0.76, One-Euro 0.83 / 0.66, learned refiner 0.90 / 0.98, no filter 0.93 / 1.18 [full text].
- KEEPSIGN Table 12: a 21-frame Savitzky-Golay window raises right-hand error from 14.3 to 15.3. The 9-frame window makes no measurable difference [full text].
- Use a short window, choose it per joint, and always report peak amplitude next to jitter.

**Face behind the hand:** Seeing Through Hands (2612.29860) Tables 1-2 reduces the smoothness error on occluded frames from 8.6 to 4.5 on PHOENIX, at 35-105 fps. Landmark references are detector output, not true 3D [full text]. No released weights were checked.

## 5. Main risks and disagreements between sources

1. **No benchmark covers our case.** SGNify is sharp, isolated and has one signer. TriViS references come from estimators. A repair can look useless in mm and still help translation, as KEEPSIGN shows, or the reverse.
2. **Correlated errors.** WiLoR, HaMeR, FAH and many datasets share MANO labels, architectures or teachers. Agreement between them is weaker evidence than it seems.
3. **Prior in place of evidence.** Diffusion priors, sign means and denoisers all give clean poses. Always report results separately for observed and filled-in frames.
4. **Very recent sources.** FAH, FAB, UniBody, CADENCE and KEEPSIGN are Nov-Dec 2026 preprints. FAH and FAB have one author, and their speeds were measured by that author. No independent replication was found.
5. **Accuracy rankings change with the test.** FAH-L leads clearly on HOT3D but only ties on EgoStandard and COCO. Choose the hand model on signing clips, not on published tables.
6. **Speed figures are not comparable across rows.** They mix batch sizes, precision and detector cost. For WiLoR alone the sources range from 4.7 to 20 images per second.

## 6. Search log (27-28 Dec 2026)

**Method.** arXiv API on titles and abstracts, then full text from arXiv HTML or PDF; web search for prior art; GitHub and Hugging Face metadata for licences. No project or user information was used in any query. About 80 papers were downloaded and searched for methods and tables.

**arXiv queries (shortened)**
- Estimators: SAM 3D Body; Sapiens2; Multi-HMR 2; hand mesh recovery; whole-body SMPL-X mesh recovery; 3D hand in the wild; 4D hand; WiLoR with sign language.
- Uncertainty: conformal or calibrated pose; multi-hypothesis hand; aleatoric hand uncertainty.
- Pseudo-labels: pseudo-ground truth human mesh; pseudo-labels with mesh recovery; self-training with 3D human pose or 3D hand; confirmation bias with pose; model collapse with motion; test-time adaptation with human mesh.
- Repetition: non-rigid structure from motion with repetition; multiple videos of 3D human motion; repeated motion in video; cross-subject 3D pose; rotation averaging; DTW barycentre; mocap low-rank denoising; retrieval-augmented 3D pose; handshape in 3D.
- Contact: self-contact retargeting; self-contact with hand; hand-face interaction; sign language with 3D contact.
- Blur and resolution: hand pose with motion blur; sign language motion blur; low-resolution hand pose.

**Web queries (shortened):** same action by different people as multi-view evidence; NRSfM over multiple instances; NeMo follow-ups; Fast SAM 3D Body speed; miscalibration of multi-hypothesis pose; repeated signs or lexicon consistency in 3D sign reconstruction.

**Searches with no relevant hit**
- Retrieval-augmented mesh recovery.
- Fusion of repeated signs across signers in 3D.
- Calibration of a 3D hand estimator.
- Collapse of rare hand poses under self-training.
- Effect of frame rate on finger accuracy.
- Batched WiLoR or GPU RTMW throughput.

**Named in the brief but thinly covered**
- HuManiFlow, CHAMP, DiffAnchor, UST-Hand, DanceHMR and MetricHand were downloaded and only skimmed.
- For AiOS, PromptHMR, GVHMR and Multi-HMR 2, the numbers come from other papers' comparison tables.
- Test-time augmentation spread was not found evaluated as hand uncertainty, so the test in 4b is needed.
- Venues outside arXiv, and work before 2020 on repeated-action reconstruction, were not searched systematically.
