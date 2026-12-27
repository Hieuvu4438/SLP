# A. How 3D pose pseudo-ground-truth is built for signing, and what each pipeline leaves broken

Literature note, 27 Dec 2026. It covers the fitting side only and complements `../slp_pseudo_gt_literature_review.md`.

Evidence tags:
- [full text]: read in the paper. "key parts" means only the relevant sections were read.
- [code]: read in released code, data files or a README.
- [abstract only]: abstract, project page or search snippet.
- [inference]: my reading, not stated by a source.

"Not found" always means "not found with the queries in section 5". It is not a priority claim.

Abbreviations: TR = TR-V2V, vertex error after translation alignment. PA = Procrustes-aligned vertex error. Both are in mm, listed as body / left hand / right hand. BT = back-translation. SGNify set = 57 isolated DGS signs, 1 signer, 2,872 frames.

## 1. Answers to the six questions

### Q1. Is per-frame or per-joint uncertainty, or an observability mask, released or used for training or evaluation of SLP?

**Released: yes, once. Used in training: near misses, all in 2D. Used in SLP evaluation: not found.**

- MV-Sign ships a per-hand, per-frame `wilor_hand_valid_mask` (T,2) in every NPZ, plus `synthetic_bridge_mask`, `source_padding_mask` and `source_frame_index` [code]. The paper does not use the mask in training or scoring [full text].
  - On 88 validation clips (11,918 frames) the hand is valid in 90.9% (left) and 94.8% (right) of frames. Invalid runs have median 4 frames, p90 10.5, max 44 [code, own count on the first shard only].
- HybridSign (2507.09105) feeds the frame-mean OpenPose confidence into causal attention. How2Sign test BLEU-4 goes 5.83 to 6.48 and DTW 5.50 to 3.89 (Table 5) [full text, key parts]. This is 2D, per frame, with no loss mask and no evaluation use.
- SignMimic (2609.14122) computes its pose-completion losses "only on masked and high-confidence joints" [full text, key parts]. This is 2D sign-video mimicking, not text-to-sign.
- Confidence used inside the fit and then dropped:
  - KEEPSIGN, DexAvatar, SeRV, BLANC, DexAnchor, SignAvatars, Spoken2Sign [full text]
  - PHOSA [full text, key parts]
- KEEPSIGN's downstream adapter for MSKA replaces the 2D confidence channel with depth (App. B.1.4) [full text]. The information is discarded exactly where a model could use it.
- The SignSparK release has no confidence, validity or shape field [code]. The SOKE loader reads poses and expression only [code].

### Q2. Are OTHER OCCURRENCES of the same sign used to repair a badly observed hand?

**Not found.** Near misses, closest first:

| Work | Evidence used | What it is used for | Tag |
|---|---|---|---|
| SGNify (2304.10482) | High-confidence frames of the core of the SAME video; symmetry between the two hands | Repairs hand pose (handshape invariance) | [full text] |
| KEEPSIGN (2612.17011) | Sharper frames within +-6 frames of the SAME clip | Repairs blurred fingers and wrist | [full text] |
| MV-Sign (2611.07811) | The OTHER CAMERA of the same performance, +-1 frame | Repairs a missing or corrupted hand | [full text + code] |
| Skeletor (2104.11712) | Corpus-learned temporal prior: masks frames or joints and restores them | Corrects 3D skeletons; no notion of the same sign | [full text, key parts] |
| DexAvatar (2512.21054) | Learned priors: body from filtered pseudo-GT, hand from its own mocap | Regularises the fit; not sign-specific | [full text] |
| Text-driven hands (2508.15902) | Motion similarity to dictionary entries, k-medoids | Assigns variant LABELS and filters 1.8M to 1.3M clips; poses untouched | [full text] |
| Spoken2Sign (2401.04730) | A recogniser scores all instances of a gloss | SELECTS one instance for stitching; no fusion | [full text] |
| SOKE (2411.17799) | Lowest tokenizer reconstruction error per word | SELECTS one dictionary instance | [full text] |
| SignSynth (Stoll 2020) | Averages aligned poses per gloss | A mean sequence for synthesis, not repair | [abstract only] |

### Q3. Is contact or place of articulation checked when poses are replayed on one fixed body shape? Any contact-preserving retargeting for signing?

**The check: not found. Contact-preserving retargeting for signing: yes, for robots (DexAnchor).**

- Correction to the premise. SOKE does not replay on the zero-beta mean shape. It drops each frame's fitted `smplx_shape` and poses everybody with ONE hard-coded nonzero beta vector (-0.0728, 0.1795, -0.2761, ...) in `feats2joints` [code]. The question is unchanged: a fit made on shape A is replayed on shape B.
- DexAnchor (2612.18819, 11 Dec 2026) retargets SMPL-X signing to humanoids with relation-space anchors. On 400 DGS Corpus clips it reproduces 77% of source proximity events (<3 cm). OmniRetarget reaches 50%, joint-rotation transfer 7%, GMR 6% (Table II) [full text].
  - The 7% shows how badly copying rotations loses contact. A robot differs from the source far more than one human shape does from another, so the loss on a human shape must be measured [inference].
- 2607.17769 reduces hand and body collisions of generated CSL-Daily motion before robot IK: 8 of 9 sequences improve, median 21.66% [full text, key parts]. It removes penetration; it does not preserve contact.
- BackTranslation2.0 (2606.28673) scores contact location of PRODUCED signing with a classifier on SMPL-X re-optimised with depth cues [full text, key parts]. It does not test pseudo-GT under a shape change.
- SGNify has a self-contact term in the fit [full text]. SignSparK's re-optimised release claims "improved contact points" with no number [code].
- Generic characters: contact-aware retargeting exists (Villegas et al., ICCV 2021; ReConForM 2502.21207; 2605.19355) [abstract only]. A method claim therefore needs more than "contact-aware".

### Q4. Are signer identity, rest posture or camera tilt separated from content in the pseudo-GT itself?

**Not found as a full decomposition.** Partial:

- Shape only: one beta per signer (M3T) or shared over a clip (KEEPSIGN, SGNify, SignAvatars, Spoken2Sign, MV-Sign release) [full text; code for MV-Sign].
- Posture only: Spoken2Sign has an "upright" loss equalising neck and pelvis depth, and one global orientation per video [full text]. That is a fixed assumption, not an estimate of the signer's rest posture.
- Camera and view only: MV-Sign aligns side to front with one mean rotation. KEEPSIGN uses canonical shape and root for its downstream models only [full text].
- After the fit: Dai and Sako (sign-lang@LREC 2026, pp. 93-99) anonymise SignAvatars WLASL joints by diffusion. Identity accuracy drops 81.7% to 38.0% (Table 1; chance is about 4.5% for 22 signers) [full text, key parts]. The goal is privacy, on isolated signs.
- In the model, not the poses: SIGNTOK shapes its latent. In representations learned without text and in raw poses, the nearest neighbour is the same signer in 78-96% of cases, and the same sentence by someone else in at most 9% [full text]. Fauré et al. (2508.14574) use bone rotations plus a contrastive loss [full text, key parts].

### Q5. Is pseudo-GT chosen or tuned by linguistic information preserved?

**Yes, by back-translation, already in 2024. Cross-signer agreement as the criterion: not found.**

- **Spoken2Sign (ECCV 2024) is direct prior art** [full text]:
  - Table 2 compares 3D estimators by BT. PHOENIX dev BLEU-4: own fit 24.16, OSX 22.31, SMPLer-X 19.49, SMPLify-X 19.21, 2D HRNet 22.94.
  - Table 4 ablates the FITTING LOSSES by BT. Full 24.16; without the unseen-joint term 22.57; without upright 23.10; without smoothing 23.64.
  - Limits: scored on stitched dictionary signs re-projected to 2D, with one BT model per corpus. Not a sentence-level fit, and not a tuning loop [inference].
- **KEEPSIGN (Dec 2026) compares pose sources AND ablates its repairs by recognition and translation**, with up to four models retrained per pose source (Tables 3, 4, 7; Figs. 4, 7, 8). Hyperparameters are still tuned on geometry (Tables 11-13) [full text].
  - Hand repair, Uni-Sign test: PHOENIX WER -5.11 and BLEU-4 +3.56; CSL WER -12.48 and BLEU-4 +1.27 (Fig. 7, App. B.3.2).
  - Hand repair, CV-SLT on PHOENIX, three seeds: test BLEU-4 median +2.98 (range +0.52 to +8.23), but test WER unchanged (+0.23) (App. B.3.3).
  - Against released SOKE poses:
    - Better: CSL test WER with Uni-Sign 62.29 to 56.29; PHOENIX with CV-SLT 31.01 to 27.12 (Table 3).
    - Worse: CSL test BLEU-4 with MSKA 13.90 to 12.96 (Table 4).
- 2604.24609 ranks 2D estimators by translation on PHOENIX: Sapiens and SDPose about 11.5 BLEU, MediaPipe about 10, three runs. The smoothest poses are not the best for translation [full text, key parts].
- Skeletor reports +12% / +17% relative BLEU-4 (dev / test) after skeleton correction (Table 5) [full text, key parts].
- Human checks: SGNify (20 ASL-proficient raters), Neural Sign Actors (video 8.7, fits 8.1, generated 5.8, Fig. 7), MySign (86.3% expert recognition) [full text].
- A recogniser's gradient inside a 3D sign fit: not found.

### Q6. Failure modes admitted by authors and left unsolved

| Failure | Who admits it | Tag |
|---|---|---|
| Blur lasting a whole handshape: initial estimate is kept | KEEPSIGN C.5 | [full text] |
| Contact and touch imprecise from monocular depth; enforcing contact from sign attributes is "future research" | 2508.15902 sec. 4.4 | [full text] |
| Extremely unnatural body poses after global re-optimisation; released data lacks the anatomical constraints that would fix it | SignSparK, issue #5 | [code] |
| PHOENIX resolution too low for 3D; excluded from training | SignSparK README | [code] |
| Lips from one view; severe occlusion and blur; signing space compressed; fast fingerspelling | M3T | [full text] |
| Missing hand falls back to a noticeably weaker body-model hand, about 5% of frames | Tamaththul3D | [full text] |
| Side view adds noise when mistimed; the offset search hits its +-8 boundary in 40.40% of pairs (Table 15) | MV-Sign | [full text] |
| The SGNify mocap reference itself "often contains collapsed fingers and irregular knuckle spacing" | DexAvatar S6 | [full text] |
| Mean vertex error does not reflect meaning; a few wrong frames confuse signers | SGNify | [full text] |
| Gloves confuse handshapes (five/open-b, r/h/v), drift, and flip hand orientation | 3D-LEX | [full text] |
| Fine hand articulation still wrong | SOKE, BLANC | [full text] |
| Proximity events come from reconstructed motion, so they are not true physical contact | DexAnchor | [full text] |

## 2. Corrections to the existing review

Checked and correct: BLANC Table 6, SOKE Table S5, KEEPSIGN Tables 1 and 14, MV-Sign headline numbers, M3T loss weights, DexAvatar 30.13/13.53/13.08, LaCRoS, SIGNTOK [full text].

1. **The SGNify leaderboard mixes metrics.** Do not rank methods across papers.
   - SGNify prints its baselines as TR (Table 3). Neural Sign Actors, SOKE, BLANC and PHOSA say only "mean per vertex error" [full text].
   - MV-Sign lists the same OSX triplet (47.32/18.34/18.12) as TR in Table 12 and as PA in Table 14. Its own OSX re-run gives TR 45.38/34.39/30.54 [full text].
   - KEEPSIGN's OSX re-run gives TR 57.6/35.8/33.6 and PA 44.7/19.7/19.9. Its SOKE re-implementation has hands TR 21.2/15.8 and PA 11.5/11.2 [full text].
   - So SOKE's 10.55/8.94 hand errors are most likely part-aligned PA, printed beside TR rows [inference].
2. **MV-Sign's second view gives no measured accuracy gain** on rendered SGNify-MV. TR 32.80/14.95/17.88 (cross-view) against 32.77/14.94/17.86 (one view), Table 12; Table 14 shows the same [full text].
3. **SeRV does describe its fit** (App. A.1): AiOS body, WiLoR fingers, RTMPose arms, confidence-weighted [full text].
4. **KEEPSIGN's hand repair is small on real blur**: -1.34/-1.65 mm on blurred SGNify frames, only -0.14/-0.18 mm on TriViS real blur (Table 10). Yet the same repair improves translation on PHOENIX and CSL (Q5) [full text]. The corpora differ, so this only suggests that millimetres and linguistic content dissociate [inference].
5. **Spoken2Sign is missing from the review**, and it is the closest prior art for Q5.

## 3. Comparison tables

"n.d." = not described in the text read.

### 3a. Estimators, objective, body shape, wrist

| Pipeline | Body / hands / face | What is optimised, and terms | Shape | Wrist |
|---|---|---|---|---|
| SOKE | OSX / WiLoR / OSX | Upper body: L1 2D, first-difference smoothness, pose L2 | n.d. in fit; dropped, one fixed beta at replay [code] | WiLoR global orientation substituted, then fixed |
| Neural Sign Actors | OSX / OSX / OSX | Arms and hands: L1 2D, PCA mesh prior, first difference | Per frame from OSX | Part of arm fit |
| SignSparK, paper data | NLF / WiLoR / TEASER | None; Savitzky-Golay only | Not exported | n.d. |
| SignSparK, released data | same | All parameters, global; objective unpublished | Not exported | n.d. |
| M3T | NLF / WiLoR / Pixel3DMM | L2 2D (1.0), vertex acceleration (0.5), stay near init (0.01) | One per signer | n.d. |
| BLANC | SMPLer-X / WiLoR / SMPLer-X | Upper body and camera: robust 2D, first difference, pose L2 | Fixed from init | Computed by inverting the body chain, then fixed |
| MV-Sign | AiOS / WiLoR / AiOS | No 2D fit; rules, Slerp, wavelet smoothing | Released per clip [code] | AiOS wrist is the reference; >120 deg disagreement = corrupt |
| KEEPSIGN | GVHMR / WiLoR / TEASER + refiner | Shared shape and body corrections: robust 2D, prior 0.2, depth 50, shape 0.01 | Shared over clip | 30 deg consistency gate |
| DexAvatar | SMPLer-X / HaMeR / SMPLer-X | SMPLify-X with sign priors, interpenetration, biomechanics, temporal | In the fit; a mean-shape stage precedes the hands (KEEPSIGN Table 14) | In the fit |
| SGNify | SMPLify-X / same / SPECTRE | SMPLify-X, self-contact, symmetry, handshape invariance, zero velocity | Median over frames, fixed | In the fit |
| Spoken2Sign | SMPLify-X, HRNet 2D | 2D, priors, penetration, unseen joints to rest pose, upright, smooth | Shared per video | In the fit |
| SignAvatars | OSX + ACR/PARE | 2D, pose and shape priors, smooth, angle, bone and palm limits | Frozen after stage 3 | In the fit |
| 2508.15902 | SMPLer-X / HaMeR / none | 6 arm rotations to 3D joints, temporal, magnitude | n.d. | HaMeR orientation |
| SeRV | AiOS / WiLoR / n.d. | 2D, wrist, velocity and acceleration, regulariser, arm-torso collision | Stabilised over clip | Pulled to WiLoR |
| Tamaththul3D | SMPLer-X / WiLoR / SMPLer-X | Closed-form elbow and forearm, then shoulder only with VPoser | From body model | Swing-twist split |
| How2Sign-Synth3D | Dense landmarks, multi-view | SMPL-H multi-view fit with landmark uncertainty [abstract only] | n.d. | n.d. |
| LaCRoS | n.d., refers to M3T | n.d. | n.d. | Moved to the hand channel |

All rows are [full text] unless marked. The SignSparK rows are [full text + code].

### 3b. What happens to hard frames, and what is kept

| Pipeline | Hand not detected | Motion blur | Contact | Depth | Mask or confidence kept |
|---|---|---|---|---|---|
| SOKE | n.d. | n.d. | none | none | no |
| Neural Sign Actors | n.d. | n.d. | none | none | no |
| SignSparK | n.d. | n.d. | claimed, not measured | none | no [code] |
| M3T | n.d.; QC section promised, not found | admitted | none | none | no |
| BLANC | n.d. | n.d. | none | none | in-fit only |
| MV-Sign | Slerp between valid frames; copy at ends; AiOS if never seen | WiLoR jump >60 deg while AiOS <15 deg | none | second view | **yes, per hand** [code] |
| KEEPSIGN | Low score (b=0.5), so neighbours take over | Re-blur score, sharper neighbours | none in hands | depth-preservation term | not stated as released |
| DexAvatar | One-handed signs: weight 0 for the idle arm | prior | interpenetration | prior | in-fit only |
| SGNify | Handshape invariance and symmetry | same | **self-contact term** | contact | in-fit only |
| Spoken2Sign | Confidence <0.65: pulled to REST pose | n.d. | penetration | upright term | in-fit only |
| SignAvatars | Confidence-guided filter | n.d. | none | none | in-fit only |
| SeRV | confidence weight | n.d. | arm-torso collision | none | in-fit only |
| Tamaththul3D | SMPLer-X hand, about 5% of frames | n.d. | none | none | no |

### 3c. Validation, cost, availability

| Pipeline | Independent validation | Frame rate / temporal filter | Compute | Availability |
|---|---|---|---|---|
| SOKE | SGNify 46.73/10.55/8.94, alignment unstated | How2Sign loader resamples to 24 [code] | 2.39 s/frame (KEEPSIGN's re-implementation, Table 14) | Poses on Dropbox from the homepage; repo licence CC BY-NC-ND 4.0; fitting code not released (KEEPSIGN) |
| Neural Sign Actors | SGNify 46.42/16.17/15.23; human study | n.d. | n.d. | Pipeline not released (Tamaththul3D); How2Sign poses reused by SOKE |
| SignSparK | none against mocap | Savitzky-Golay | n.d. | **HF `LionelLow/SignSparK_data`, 14.16 GB, ungated**, non-commercial research; code Apache-2.0 |
| M3T | none against mocap found | acceleration term | Adam per clip, RTX 3090 | not found |
| BLANC | SGNify 46.48/9.17/9.83 (Table 6) | first difference | n.d. | planned, subject to licences |
| MV-Sign | Rendered SGNify-MV, 114 videos | 24 fps, coif3 wavelet on body | n.d. | **HF `mage0001/How2Sign-MV3D` 16.79 GB, 34,939 clips, CC BY-NC 4.0**; also ASLCitizen-3D 18.41 GB, 83,325 clips |
| KEEPSIGN | SGNify TR 34.7/15.7/14.3, PA 27.3/11.1/10.6; TriViS | Savitzky-Golay 9, order 2 | 6.13 s/frame, A100 | code, models and data promised, not found released |
| DexAvatar | SGNify TR 30.13/13.53/13.08; KEEPSIGN re-run 47.9/22.4/16.8 | previous-frame term | 28.1 s/frame (KEEPSIGN Table 14) | local copy used here; no corpus poses found |
| SGNify | Vicon, 54 cameras, 120 fps, personalised shape | 30 fps evaluation | 65.8 s/frame (KEEPSIGN Table 14) | benchmark public |
| Spoken2Sign | none against mocap; BT and 4 signers | previous-frame term | 300 L-BFGS epochs per frame | code and estimated PHOENIX/CSL 3D dictionaries linked [code] |
| SignAvatars | n.d. here | 24 fps | 5 stages x 400 iterations | by request form, non-commercial [code] |
| How2Sign-Synth3D | SGNify PA 20.37/10.63/8.83 (MV-Sign Table 14) | n.d. | n.d. | SMPL-H parameters on Google Drive, CC BY-NC 4.0; panoptic RGB "coming soon" [abstract only] |
| Tamaththul3D | SGNify PA 29.28/10.65/8.90 (Table 1) | derivative smoothing | 0.67 s/frame | Ishara-500 fits promised |

SIGNTOK trains on the SignSparK release, so its poses are the 14.16 GB download above [full text].

## 4. Entries: details that matter for a new pipeline

**SOKE (2411.17799, supp. A, eqs. S5-S7)** [full text]. Hands and wrist orientation are never corrected by image evidence after WiLoR; only the arms move to meet them. A wrong WiLoR orientation therefore becomes an arm error [inference]. How2Sign poses come from Neural Sign Actors, so the three corpora do not share one pipeline.

**Neural Sign Actors (2312.02702)** [full text]. Its human study is the only one found that rates the fits against the source video (8.1 against 8.7), so some loss of content was visible to 15 ASL-fluent raters. Hyperparameters are unspecified.

**SignSparK (2603.10446)** [full text + code + issues].
- Two datasets share the name: the paper's per-frame data and the later re-optimised release.
- Moving to the release changes the numbers. How2Sign keyframe-to-pose JPE improves from 1.68/2.80 to 1.09/1.64, but text-only body error worsens from 6.30 to 8.25.
- The BT models were retrained on the release, so their ceilings also moved.

**M3T (2603.23617 v2, App. B/C)** [full text]. The weight towards the initial estimate is only 0.01, so 2D keypoints and smoothness dominate. A constant face in SOKE parameters is documented (Fig. 2).

**BLANC (2610.24109, App. A)** [full text]. The global orientation, hands and wrists are frozen. Only shoulders, elbows, wrists and nose drive the fit.

**MV-Sign (2611.07811)** [full text + code].
- Corruption mask (App. A, eq. 7): hand missing, OR wrist disagreement >120 deg, OR (WiLoR >60 deg/frame AND AiOS <15 deg/frame); dilated by one frame.
- No-box rates: front 2.28% left and 0.67% right; side 8.41% and 23.06% (Table 15).
- Pruning removes 18.58% of frames in 60.36% of clips (Table 16). It is kinematic, not lexical. Any comparison with other How2Sign poses must map frames through `source_frame_index`.
- ASLCitizen-3D has sign labels with many signers per sign, the most direct public test bed found for Q2 [inference].

**KEEPSIGN (2612.17011)** [full text].
- Hand crops above the blur threshold: 61% PHOENIX, 32% CSL-Daily, 6.3% SGNify (Table 5). The only mocap benchmark therefore barely contains the main failure.
- Removing the depth term raises body TR from 34.75 to 46.69. A 21-frame smoothing window raises right-hand error from 14.34 to 15.34 (Table 12).
- Ungated copying from neighbours hurts continuous signing by 0.41 mm. This is a warning for any copying from more distant occurrences.
- Every SLR/SLT comparison retrains the evaluator on each pose source, so it measures information available to a learner, not legibility to a signer [inference].
- No sign production experiment.

**DexAvatar (2512.21054)** [full text]. The body prior is trained on filtered SignAvatars pseudo-GT, so errors of an older pipeline can be inherited [inference]. The hand prior is trained on the authors' own mocap. The published and re-run errors differ widely (30.13 against 47.9 body).

**SGNify (2304.10482)** [full text]. Handshape invariance and symmetry reduce hand error: left 20.30 to 17.72, right 18.78 to 17.29 (Table 4). This is the best evidence that linguistic structure repairs hands. It needs isolated signs and a sign class.

**Spoken2Sign (2401.04730)** [full text]. The unseen-joint term is the most valuable loss by BT (Table 4), but it replaces an unseen hand with a rest pose rather than an estimate. A shared dictionary with several instances per gloss is available.

**SignAvatars (2310.20436)** [full text]. Bone-length, palm and joint-angle terms, but no contact term. Used as training data by others (DexAvatar's prior, Dai and Sako).

**Text-driven hands (2508.15902)** [full text]. 61% of 2,525 checked samples match their description. A supplement ablation reportedly finds no gain from training on the cleaner 60% or 80% [abstract only]. If so, plain filtering of noisy poses is not enough.

**LaCRoS (2612.15280)** [full text]. Moving the wrist into the hand channel gives +2.35 BLEU-4 on CSL and +1.40 on PHOENIX. A constant mean pose has among the lowest body errors, so geometric error alone cannot rank pose sources.

**SeRV (2609.05742, App. A.1)** [full text]. Smooths the CORRECTIONS rather than the motion, which avoids damping fast signing [inference].

**PHOSA / MVSign (2609.29292)** [full text, key parts]. 16 cameras, 5 CSL signers, about 23,000 frames. HF `naaaaapi/MVSign`, gated.

**3D-LEX (2409.01901)** [full text]. 1,000 ASL and 1,000 NGT signs, one example each, gloves, CC BY 4.0, no SMPL-X. With a single example per sign it cannot measure variation.

**MySign (2611.11115)** [full text]. 1,000 glosses x 5 Deaf signers, OptiTrack 200 Hz and gloves; HF `mysigner/MySign`, CC BY-NC-SA 4.0.
- Motion is mapped bone to bone onto a canonical SMPL-X body with no contact check found. 21.04% of DIP frames hit joint limits (Table 2).
- Mocap supervision beats RGB fits: FID 45.6 against 49.3, accuracy .747 against .704 (Table 6).
- It has repeated signs across signers with real 3D, so it can test Q2 without estimator noise [inference].

**Seeing Through Hands (2612.29860)** [full text, key parts]. Per-frame face visibility guides a temporal transformer. The same idea for hands inside an SLP target was not found.

## 5. Search log (27 Dec 2026)

Read as full PDF text: the arXiv papers above unless tagged otherwise. How2Sign-Synth3D: project page only (the CVF site refused the PDF). Not read: SignSynth, Villegas, ReConForM, 2605.19355, 2103.08882 (sign retargeting to robots, position normalisation), Tze 2022 (cartoon anonymisation with a reference character's bone lengths).

Queries, shortened:
- Q1: "sign language pose estimation uncertainty confidence-aware hand pose missing hand detection"; "noisy pseudo-label 3D pose sign language generation confidence weighted loss"; "sign language production loss masking occluded or undetected hand frames ... valid mask"; "sign language 3D motion dataset SMPL-X annotation pipeline quality filtering hand visibility mask released"
- Q2: "same sign repeated across signers videos fuse 3D hand pose reconstruction multiple instances lexicon prior"; "multi-instance consistency same gloss different signers DTW barycenter"; "motion blur occluded hand sign language retrieve handshape from dictionary or other clips"; "handshape label guided 3D hand pose reconstruction ASL-LEX fine-tune HaMeR WiLoR"
- Q3: "sign language motion capture contact preserving retargeting SMPL-X self-contact ... place of articulation"; "hand-face contact sign language 3D reconstruction contact annotation"; "signing avatar motion retargeting different body proportions"; "body-referenced contact geometry sign language retargeting touch chin"; "SMPL-X self-contact lost when body shape changes ... different betas"
- Q4: "signer identity disentanglement pose sign language production normalize signer body shape rest posture camera"; "signer style normalization canonical signer retarget ... torso lean"; "diffusion 3D sign language motion anonymization"
- Q5: "sign language 3D pose recognition-guided OR translation-guided pose fitting"; "evaluating 3D sign language reconstruction quality location contact error phonological metric"; "sign language pose data quality filtering ... cross-signer agreement 3D"
- General: "3D sign language reconstruction SMPL-X hand pose pseudo ground truth 2026"; "sign language 3D hand reconstruction November/December 2026"; "PHOENIX-2014T low resolution blurry hands super-resolution deblur"; "sign language motion capture dataset 2026"; "How2Sign-Synth3D ..."; "SignGPT Visual Language Toolkit"

Gaps in this search: non-English venues, theses, and character-animation work on signing avatars before 2020 were not covered. Contact in classical avatar systems (HamNoSys/SiGML) may hold prior art for Q3.
