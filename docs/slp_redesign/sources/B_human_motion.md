# Branch B: human motion generation, 2023 to December 2026 — representation, generator, training, hands

Question of this branch: what does the general motion-generation literature say about the best architecture for
SMPL-X upper body + both hands + face (133-D per frame, 40-400 frames, 7k-31k training clips)? Written 2026-12-23.

**Where to look first:** section 7 = table "choice -> evidence -> recommendation"; section 8 = answers to the six
questions, contradictions, and the decoder I would build; section 9 = search log and what was not read or verified.

Conventions
- "Read" = I read the paper text myself (PyMuPDF extraction, saved in `outputs/literature/B/<id>/`). "Abstract only" is marked.
- Numbers are given with their table or section. "Inference" marks my own reasoning, not a claim of the paper.
- **Scores from different evaluators cannot be compared.** HumanML3D has at least two incompatible ones: the original
  263-D evaluator (written `263`) and the MARDM 67-D evaluator (`67`). BEAT2 FGD appears on at least three scales
  (about 5 = x10 convention, about 0.4 = raw, and GENEA-style). Compare only inside one table.
- FID/FGD lower is better, R@1 (text retrieval) higher is better. MModality/Div = diversity.

**Tag on every finding: does it still hold when the condition is already aligned to time?** Our pilots point to
"text -> sign plan (gloss order + duration) -> time-aligned motion decoder on SMPL-X pose".
- `[T+]` measured with a time-aligned condition (speech, body motion), or independent of the condition. Carries over directly.
- `[T~]` measured with one caption per clip; the mechanism should carry over, the size of the gain may not.
- `[T-]` mostly solves the text-to-timing or text-matching problem that the sign plan already solves. Little use for the decoder.

Co-speech gesture is the closest published relative of a time-aligned sign decoder: frame-aligned condition, SMPL-X with
30 finger joints and face, 27-60 h of training data. I give it the most weight.

**Limit of that comparison:** speech is aligned to time but says little about the pose; a sign plan is aligned *and* says a
lot. Findings on geometry, losses and network structure should carry over. Findings on lost diversity and regression to the
mean are an upper bound for us. Speech synthesis sits at the other end (see `C_flow_and_tts.md`, section 0).

---

## 1. Models that generate hands, with a time-aligned condition (closest to our decoder)

Published one-speaker FGD on BEAT2, all on the x10 scale and all listed against the same EMAGE model (5.51; GlobalDiff lists 5.70). Baselines are quoted from paper to paper and almost nobody reports
seeds, so small differences mean nothing; FGD also disagrees with raters at times (1.3).

| Model | Output | FGD |
|---|---|---|
| EMODY (1.7) | raw axis-angle, velocity prediction, smoothed afterwards | 3.02 (diversity twice real) |
| GestureFAR (1.4) | continuous latent, autoregressive + flow head | 3.08-3.17 |
| 3DGesPolicy (1.8) | raw 6D, frame differences | 3.19 |
| PASPA (1.1) | raw global 6D | 3.71 |
| GestureLSM (1.5) | residual-VQ latents per region | 4.09 |
| GlobalDiff (1.2) | raw global 6D | 4.78 |
| TalkFlow (1.3) | continuous latent, three streams | 5.24 |
| EMAGE (1.9) | codes per region | 5.51 |

### 1.1 PASPA, "Past as State, Present as Attention" (23 Oct 2026, NeurIPS 2026)
[arXiv 2610.32373](https://arxiv.org/abs/2610.32373). Read: whole paper with appendix (Tables 1-17).

- Output: SMPL-X, 55 joints (25 torso, 30 hand) as 6D rotations **in global rotation space** + root translation = 333-D, 30 fps, raw (no codec). Expression (100 FLAME) comes first from a separate frozen speech-to-expression network and is then a condition for the body.
- Network: separate **torso and hand branches**; each branch sees the *full* noisy motion + its own part + frame-aligned speech + expression. 6 layers, width 384, 65M parameters. 64-frame blocks: attention inside the block, a fixed-size recurrent state for the past.
- Training: flow matching with **x0 prediction**; MSE on 6D + forward-kinematics (FK) joint loss + FK bone-angle loss, weighted by a learned function of the noise level; velocity and acceleration losses only at block borders. ~120 GPU-hours.

| Change (Table) | FGD (lower better) | Div |
|---|---|---|
| no past (T3) | 7.07 | 13.16 |
| attention over last 8 frames / all past frames (T3) | 6.05 / 5.71 | 12.14 / 11.14 |
| persistent state for past, attention for present (T3) | 5.22 | 14.26 |
| + learned noise-level loss weights (T4) | 6.35 -> 5.61 | 13.78 -> 14.93 |
| + stop-gradient so that FK losses do not drive those weights (T4) | 5.61 -> 5.22 | 14.93 -> 14.26 |
| + logit-normal time sampling, mean -1.0, i.e. more **low-noise** steps (T4, T9) | 5.22 -> 4.45 | 14.26 -> 12.36 |
| + condition dropout alone, no guidance (T5) | 4.45 -> 3.94 | 12.36 -> 13.46 |
| + guidance 1.5 only for t in [0.1, 0.6] (T5, T14) | 3.94 -> 3.88 | 13.46 -> 13.39 |

- Main result (T1): FGD 3.71 (one speaker) and 2.33 (all) against GlobalDiff 4.78 / 2.63, GestureLSM 4.09, EMAGE 5.51 / 6.92. 18 raters prefer it 39.8% of the time in a four-way choice (chance 25%).
- Limits: the FK losses and the global rotation space are inherited from GlobalDiff and **not ablated here**. Global root translation fails on large circling moves because translation and rotation share one stream (App. G).
- Tag: `[T+]`. The history parts matter for minutes-long rollouts; our clips are 2-16 s, so the useful parts are the loss weighting, the time sampling, the condition dropout and the branch design.

### 1.2 GlobalDiff (v3, 16 Aug 2026; AAAI 2026) — global against local rotations, and what an FK loss cannot do
[arXiv 2511.10076](https://arxiv.org/abs/2511.10076). Read: whole paper (no appendix in the PDF). **The most relevant controlled test in this file.**

- SMPL-X, 55 joints x 6D + translation, raw, frame-aligned speech (WavLM), clean-motion (x0) prediction on a linear path, separate torso and hand stacks that both see the full noisy motion. 1,000 epochs, 17 h on four V100.
- Idea: predict each joint's rotation **in the world frame** instead of relative to its parent, so that shoulder and elbow errors are not multiplied into the wrist and fingers.

Table 2, BEAT2, one speaker (ground truth: beat alignment .703, Div 11.97):

| Variant (cumulative) | FGD | beat alignment | Div |
|---|---|---|---|
| local 6D + FK joint-position loss | .594 | .578 | 9.33 |
| **global 6D** (same loss) | .592 | .693 | 13.08 |
| + virtual anchor points on every joint | .574 | .665 | 12.30 |
| + matrix of angles between all bone pairs (through FK) | .517 | .593 | 13.78 |
| + loss in the feature space of a motion VAE | .478 | .705 | 13.73 |

- Global rotations do **not** change FGD. They repair diversity (78% of real -> 109%) and timing. Fig. 6 shows a smoother fingertip path (one example, no number).
- The two structural losses together give -13% FGD (.592 -> .517), the feature loss another -8%.
- Stated reason for the anchor points: "the position of the end node does not involve its own rotation", so a position loss leaves the last joints' rotation free; without anchors "unnaturally flipped thumbs or twisted little fingers" appear (Fig. 4). An anchor loss is a rotation loss measured in metres.
- The text claims that anchors raise beat alignment and diversity; Table 2 shows both falling. One speaker, one run, no intervals.
- **Released**: two generators (SMPL-X output, 25 speakers, body + hands + face) and rotation VAEs on [Hugging Face](https://huggingface.co/X-Zhang/GlobalDiff); no new licence granted, BEAT2 and SMPL-X terms apply.
- Tag: `[T+]`.

### 1.3 TalkFlow (29 Oct 2026, SIGGRAPH Asia 2026)
[arXiv 2610.40972](https://arxiv.org/abs/2610.40972). Read: main paper.

- SMPL-X 55 x 6D + 100 expressions. Graph-convolution autoencoder with three streams (upper body with hands / lower body / face), stride 4, latent widths 512/128/512. Flow matching (v), 6 layers, width 384, 50 Euler steps.
- Extra "rollout reconstruction" loss: integrate the flow, decode, supervise in motion space.

Table 2, BEAT2 one speaker (FGD / Div; ground-truth Div 13.05):

| Variant | FGD | Div |
|---|---|---|
| one latent for everything | 13.21 | 8.67 |
| pose + face latents | 11.48 | 9.07 |
| three streams, no interaction between them | 6.40 | 10.94 |
| full (three interacting streams) | 5.24 | 11.48 |
| full without rollout loss | 9.46 | 10.84 |
| full without graph convolutions | 5.49 | – |

- Reading: splitting into streams gives most of the gain; letting the streams talk gives another 18%; supervising the *decoded end result* nearly halves FGD and does not cost diversity.
- Limit: EchoMask has better FGD (4.62) but 37 raters find TalkFlow more realistic (T1), so FGD and people disagree.
- Tag: `[T+]`.

### 1.4 GestureFAR (18 Sep 2026)
[arXiv 2609.21576](https://arxiv.org/abs/2609.21576). Read: main paper.

- Causal VAE (stride 4, 128-D) + 8-layer autoregressive Transformer + 6.5M flow head. Full-body SMPL-X.
- Table 2a, reconstruction (error / FGD): VQ .121/.213, residual VQ .089/.108, part-wise VQ .075/.053, continuous VAE .013/.012, causal VAE .012/.013.
- Table 2b, generation FGD: discrete autoregression .557, + residual VQ .483, + part-wise VQ .457, diffusion forcing .612, **continuous latent + flow head .317**.
- Table 2c, one-step distillation: consistency only .570, + distribution matching .308 (teacher .317).
- Tag: `[T+]`. With the same time-aligned condition, the continuous latent has 31% lower FGD than the best discrete variant.

### 1.5 GestureLSM (ICCV 2025) — contradicting evidence on raw rotations, and how body regions should talk
[arXiv 2501.18898](https://arxiv.org/abs/2501.18898). Read: method, all tables, ablation text.

- BEAT2, SMPL-X. Residual-VQ latents for upper body, hands and legs; flow matching with **velocity** prediction on those latents; in every block first attention across regions within a frame, then attention over time per region.

| Ablation (FGD, one speaker, single runs) | |
|---|---|
| full model | **4.088** |
| no attention between regions (T2a) | 8.232 |
| no attention over time (T2a) | 22.412 |
| one flattened region x time attention (T2b) | 4.767 |
| time sampling uniform / logit-normal / Beta(2, 1.2) (T2c) | 5.051 / 4.447 / **4.088** |
| diffusion / autoregressive / masked / plain rectified flow (T2d) | 4.131 / 4.232 / 4.638 / 4.724 |
| representation: **raw 6D** / one VQ / one residual VQ / product VQ / residual VQ per region (T3c) | **8.727** / 6.343 / 5.256 / 4.412 / 4.088 |

- **Raw 6D is the worst input here**, the opposite of 1.1 and 1.2, which reach 3.71 and 4.78 on the same one-speaker FGD with raw 6D. The visible differences: GestureLSM predicts velocity and has no forward-kinematics loss; PASPA and GlobalDiff predict clean motion and have one. That fits 3.1 and 3.3 (velocity prediction fails on raw rotations). Inference: "raw is bad" and "raw is good" are both right, depending on the prediction target. No paper runs the full cross on hands.
- Beta(2, 1.2) puts most training steps at t near .8, where t = 1 is clean data (Eq. 7 and the path definition): more **low-noise** steps, in agreement with PASPA.
- Autoregression against whole-window diffusion makes almost no difference (4.232 against 4.131).
- Tag: `[T+]`.

### 1.6 "Long-Form Joint Speech and Gesture Synthesis from Text with Diffusion Forcing" (3 Dec 2026)
[arXiv 2612.05689](https://arxiv.org/abs/2612.05689). Read: main paper + part of the supplement.

- Gesture is **raw 319-D: local 6D rotations of 52 SMPL-H joints (30 of them fingers)** + root velocity + contacts at 12.5 Hz; no codec and no smoothing. MM-DiT, 12 blocks, width 768, v prediction, 32 Euler steps.
- 2,188 h of conversation data, then fine-tuning on BEAT2.
- Table 2 (GENEA protocol, FGD / FID): .138/.239 against RAG-Gesture .515/.660, SemanticGesticulator .473/.749. Table 3: realism Elo 1075 [1032, 1120] against motion capture 1103.
- Limits: confounded with far more training data; no representation ablation.
- Tag: `[T+]`. Shows that raw per-joint rotations with fingers scale to near-mocap realism when data is large.

### 1.7 EMODY Flow (19 Aug 2026)
[arXiv 2609.16011](https://arxiv.org/abs/2609.16011). Read: main paper.

- Raw flow matching (v) on SMPL-X axis-angle R^165 + translation; separate 35M model for the face; speech by cross-attention.
- Table 1, BEAT2 FGD / Div: .302/24.62 against GestureLSM .409/13.24, EMAGE .551/13.06 (baselines quoted, not rerun).
- **Warning**: its diversity is about twice the ground truth (12-13 in other papers). The authors report high-frequency jitter, say "Velocity loss provided negligible benefit", and smooth the output with a Gaussian (sigma 1.4).
- A weak label (emotion) is ignored when a rich condition (speech) is present; a frozen classifier loss on the one-step clean estimate restores it, at FGD .302 -> .362.
- Tag: `[T+]`. A raw model with v prediction and no FK or path constraint jitters. This is a failure mode to test for.

### 1.8 3DGesPolicy (26 Jan 2026) — frame-to-frame changes instead of poses; a claim against part splitting that is not tested
[arXiv 2601.18451](https://arxiv.org/abs/2601.18451). Read: method, tables, ablation text.

- SMPL-X (55 x 6D + face + translation) in one stream. The generator denoises *frame differences* in short windows conditioned on past motion; poses are the running sum, with an extra loss on the summed pose. **Noise prediction.**
- Table 3 (FGD x10): differences 3.19 +- .12; the same model on absolute poses 23.56 +- .48. Table 1: 3.19 against EMAGE 5.51 (quoted). Table 2: preferred over real motion in only 25% of pairs.
- This seems to contradict RMG (3.4), where differences are worse than absolute values. The likely reason (inference): noise prediction on absolute raw poses collapses in every paper that tried it (3.1: FID 62-63; 3.7: 31.3), and differences avoid that. Clean-motion prediction on absolute poses was not tested here, and PASPA and GlobalDiff work well with it.
- The introduction says that splitting the body into parts weakens coordination. **There is no ablation of that.** The authors name finger detail as future work.
- Unclear: undoing the motion-dependent scaling (Eq. 4 and 8) needs the size of the true frame change; the paper does not say how it is obtained at test time.
- Tag: `[T+]`. Weak evidence.

### 1.9 EMAGE (CVPR 2024)
[arXiv 2401.00374](https://arxiv.org/abs/2401.00374). Read: whole paper.

- SMPL-X 55 x 6D + face; four VQ-VAEs (face, upper body, **hands**, lower body); masked gesture Transformer; BEAT2, 60 h.
- Table 6 (FGD / Div, ground truth 13.07): direct regression 13.08/8.31; one codebook 9.79/10.62; four part codebooks 7.40/12.54; + content-rhythm attention 6.83/12.68; + masked-gesture path 5.42/13.06.
- Tag: `[T+]`. Regression with an *aligned* condition still collapses diversity to 64% of real: alignment to time does not remove regression to the mean.

### 1.10 DisCoRD (v4), co-speech part
[arXiv 2411.19527](https://arxiv.org/abs/2411.19527). Read: whole paper. The text-to-motion part is in section 3.

- Keeps the tokens and swaps the deterministic decoder for a flow decoder in motion space.
- Table 3 (SHOW): TalkSHOW, whole body with face and hands: static jerk error .284 -> .077, FGD 74.88 -> 43.58. ProbTalk (body): .406 -> .349, FGD 5.21 -> 4.83.
- Tag: `[T+]`. A generative *decoder* removes under-articulated, smoothed motion even when tokens are fixed.

### 1.11 ContextHands (30 Nov 2026): body motion -> hands
[arXiv 2611.34027](https://arxiv.org/abs/2611.34027). Read: main paper.

- Input: body motion (time-aligned) + caption. Output: wrist + 15 finger joints per hand as **local 6D rotations, one token per joint**, temporal + within-hand attention, 8 blocks, **x0 prediction**. Loss: 6D MSE + geodesic (.1) + FK joint L1 + relative rotation (.05) + acceleration (.01). OakInk2.
- Table 1 (all baselines adapted and retrained by the authors; average MPJPE mm / hand Frechet distance / MModality):

| Model | MPJPE | FHD | MModality |
|---|---|---|---|
| ContextHands (raw joint tokens) | 30.71 | .276 | 2.50 |
| MDM (raw, one token per frame) | 33.09 | .532 | .68 |
| HandX (raw) | 34.58 | .805 | 1.66 |
| T2M-GPT (VQ) | 35.45 | .872 | 1.61 |
| MLD (one latent) | 34.05 | 1.226 | 2.40 |

- Table 2 (FHD): full .276; body condition shared by all finger joints instead of joint-specific .367; no body in the context encoder .475; **deterministic instead of probabilistic context 1.127**; **no auxiliary hand-pose target 1.295**; plain text cross-attention 1.508.
- Table 3: joint training .276; body-only pretraining, then adding the text module .991.
- Limits: FK loss not ablated; grasping data, not signs; frequent failures "too open", "wrong finger".
- Tag: `[T+]` for the body -> hand part. Hands conditioned on the body, joint by joint, is the best-measured way to split hands off without losing coordination.

---

## 2. Models that generate hands, with one caption per clip or per pose

### 2.1 HandMDM, "Text-Driven 3D Hand Motion Generation from Sign Language Data" (21 Aug 2025, CVPR 2026)
[arXiv 2508.15902](https://arxiv.org/abs/2508.15902). Read: main paper + appendix up to C.3. **The only sign-domain, text-conditioned, hand-inclusive generator found in this branch.**

- Output 274-D per frame, raw: 15 x 6D per hand, 13 upper-body joints 6D, 16 face values. One token per frame, CLIP token, x0 prediction, plain MSE, 100 steps, guidance 15.
- Data: 1.3M motion-text pairs from 1,400 h of British Sign Language (HaMeR hands + SMPLer-X body); text written by an LLM from phonology labels + measured palm orientation and hand distances. 61% of samples match their description (App. B.2).
- Table 2 (R@1 seen / unseen signs): phonology labels 17.1/21.0; LLM text 21.6/21.6; LLM text from gloss alone 1.0/5.2. Table 3: description matched to the motion 21.7 against a random variant 18.8. Fig. 3: monotone gain with data size. Table 4: from-scratch training on small sets 5.98/5.01 against zero-shot 17.1/15.4.
- Limits: fists "do not bend the fingers sufficiently"; contacts imprecise.
- Release: the paper says code, data and models "will be publicly available". The project page did not answer on 23 Dec 2026 (two attempts); a web search found no repository. **Not confirmed as released.**
- Tag: `[T~]`. Label quality per motion variant matters more than caption style; with a sign plan, the plan must name the *variant performed*, not only the gloss.

### 2.2 HandX (30 Mar 2026, CVPR 2026)
[arXiv 2603.28766](https://arxiv.org/abs/2603.28766). Read: main paper + appendix.

- Two hands, 54.2 h, 485.7K texts. Diffusion on **global 3D joint positions + one flexion value per joint**, one token per frame, x0 prediction, separate prompts for left, right and relation. MANO only by later optimisation.
- Table 2 (R@1 / FID / contact F1; real .854 / – / .984): 4 layers .168/2.219/.517; 8 layers .285/1.617/.571; 12 layers (39M) .427/1.349/.641; 16 layers (261M) .382/1.675/.624. Data 5/20/100%: R@1 .343/.357/.427.
- Table 3, FSQ tokens + autoregression: best R@1 .384, best FID 1.721, contact F1 at most .627.
- One mixed prompt instead of three separate ones "degrades performance", e.g. right-hand motion lands on the left hand (no number).
- Release ([repository](https://github.com/handx-project/HandX), checked): full dataset since 29 May 2026 and code; **no pretrained generator weights**, only evaluation encoders.
- Tag: `[T~]`. Separate conditioning per hand carries over: our plan should be able to address each hand.

### 2.3 PoseRieFlow (6 Nov 2026): text -> one whole-body pose with hands
[arXiv 2611.09692](https://arxiv.org/abs/2611.09692). Read: main paper. **Cleanest test of rotation geometry and tokenisation with hands.**

- 52 SMPL-H joints on SO(3); 8 part tokens (one per hand); 21.6M; T5 word cross-attention. The two flows share everything except path and target.

| Change (Table) | PA-MPJPE mm | rotation error | FID | T2P R@1 |
|---|---|---|---|---|
| Euclidean 6D flow (T2) | 116.4 | 10.65 deg | .904 | 27.8 |
| Riemannian SO(3) flow (T2) | 111.5 | 10.32 deg | .944 | 27.2 |
| part tokens (T5) | 111.6 | 10.31 | .942 | 27.4 |
| one token per joint (T5) | 114.1 | 10.60 | .926 | 28.2 |
| pooled text instead of word tokens (T6) | 164.4 | 12.17 | .974 | 17.5 |

- Fingertip error 13.85 -> 13.38 mm with SO(3); hand rotation error tied. Below 5 steps the order reverses (T3). Re-projecting the Euclidean state to a valid rotation at every step *destabilises* sampling (> 44 deg).
- Limit: hands in this data are nearly constant, so the hand numbers say little about handshape.
- Tag: `[T+]` for geometry (about 4% better pose error, no gain in distribution); `[T-]` for text attention.

### 2.4 HumanTOMATO (ICML 2024)
[arXiv 2310.12978](https://arxiv.org/abs/2310.12978) v1. Read: whole paper (v1).

- Separate hand and body codebooks, hierarchical GPT; positions + velocities, rotations dropped. Motion-X, 95,642 clips.
- Table 2/10, reconstruction error mm all/body/hand: one VQ 140.7/92.2/46.5; residual VQ 110.9/74.0/40.0; separate hand + body codebooks 93.0/62.3/**37.2**. Table 13: generation FID 1.366 -> 1.086 with the split.
- App. B.1: inverse kinematics from positions ignores twist.
- Tag: `[T+]` for the codec: even the best hand codebook leaves 37 mm hand error, far above what a handshape needs.

### 2.5 "Generative Hand Modeling" (GHM; anonymous, ICLR 2027 submission, local PDF)
Local: `outputs/literature/B/local_31106_GHM/`. Read: main paper.

- Per hand and frame 115-D: 15 finger rotations in 6D, shape, wrist orientation in camera and world, wrist translation. x0 prediction; trained jointly as diffusion **and** single-pass regression, with consistency losses between representations. 43.4M frames.
- Table 8: consistency losses between camera/world forms: MPJPE 18.71 -> 18.19, world error 43.56 -> 39.75.
- **Table 9 (generation, 59 actions): adding the regression objective improves MPJPE 74.4 -> 66.5 mm, aligned hand error 37.1 -> 33.5 mm and wrist orientation error 30.8 -> 21.0 deg, but cuts wrist diversity 36.2 -> 16.5 and finger-pose diversity 19.5 -> 7.8.** The only number found that links a training choice to wrist orientation.
- Tag: `[T+]`. Direct measurement of the trade we worry about: a regression loss makes hands more accurate, including their orientation, and halves diversity. The condition there (first pose + action text) leaves much open; with a sign plan the cost should be smaller (inference).

### 2.6 FUSION (7 Jan 2026, CVPR 2026 Findings)
[arXiv 2601.03959](https://arxiv.org/abs/2601.03959). Read: main paper.

- Unconditional body + hands prior, 508-D: local 6D of 54 joints + 55 joint positions + root + contacts; raw, x0 prediction; 6D + FK + foot losses with weight 1 each (**not ablated**); 19.7M parameters. Hand-only datasets are attached to body motions, keeping the body's wrist.
- Table 2: joint prior against "optimise hands, then body": fingertip error .59 against 1.23 cm; foot skating 6.0 against 13.8%. 81% of raters prefer it to HMP.
- Tag: `[T+]`. Joint modelling of body and hands beats two separate stages for contact accuracy.

### 2.7 OmniMotion-X (CVPR 2026 Findings)
[arXiv 2510.19789](https://arxiv.org/abs/2510.19789) v2. Read: main paper.

- 286 h of mocap in SMPL-X; redundant features (positions, velocities, 6D of 53 joints, face); 12 part encoders concatenated per frame; x0 prediction; T5-XXL prefix tokens.
- Table 4 (R@1 / FID, real .535/.013): .303/5.04 against MoMask retrained on the same data .267/17.4, MotionCraft retrained .236/47.4. Table 7: adding strong conditions gradually, not all at once: FID 9.57 -> 5.04.
- Table 6: hand FID on speech **worse** than MotionCraft (9.10 against 5.37) while whole-body FID is better (2.64 against 3.42): whole-body FID hides hand quality.
- Tag: `[T~]`.

### 2.8 Do gesture tokens keep handshape? (28 Sep 2026, EMNLP workshop)
[arXiv 2610.03765](https://arxiv.org/abs/2610.03765). Read: whole paper.

- Probes a two-stream (body, hand) VQ-VAE with 778 annotated gestures. Table 1/4, macro-F1: spatial geometry .77, handedness .73, **palm/hand orientation .23 (chance .14), handshape .155 (chance .143)**. Code usage does not separate handshapes either (Table 5, q = .70). Same order for the EMAGE codebooks (Fig. 2).
- Limits: small sample; low probe scores do not prove absence.
- Tag: `[T+]`. Reconstruction-trained codes lose exactly the two properties we get wrong.

### 2.9 MOTIF dataset (17 Dec 2026)
[arXiv 2612.28923](https://arxiv.org/abs/2612.28923). Read: whole paper.

- 65.7 h of marker-based body **and finger** motion in SMPL-X at 30 fps, 25,992 captioned segments, CC BY-NC 4.0. Finger jitter .27 deg against 1.45 deg for video-estimated Motion-X++ (Table 4).
- Table 7 (retargeting to a robot): a method that matches **positions** has the best position error (7.4 cm) and a **wrist orientation error of 48 deg**; one that also matches orientations has 1.7 deg.
- Not sign language; possible pretraining data for natural arm-hand dynamics.
- Tag: `[T+]`. Position targets without finger joints do not fix palm orientation (finger joints are excluded in that table).

---

## 3. Body-only text-to-motion: what is controlled and useful

### 3.1 RawMo, "Back to Raw Motion" (24 Nov 2026)
[arXiv 2611.32793](https://arxiv.org/abs/2611.32793). Read: main paper + appendix.

- Raw redundant 263-D; tokens = 12 body regions x 4 frames + one token per frame + text; FLUX-style blocks, width 384; joint-level refinement head; 45.7M parameters; one RTX 4090, 30k steps. **x prediction with a velocity-space loss.**
- Table 1 (FID, prediction x loss space): plain Transformer on 1052-D patches: x prediction .035-.082, noise prediction 62-63, velocity prediction 8.4-9.1. RawMo with small tokens: x .032, v .036-.081, noise .041-.224. So the prediction target is decisive when tokens are high-dimensional and minor when they are small.
- Table 5 (R@1 / FID263 / FID67): full .615/.032/.028; no joint refinement head .610/.039/.060; no region tokens .612/.034/.036; no frame tokens .612/.044/.046; no text-motion contrastive loss .583/.035/.029; that loss at all noise levels .620/.031/.049.
- Table 7, retrained on MotionMillion (R@1 / FID): RawMo .900/9.4; CMDM .828/24.1; MotionStreamer .823/19.8; MoMask .737/52.0; SALAD .614/58.7; MARDM .578/33.0; ACMDM .571/30.5. **Raw wins by more when data grows.**
- Bigger did not help on HumanML3D (width 512 .039 against .032).
- Trains almost only on **high noise**: logit-normal(.8, 1.2) on the noise fraction, then shift 5 (Table 12), a median noise fraction of about .92 (my calculation). Not ablated. PASPA and GestureLSM do the opposite; see 8.7.
- Tag: x prediction, small tokens, refinement head `[T+]`; contrastive text loss `[T~]` (the analogue for us is a recogniser loss on the clean estimate).

### 3.2 DirectMotion, "Low-Redundancy Modeling" (anonymous, ICLR 2027 submission, local PDF)
Local: `outputs/literature/B/local_38995_DirectMotion/`. Read: whole paper. **Best controlled test of redundancy and rotation geometry on body motion.**

- Root + 6D joint rotations, spherical interpolation path on SO(3), x prediction, no FK loss, 9.2M parameters.
- Table 3 (SnapMoGen FID): root + rotation 19.46; + positions 21.42; + velocities 23.75; + contacts 23.93.
- Table 4: Euclidean v 23.43, Euclidean x 19.46, SO(3) v 19.97, SO(3) x 17.48.
- Table 5: 6D 17.48, matrix 17.76, axis-angle 18.32, quaternion 18.54, Euler 19.22. Table 7: geodesic loss = L2 loss.
- Limits: under review; lowest diversity among the compared models; position-only not tested.
- Tag: `[T+]`.

### 3.3 "Back to Basics: Motion Representation Matters" (4 Dec 2025) — six coordinates, two prediction targets
[arXiv 2512.04499](https://arxiv.org/abs/2512.04499). Read: whole paper with appendix.

- Same MDM Transformer (8 layers, 512), 500k steps, HumanAct12 (only 1,191 clips, action labels). "MDM" predicts clean motion, "vMDM" predicts v. All variants use position, velocity and foot-contact losses (through FK for rotations).

Table 1, FID:

| Coordinates | clean-motion prediction | v prediction |
|---|---|---|
| joint positions | 38.6 | **27.9** |
| 6D rotations | 36.4 | 49.3 |
| 3x3 matrices | **34.5** | 75.5 |
| axis-angle | 51.9 | 52.2 |
| Euler | 72.5 | 49.6 |
| quaternion | 59.2 | 69.0 |

- **The target and the coordinates interact.** With v prediction positions win clearly; with clean-motion prediction 6D and matrices are as good as positions. This explains why ACMDM (positions + v) and DirectMotion (6D + clean motion) both report being best.
- Table 3 (positions, v): without the geometric losses FID 42.9, with them 27.9; precision and diversity drop slightly.
- Failure types (Section 6): positions -> popping and changing bone lengths; rotations -> freezing and drifting. The authors blame v prediction for jitter and need a Gaussian filter.
- Limits: tiny dataset, one run, body only, no hand or twist measure.
- Tag: `[T+]`.

### 3.4 RMG, "Riemannian Motion Generation" (16 Mar 2026, preprint) — rotations, positions or differences on their own manifolds
[arXiv 2603.15016](https://arxiv.org/abs/2603.15016). Read: whole paper with appendix.

- Root translation + one unit quaternion per joint (local), no normalisation statistics, geodesic path, velocity in the tangent space, uniform time sampling. DiT; 6 layers x 384 for HumanML3D, 0.5B for MotionMillion.
- Fig. 3a (same model, seed and steps; FID over guidance 2.5-9.5): **translation + rotations .084 -> .043 -> .101; translation + positions .20 rising to .44.** Adding positions to the rotations gives no benefit. The numbers quoted in the text for the combined variant do not fit the other curves, so I do not repeat them.
- Fig. 3b: predicting **frame-to-frame differences** instead of absolute values is worse everywhere: translation differences .14 -> .75, rotation differences .44 -> 1.03.
- Table 2/4: HumanML3D FID .043, R@1 .525 (263, 20 runs). Table 3: MotionMillion FID 5.6 against 10.3 for the 7B autoregressive baseline.
- Limits: no Euclidean version of the same model, so the paper does **not** isolate the benefit of the geometry (3.2 and 2.3 do); no hands, no face.
- Reading with 3.3: velocity prediction hurts rotations on a straight Euclidean path; on the rotation manifold it works (also 3.2: SO(3) v 19.97 against Euclidean v 23.43).
- Tag: `[T+]`.

### 3.5 FlowMotion (April 2025) — clean-motion against velocity target, jitter
[arXiv 2504.01338](https://arxiv.org/abs/2504.01338). Read: Tables 1-3 and the ablation section only.

- Same 17.9M network, flow matching on the redundant 263-D features; only the target changes (velocity version = MFM, retrained by the authors).
- Table 1, HumanML3D: predicting clean motion FID .278, **jitter 39.5**; predicting velocity FID .446, **jitter 576.7**; real jitter 47.3. Text match is equal (R@3 .663 against .666).
- Table 2, KIT: jitter 52.4 against 1100 (real 49.9), but FID .396 against **.327**: velocity prediction wins that column.
- Limit: the authors retrained the velocity version with half its original batch size and say the original was smoother (Section 5.1), so the size of the gap is not reliable.
- Tag: `[T+]`. Third independent sign (with 1.7 and 3.3) that velocity prediction on raw motion produces jitter.

### 3.6 ACMDM, "Absolute Coordinates Make Motion Generation Easy" (v2, 30 May 2025)
[arXiv 2505.19377](https://arxiv.org/abs/2505.19377). Read: whole paper.

- 22 absolute joint positions, one normaliser per axis shared by all joints, v prediction, AdaLN.
- Table 1 (67 evaluator, FID / R@1): absolute positions v .121/.502, noise .125/.493, x0 .133/.485; positions + redundant features v .276/.445; with a causal autoencoder .109/.508.
- Table A5: whole-sequence .101/.514, masked autoregression .111/.509, prefix autoregression .117/.496.
- Limits: positions cannot give palm roll; hands only shown as pictures.
- Tag: `[T~]`; the whole-sequence result `[T+]`.

### 3.7 MARDM, "Rethinking Diffusion for Text-Driven Human Motion Generation" (CVPR 2025)
[arXiv 2411.16575](https://arxiv.org/abs/2411.16575). Read: whole paper.

- Table 1: redundant features help VQ (.116 with, .200 without) and hurt diffusion. Table A3 (MDM): 1.574 -> .753 without redundancy -> .327 in a latent. Table 2: MDM noise prediction 31.3 (cosine schedule) or 1.57 (linear), x0 .52.
- Table A1, reconstruction MPJPE mm: VQ 72.6, residual VQ 31.5, VAE 13.7, plain AE 1.0.
- Tag: `[T+]` for reconstruction and redundancy.

### 3.8 MotionRFT (v2, 9 Oct 2026), the part on representation
[arXiv 2603.27185](https://arxiv.org/abs/2603.27185). Read: whole paper. Reward results are in section 6.

- Same rotation-based generator (HY-Motion), same method, reward measured in two spaces (Table 17, R@1 / FID): base .445/1.258; **reward on rotations .499/.985; reward on FK joint positions .458/1.195**. HY-Motion-lite: .434 -> .469 against .443.
- Table 16 / Fig. 17: the reward gradient through FK joint positions is uncorrelated with the gradient of the rotation reward (r = .016, although the two scores correlate at .588). The authors explain it by 30 rotation degrees of freedom that move no joint. Limit: two separately trained reward heads are compared, so not all of the mismatch comes from FK.
- Table 18: retrieval with native rotations 64.2, with rotations recovered by analytic inverse kinematics 14.3.
- Tag: `[T+]`. On this 22-joint body skeleton the wrist is an end joint, so its orientation is invisible to any position loss. **In our 41-joint layout the finger-base joints do show palm orientation**, provided the loss is on unaligned positions (no Procrustes step). What stays invisible to us: twist of a finger segment about its own axis, and how forearm twist is shared between elbow and wrist.

### 3.9 "Image Diffusion Models Are Good 3D Human Motion Generators" (v2, 23 Nov 2026)
[arXiv 2610.14254](https://arxiv.org/abs/2610.14254). Read: main paper + supplement.

- Joint x time x XYZ as an image, VAE + SiT, v prediction, plus an L1 loss on **decoded joint positions of the clean estimate**.
- **Table S7, weight of the decoded-geometry loss (67, FID / R@1): 0: .133/.520; .25: .106/.533; .5: .112/.529; .75: .114/.529; 1.0: .118/.528.** An interior optimum: helps by 20%, too much hurts.
- Table 3: joints ordered by limb .106 against original order .116 against random .121.
- Tag: `[T+]`. The clearest number found for a decoded-geometry loss.

### 3.10 SALAD (CVPR 2025)
[arXiv 2503.13836](https://arxiv.org/abs/2503.13836). Read: whole paper.

- 7 part tokens x stride 4, 32-D; temporal, skeletal and word attention; v prediction.
- Table 3 (R@3 / FID): full .857/.076; one vector per frame .816/.433; no word cross-attention .778/.274.
- Suppl. Table 2: v .076, x .111, noise .257. Suppl. Table 4, geometric losses in the autoencoder (reconstruction FID / MPJPE m): full .003/.016; no position loss .005/.023; no velocity loss .009/.016; neither .012/.024.
- Tag: part tokens and codec losses `[T+]`; word attention `[T-]`.

### 3.11 MotionStreamer (ICCV 2025)
[arXiv 2503.15451](https://arxiv.org/abs/2503.15451). Read: whole paper.

- Table 3 (reconstruction MPJPE mm / generation FID / R@3): VQ 63.9/13.2/.824; **plain AE 1.7/43.8/.463**; VAE 26.2/19.9/.735; causal TAE 22.9/11.8/.859. Best reconstruction, worst generation.
- Table 4: **regression (MSE) instead of a diffusion head: FID 59.3 against 11.8, R@3 .360 against .859.** The diversity score barely moves (27.3 against 27.5 real), so that score does not detect the damage.
- App. E: rotations recovered from joint positions lose twist; SMPLify needs about 60 s per 10 s clip and jitters.
- Tag: `[T+]`.

### 3.12 MoRAE (v2, 15 Nov 2026)
[arXiv 2607.29180](https://arxiv.org/abs/2607.29180). Read: whole paper. Details of the latent are in `D_latents.md` 2.1.

- JEPA features compressed to 32-D per frame, no temporal stride; DiT 58M; HumanML3D FID .0253, the lowest found with the 263 evaluator.
- What it loses: joint-specific detail not predictable from the rest of the body: readout error .69 against .56 for AE/VAE (Table 1). At 12 RK4 steps a plain VAE is better (.0338 against .0395; Table S1).
- Section 4.4: directions of the latent with little variance are recovered 7.2 times worse than those with much variance.
- Tag: `[T+]`. A compact whole-body latent drops what cannot be predicted from the other joints, which is what a handshape is (inference).

### 3.13 MoLingo (v3, 13 Jul 2026, CVPR 2026)
[arXiv 2512.13840](https://arxiv.org/abs/2512.13840). Read: whole paper with supplement.

- Causal AE (stride 4, 16-D) + masked autoregression + flow head. Table 2 (67, FID / R@1): CLIP + AdaLN .114/.500; T5 + AdaLN .077/.508; T5 + cross-attention .051/.533. 15 raters prefer it to DisCoRD, MoMask and MotionStreamer in 78-85% of pairs.
- Tag: `[T-]` for the text part.

### 3.14 CMDM, "Causal Motion Diffusion Models" (26 Feb 2026, CVPR 2026) — causal against whole-sequence
[arXiv 2602.22594](https://arxiv.org/abs/2602.22594). Read: abstract, all tables, ablation text.

- Causal VAE (stride 4, 64-D) aligned to a text-motion model; causal DiT with a separate noise level per frame.
- Table 4 (R@1 / FID; then joins between consecutive segments, FID / jerk area): causal .588/.068; 1.66/.42. **Same model denoising the whole sequence at once .591/.071; 1.96/.72.** So for one clip there is no difference; for chained segments causal denoising gives clearly smoother joins.
- Table 4/8: ordinary VAE .561/.107, causal VAE .575/.070, + text alignment .588/.068.
- Table 10 (size): 19M .543/.247; 38M .588/.068; 129M .585/.044; 304M .590/.042. Most of the gain is reached at 38M.
- Tag: `[T+]` for causal against whole-sequence; `[T-]` for the word-level text encoder result (T11).

### 3.15 MotionHiFlow (CVPR 2026)
[arXiv 2604.23264](https://arxiv.org/abs/2604.23264). Read: whole paper.

- Flow over three temporal scales, coarse to fine. Table 2 (FID / R@1): one scale .051/.556; two .038/.565; three .032/.563; four .035/.560. Table 3: topology-aware joint latent .045 -> .032.
- Tag: `[T~]`. With a plan, the coarse scale is largely given; the gain should shrink (inference).

### 3.16 MoGeFlow (v3, 28 Sep 2026)
[arXiv 2606.11656](https://arxiv.org/abs/2606.11656). Read: whole paper.

- Flow over the *vectors* of frozen part codebooks, clean-endpoint prediction with velocity-space loss. Table 4 (R@3 / FID): masked categorical prior on the same codes .826/.083, flow on their vectors .856/.077 (173M) to .874/.048 (690M).
- Tag: `[T+]`. If codes exist, generate their vectors with a flow, not their indices.

### 3.17 MoMask (CVPR 2024) and MoGenTS (NeurIPS 2024)
[arXiv 2312.00063](https://arxiv.org/abs/2312.00063), [arXiv 2409.17686](https://arxiv.org/abs/2409.17686). Read: both.

- MoMask Table 2: 7 residual layers reconstruct better (25.3 against 29.5 mm) and generate worse (.084 against .051).
- MoGenTS Table 3 (FID / R@1): one token per frame .108/.501; **joint tokens alone .194/.493 (worse)**; + 2D masking .054/.516; + 2D positions .047/.521; + separate spatial and temporal attention .033/.529.
- Tag: `[T~]`. Joint tokens need matching attention, or they hurt.

### 3.18 KATok, "Pace Motion Your Way" (1 Dec 2026)
[arXiv 2612.01596](https://arxiv.org/abs/2612.01596). Read: main paper + key supplement tables.

- Splits motion into *what* (path sampled at equal arc length, 48 tokens) and *when* (frames spent on each piece). Table 1 (67, FID / R@1): HumanML3D .033/.552, MoMask .116/.490, MARDM .114/.500.
- Table 5: normalised time instead of arc length .061; uniform pacing .358; shuffled pacing .185. Table 6: pacing predicted from text alone .067, from the generated content .033. Table 7: MoMask with this tokenizer .116 -> .088, R@1 .490 -> .520.
- Limit: turns of a rigid body are under-represented, since the path length counts joint positions relative to the root.
- Tag: `[T+]` in spirit. Supports a separate duration stage that **sees the content**, not only the text.

### 3.19 DC-Motion (v2, 6 Jul 2026) — a discrete plan plus a continuous detail generator
[arXiv 2606.14721](https://arxiv.org/abs/2606.14721). Read: abstract, ablation section, Tables III-VI.

- The published design closest in spirit to "plan, then decoder": a masked Transformer predicts discrete structure codes from text; a diffusion model then generates the continuous residual given text + codes.
- **Table V, what the detail generator is given (FID / R@1): text only .062/.492; plan only .058/.309; text + plan .041/.528.** With the plan alone, motion quality holds but text match collapses.
- Table III (generation FID / reconstruction mm): VQ .151/58.0; residual VQ .059/29.5; continuous VAE .083/22.3; codes without residual .072/41.7; codes + continuous residual .041/25.8.
- Table IV: diffusion on raw motion .121, on the full latent .081, on the residual only .041. This contradicts RawMo (3.1), but the raw variant is described in one line and not tuned.
- Limits: single runs without intervals; the scores of Table VI (FID .182-.213 with R@1 .61-.64) are on another, unexplained scale; body only.
- Tag: `[T+]` for Table V: **give the decoder the sentence as well as the sign plan.** The plan there is learned codes, not glosses, so the size of the effect may differ.

### 3.20 MotionMaestro (26 Sep 2026)
[arXiv 2609.37495](https://arxiv.org/abs/2609.37495). Read: main paper + appendix A-B.

- One latent per joint (23 x 16-D, stride 4), 1.3B flow model. A loss on decoded, *observed* features; tokenizer trained with masking.
- Tables 5, 7, 12 (RoMo): the tokenizer trained on clean motion reconstructs best (2.34 against 3.39 mm) and generates worse (FID 17.9 +- .4 against 14.6 +- .3).
- Tag: `[T+]`: do not pick a codec by reconstruction error.

### 3.21 DisCoRD (text part) and DiMoT
[arXiv 2411.19527](https://arxiv.org/abs/2411.19527) (whole paper), [arXiv 2611.10160](https://arxiv.org/abs/2611.10160) (whole paper).

- DisCoRD Table 1 (static jerk error = lack of articulation): MoMask .512 -> .385 while MPJPE gets *worse* (29.5 -> 33.3 mm). Table 6: a feed-forward refiner .481, a flow refiner .489, the full flow decoder .385. Static jerk error correlates with human naturalness .48, MPJPE only .18. Table 5: with weak tokens the free decoder drifts from the text (.505 -> .491).
- DiMoT (body + hands on Inter-X): FID .446 -> .335 with a generative one-step decoder plus an encoder tuned for easy diffusion; the user study shows no significant gain (Table 8).
- Tag: `[T+]`.

### 3.22 Frozen video model as motion source, "Parasitic Co-Denoising" (2 Oct 2026)
[arXiv 2610.03047](https://arxiv.org/abs/2610.03047). Read: whole paper.

- A 19M decoder reads a frozen 14B video diffusion model at every denoising step. HumanML3D R@1 .537 but FID .098 (263). Without the video model its consistency score halves (.57 -> .29).
- Tag: `[T-]`. Adds world knowledge about actions; no evidence for hands or signs.

---

## 4. Large models and data scale

### 4.1 HY-Motion 1.0 (29 Dec 2025)
[arXiv 2512.23464](https://arxiv.org/abs/2512.23464). Read: whole paper.

- 201-D raw: root, 21 local 6D rotations **and** 22 joint positions; velocities and contacts removed; 22 joints, **no hands**. 0.46B-1B parameters. 3,000 h pretraining, 400 h fine-tuning, DPO, then Flow-GRPO.
- Table 3 (instruction following 1-5): 0.46B on 400 h only 3.05; with 3,000 h pretraining 3.20; 1B 3.34. Table 4 (quality): saturates at 0.46B; clean 400 h alone is as good.
- **No table isolates the reward stages.** Weights are public.
- Tag: `[T-]` for instruction following; `[T+]` for "clean data decides quality, large data decides coverage".

### 4.2 Kimodo (16 Mar 2026)
[arXiv 2603.15546](https://arxiv.org/abs/2603.15546). Read: whole paper. Model card checked.

- 700 h of mocap; raw features: smoothed root + joint positions + velocities + **global 6D rotations** + contacts; two-stage denoiser (root, then body); x0 prediction; smooth-L1 per part + **FK loss with weight 5 (not ablated)**; 282M.
- Table 1 (R@3 / FID / foot skate cm/s): two stages 71.9/1.85/3.87; one stage of the same size 71.5/1.65/7.59, end-effector error 3.09 -> 10.19 cm. Table 2: with all behaviours kept, 10% of the performances costs little text match but skate 4.2 -> 5.3 and end-effector error 3.3 -> 6.9 cm.
- Release: [Kimodo-SMPLX-RP-v1](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1): 22 body joints, **no fingers**, non-commercial research licence, gated.
- Tag: `[T+]`: generating the carrier (root; for signing the arms and wrists) first and conditioning the rest on it halves drift without changing FID.

---

## 5. Few-step models and samplers

- **MotionLCM** ([arXiv 2404.19759](https://arxiv.org/abs/2404.19759), read): one step keeps R@1 .502 and diversity 2.17 against 2.27. Huber against L2 .467 against .622 FID (Table 3). A motion-space control loss through the frozen decoder cuts location error .034 -> .015 and costs FID .319 -> .419 (Table 2). `[T+]`
- **FlashMo** ([NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/306264db5698839230be3642aafc849c-Abstract-Conference.html), read): separate time/space schedule + Lie-group path: FID .065 -> .041, diversity 2.45 -> 2.81; pretraining on 142k clips .041 -> .029 (Tables 1-2). `[T~]`
- **MoGeFi** (anonymous, ICLR 2027 submission, local PDF, read): a Frechet-distance loss on model rollouts: one-step FID .131 -> .018 (Table S6). **It optimises the evaluator's own features**; with other features the gain is smaller. A loss on decoded joints halves control error 34.9 -> 16.3 cm (Table 5). `[T+]`
- **"Velocity Scaling in Flow Matching"** (anonymous, local PDF, read in part; images only): the sampled state lags behind the clock at few steps; multiplying the velocity by 1.15 at 25 unguided Euler steps helps a lot, with guidance or a better solver the best factor is about 1. A free inference check, not a cure for a mean-regressing model. `[T+]`
- **"Dynamism of a Trajectory"** (anonymous, local PDF, robot policies, read in part): writes a predicted coarse displacement into the source noise; success 89 -> 146 of 200, only with training for it and only with an uncertainty input. `[T+]`, untested on motion.

---

## 6. Preference and reward fine-tuning

- **EasyTune** ([arXiv 2602.07967](https://arxiv.org/abs/2602.07967), ICLR 2026, read): differentiable reward at every denoising step. Table 1 on MLD (R@1 / FID): .481/.473 -> .581/.132. Strong bases gain less: MLD++ .548/.073 -> .591/.069.
- **MotionRFT** ([arXiv 2603.27185](https://arxiv.org/abs/2603.27185), read): ACMDM .109 -> .084; HY-Motion R@1 .445 -> .499, FID 1.258 -> .985 (Table 4). Diversity falls every time (MLD 2.27 -> 1.64, HY-Motion 1.79 -> 1.60). On HY-Motion's own semantic test the gain is only 53.98 -> 54.42% (Table 10): **the large gains appear on metrics close to the reward.**
- **SoPo** ([arXiv 2412.05095](https://arxiv.org/abs/2412.05095), NeurIPS 2025 per its text, tables read): semi-online DPO; MLD FID .450 -> .174, R@1 .504 -> .528; offline DPO alone .450 -> .470 (worse) (Table 5).
- User studies: raters prefer the tuned model for text match (EasyTune Fig. 7: 73% against 9%), less clearly for physical quality (44% against 16%).
- Tag: `[T~]`. The reward for signing would be a recogniser; see `E_content_planning.md` for sign evidence. No paper here tunes hands.

---

## 7. Table: choice -> evidence -> recommendation for signing

Strength: **A** = controlled test with hands and a time-aligned condition. **B** = controlled, but body only or one caption per clip. **C** = uncontrolled, one example, or my inference. All rows still apply once a sign plan gives order and timing, unless the last column says otherwise.

| Choice | Evidence (paper, table) | Recommendation for signing | Strength |
|---|---|---|---|
| Codes or continuous values | GestureFAR T2b: best codes .457, continuous .317. ContextHands T1 (hand Frechet distance, whole models compared): raw .276, VQ .872. Token probe T1: handshape .155, chance .143. Against: GestureLSM T3c, raw 8.73, codes 4.09 | Continuous output; no codebook for hands or wrists | A, one contradiction (8.7) |
| Raw pose or continuous latent | BEAT2 table in section 1: latents 3.08 to 5.24, raw 3.02 to 4.78, so they overlap. RawMo T7: raw gains most from more data. MotionStreamer T3, MotionMaestro T7: the best-reconstructing codec generates worse | Near tie. If only one arm can be built, raw: pose losses and the plan act on the joints directly. A part-wise latent is the second arm | B |
| Rotation format | DirectMotion T5: 6D 17.5, axis-angle 18.3. Back to Basics T1 (clean target): 6D 36.4, axis-angle 51.9 | Leave axis-angle (our 133-D vector is axis-angle; add `hands_mean` before converting). 41 x 6D + 10 expression = 256-D | B |
| Local or global rotations | GlobalDiff T2: FGD equal; diversity 78 -> 109% of real; beat alignment .58 -> .69 (real .70) | Global frame (= product along collar, shoulder, elbow, wrist, since our root and spine are fixed). Fingers: global or relative to the wrist is untested; predict one, put a loss on both (GHM T8 supports such consistency losses) | A for the arm chain, C for fingers |
| Positions, velocities, contacts as extra outputs | DirectMotion T3: 19.5 -> 23.9. ACMDM T1: .121 -> .276. RMG Fig. 3a. Against: RawMo, HY-Motion and Kimodo keep them and work well | Generate rotations only; use positions in the loss | B |
| Prediction target | RawMo T1: clean .035-.082, velocity 8.4-9.1, noise 62-63. DirectMotion T4: 19.5 against 23.4. FlowMotion T1: jitter 39.5 against 577 (real 47). Against: 1.6 uses velocity on raw 6D with 2,188 h | Predict the clean pose for raw output; velocity only for small latents | B, four papers |
| Path on the rotation manifold | DirectMotion T4: 19.5 -> 17.5. PoseRieFlow T2: 116.4 -> 111.5 mm, FID not better | Small gain; later. Never re-project a Euclidean model at every sampling step (> 44 deg error) | B |
| Loss on the decoded pose | Image-diffusion paper T S7: .133 without, .106 at weight .25, .118 at 1.0. GlobalDiff T2: .592 -> .517. TalkFlow T2: 9.46 -> 5.24 | Add it, at moderate weight, and sweep the weight | A |
| Which points that loss sees | GlobalDiff Fig. 4 (flipped thumbs without anchor points). MOTIF T7 (robot retargeting): 48 deg wrist error when only positions are matched. MotionRFT T17: reward through joints +.013 R@1, on rotations +.054 | Knuckles and fingertips on unaligned positions (`src/slp/skeleton_fk.py` has them), plus the 6D loss for what they miss. Never only Procrustes-aligned hands | A/B |
| Streams | TalkFlow T2: 13.21 -> 6.40. EMAGE T6: 9.79 -> 7.40. HumanTOMATO T13: 1.366 -> 1.086. HandX: one mixed prompt puts motion on the wrong hand | Arms + head, left hand, right hand, face. Not one token per joint at our data size (MoGenTS T3: joint tokens alone .108 -> .194) | A |
| Keeping streams coordinated | GestureLSM T2a: without attention between regions 4.09 -> 8.23; T2b: separate space and time attention 4.09, flattened 4.77. TalkFlow T2: 6.40 -> 5.24. ContextHands T2: joint-specific body condition .367 -> .276 | In every block, attention between streams within a frame, then over time. Each stream also sees the whole noisy pose (GlobalDiff, PASPA). Fingers get their own forearm and wrist as condition | A |
| Joint or staged training | ContextHands T3: joint .276, staged .991. FUSION T2: fingertip error .59 against 1.23 cm. For "carrier first": Kimodo T1, end-effector error 10.19 -> 3.09 cm, FID 1.65 -> 1.85 | Train all streams together. Wrist path first inside one model only if hand position drifts | A / C |
| Generative or regression decoder | EMAGE T6: regression diversity 8.31, real 13.07. DisCoRD T3: static jerk .284 -> .077 with a generative decoder | Generative decoder. Regression output may serve as a starting point (`C_flow_and_tts.md` 2.2), not as the result | A; smaller for us, a plan is more informative than speech |
| Regression as an *added* objective | GHM T9: wrist orientation error 30.8 -> 21.0 deg, joint error 74.4 -> 66.5 mm; finger diversity 19.5 -> 7.8 | Worth a test, because palm orientation is one of our failures and the plan already fixes the variant. Watch diversity | B (hands, weak condition) |
| What the decoder is given | DC-Motion T5, R@1: plan only .309, text only .492, both .528. HandMDM T3: description of the variant performed 21.7, random variant 18.8. KATok T6: pacing from content .033, from text .067 | Plan **and** sentence; plan names the variant, not only the gloss; the duration step sees the glosses | B |
| Noise levels in training | PASPA T4: 5.22 -> 4.45 with more low noise. GestureLSM T2c: 5.05 -> 4.09. Against: RawMo and image models train mostly on high noise | Start with low noise (logit-normal, mean -1 on the noise fraction), test the opposite. Do not copy a schedule from text-to-motion | A, contested (8.7) |
| Condition dropout and guidance | PASPA T5: dropout alone 4.45 -> 3.94 without losing diversity; guidance 3.94 -> 3.88 | 10% dropout; guidance about 1.5 in the middle of the trajectory only | A |
| Whole sentence or autoregressive | FID or FGD, whole sequence first: CMDM T4 .071 / .068; ACMDM T A5 .101 / .111-.117; GestureLSM T2d 4.13 / 4.23. Jerk at joins between segments: .72 / .42 (CMDM) | Whole sentence at once. Causal only if signs are generated in pieces | B |
| Frame differences or absolute pose | RMG Fig. 3b: differences worse. Against: 3DGesPolicy T3, with noise prediction | Absolute pose | B |
| Size | HandX T2: 39M best, 261M worse (54 h). CMDM T10: most of the gain at 38M. PASPA 65M | 30-65M parameters | B |
| Reward or recogniser fine-tuning | MotionRFT T4, T10: +.054 R@1 on its own metric, +.4 points on an independent one. Diversity always falls | Last step; judge with a recogniser that was not the reward | B, no hands |
| Metrics | OmniMotion-X T6: whole-body FID better while hand FID is worse. DisCoRD: correlation with raters, static jerk .48, joint error .18 | Report hands separately, palm angle error, static jerk, diversity as a share of real. Never select by joint error or DTW alone | B |

---

## 8. Answers to the decision questions

### 8.1 Raw motion, latent or discrete tokens? Does the answer differ for hands?
- **Body: no clear winner any more.** About 14.6k clips (HumanML3D), across papers: raw .028/.584 (RawMo), discrete .033/.552 (KATok), latent .051/.533 (MoLingo) on the 67 evaluator (FID / R@1). On the 263 evaluator the lowest FID is a latent (MoRAE .0253) and the best text match is raw (RawMo .615).
- **More data favours raw**: on MotionMillion RawMo reaches R@1 .900, MotionStreamer .823, MoMask .737 (T7, all retrained).
- **Hands: the answer is different. Codes lose what a handshape needs.** Continuous wins by 31% FGD (GestureFAR), by a factor of 3 in hand Frechet distance (ContextHands, whole models compared). The best codebook leaves 37 mm hand error (HumanTOMATO T2). Codes separate handshapes at chance level (2.8).
- Raw against continuous latent *with hands* has **no controlled test**. Published scores are close (section 1). Sign papers that compare them favour latents, but may have used the velocity target for raw pose (`D_latents.md`, section 9).
- With a sign plan, the main advantage of tokens (a language model can write them) is gone.

### 8.2 Which coordinates to generate, and where to measure the loss?
- **Generate** 6D rotations; global frame for the arm chain and wrist; no positions or velocities.
- **Measure** the loss on the 6D values *and* on joints after forward kinematics, at moderate weight.
- **Hands.** Position losses only see an orientation if something sits off the axis. In 22-joint body skeletons palm orientation is invisible; in ours the knuckles show it, so weight them, and do not align the hand before the loss.
- **Recovering rotations from joint positions: avoid it.** Retrieval with rotations recovered by analytic inverse kinematics falls from 64.2 to 14.3 (MotionRFT T18). SMPLify needs about 60 s per 10 s clip and jitters (MotionStreamer App. E). HandX, which generates positions, needs a separate hand-model fit. Twist is lost each time.
- Limit: nobody reports wrist or palm orientation error for local against global rotations, or for a decoded-pose or anchor loss. The only related number is GHM T9: an added regression objective lowers it from 30.8 to 21.0 deg. The rest has to come from us.

### 8.3 Part or joint tokens with spatial attention, against one token per frame
- **Parts: clear gains**, with time-aligned conditions: TalkFlow 13.21 -> 5.24, EMAGE 9.79 -> 7.40, GestureLSM 8.23 -> 4.09 for attention between parts. With captions: SALAD .433 -> .076.
- **Joints: mixed.** ContextHands wins with joint tokens inside a hand. MoGenTS gets worse until masking, positions and attention are adapted to them (.194 -> .033). PoseRieFlow: parts better on error (111.6 against 114.1 mm), joints slightly better on FID (.926 against .942).
- Recommendation: 4 streams; joint tokens only inside the hands, as a second experiment.

### 8.4 Clean pose, velocity or noise; loss weights; FK losses
- **It depends on the coordinates.** Raw rotations on a straight path: clean pose (four controlled papers). Joint positions: velocity (ACMDM T1, Back to Basics T1). Small latents: velocity (SALAD: .076 against .111). Rotations on their own manifold: both work, clean pose still better (DirectMotion T4). Noise prediction is worst for raw rotations and mixed features (RawMo, MARDM) and in SALAD's latent; only on joint positions does it keep up (ACMDM).
- **Weights.** Learned noise-level weights 6.35 -> 5.61, keeping FK losses from driving them -> 5.22 (PASPA T4).
- **Losses on the decoded pose** help wherever they are isolated: FGD -13% (GlobalDiff, structure terms on top of joint positions), FID -20% (image-diffusion paper, best weight .25), -35% (Back to Basics T3), FGD -45% (TalkFlow, end result after sampling). Kimodo, FUSION, PASPA and ContextHands use them without a test. "Velocity loss provided negligible benefit" (EMODY).

### 8.5 What reduces regression to the mean, measured?
1. A generative decoder instead of regression: diversity 64% of real -> about 100% (EMAGE T6, several changes together); static jerk .284 -> .077 (DisCoRD T3).
2. Global rotations: diversity 78 -> 109% of real (GlobalDiff T2).
3. Separate streams: 66 -> 88% of real (TalkFlow T2: 8.67 -> 11.48 of 13.05).
4. For hands given the body: a probabilistic instead of a deterministic context (1.127 -> .276) and an auxiliary hand target (1.295 -> .276), ContextHands T2.
- **Lowers diversity:** an added regression objective (finger diversity 19.5 -> 7.8, although accuracy rises) and every reward-tuning method. Selecting checkpoints by joint error favours the same direction (DisCoRD: joint error gets worse, 29.5 -> 33.3 mm, while motion becomes livelier).
- Condition dropout improves FGD and keeps diversity (PASPA T5), but diversity was already at the level of real motion there, so it is no evidence for a cure.
- **Time alignment alone does not cure it** in co-speech motion. The loss should be smaller with a sign plan, but no paper measures that.
- Diversity scores can miss the damage (MotionStreamer T4) or reward jitter (EMODY: 24.6, twice real). Read them together with static jerk and hand metrics.

### 8.6 Large-scale pretraining, reward tuning, and what is released with hands
- **Pretraining buys coverage more than quality.** HY-Motion T3-4: 3,000 h raise instruction following 3.05 -> 3.20; quality is as good from 400 clean hours.
- **Reward tuning** moves metrics close to the reward a lot and independent ones little (53.98 -> 54.42%); diversity falls. No paper tunes hands.
- **Released with hands:**

| What | Contents | Use for us | Catch |
|---|---|---|---|
| [GlobalDiff](https://huggingface.co/X-Zhang/GlobalDiff) | two generators, rotation VAEs, code; SMPL-X body, hands, face | the only usable starting weights found: hand and torso stacks in global 6D; replace the speech input by the plan (untested) | gestures, not signs; no licence granted, BEAT2 and SMPL-X terms |
| [HandX](https://github.com/handx-project/HandX) | 54 h two-hand data, code | hand dynamics | no generator weights |
| [MOTIF](https://arxiv.org/abs/2612.28923) | 65.7 h body + optical fingers in SMPL-X | pretraining data for arm-hand dynamics | CC BY-NC 4.0; no signs |
| [HandMDM](https://arxiv.org/abs/2508.15902) | 1.3M sign clips with text, model | would fit best | release **not confirmed** |

- No hands: Kimodo, HY-Motion. Only announced: ContextHands, GHM. No released model generates signs from text in this branch.

### 8.7 Contradictions, and how I read them
| Conflict | Reading | Certainty |
|---|---|---|
| Raw 6D is worst (GestureLSM T3c, DC-Motion T4) or among the best (PASPA, GlobalDiff, RawMo) | GestureLSM predicts velocity and has no FK loss; the others predict the clean pose. DC-Motion does not describe its raw variant | likely; never crossed in one paper with hands |
| Velocity wins (ACMDM) or loses (DirectMotion) | positions against rotations; both appear in one table in Back to Basics T1 | good, small dataset |
| Train on low noise (PASPA, GestureLSM) or on high noise (RawMo; image models, `C_flow_and_tts.md` 3) | Median noise fraction .27 and .35 against .92 (my calculation). With a caption, content is decided at high noise; with an aligned condition it is given and detail decides | **open**; test both |
| Frame differences help (3DGesPolicy) or hurt (RMG) | 3DGesPolicy uses noise prediction, which fails on absolute raw poses anyway | likely |
| Splitting into parts hurts coordination (3DGesPolicy, introduction) | asserted, not tested; every controlled test shows a gain once parts exchange information | good |

### 8.8 The decoder I would build from this branch (my synthesis; nobody has published it for signs)
1. Output 41 x 6D (global for collar to wrist) + 10 expression values; whole sentence at once.
2. Four streams, 30-65M parameters, attention between streams within a frame, then over time; each stream sees the full noisy pose.
3. Per frame: gloss variant, position inside the sign, distance to its borders. Sentence by cross-attention.
4. Clean-pose prediction; 6D loss + unaligned positions of elbow, wrist, knuckles and fingertips at moderate weight; 10% condition dropout.
5. Choose checkpoints by hand Frechet distance, palm angle, diversity as a share of real, and recognition; not by DTW.

Three tests the literature does not answer, in this order:
- (a) raw global 6D against the existing part-wise latent, same plan and same size;
- (b) training mostly on low against mostly on high noise;
- (c) finger rotations global against relative to the wrist.

---

## 9. Search log, unread papers, and what could not be verified

**Searches (web search, December 2026):** whole-body text-to-motion 2026; text-to-motion October, November, December 2026; reward fine-tuning for motion; co-speech SMPL-X flow matching 2026; motion foundation model with fingers; SMPL rotations from joint positions, twist; over-smoothing with hands; HY-Motion successor with hands; Kimodo SMPL-X licence; HandMDM code release; CMDM; motion-representation study; hand branch conditioned on the body, cascaded against joint. The last one found no paper with that exact ablation; ContextHands T3 and FUSION T2 are the closest.

**Could not be verified**
- HandMDM: project page timed out twice; no repository found. Release unknown.
- GlobalDiff weights: model card read, files not downloaded or run.
- HandX licence type: not stated in the text I could read.
- Size of the one-speaker BEAT2 subset: not given in any of these papers (60 h over 25 speakers in total).
- arXiv search interface refused requests (HTTP 429); web search was used instead, so very recent papers may be missing.
- Three sources with key numbers are anonymous submissions under review (DirectMotion, GHM, MoGeFi).
- Most ablations are single training runs. The +- in text-to-motion tables usually means repeated sampling from one model. RawMo repeats its prediction-target tables over three seeds.

**Downloaded, not read:** MotionMillion (2507.07095), ViMoGen (2510.26794), Reconstruction-Anchored Diffusion (2601.14788), Unified Number-Free T2M (2603.27040), DanceHMR (2605.18102), MMotion (2611.33819), MotionODE (2611.33826), ALV (2611.37854).

**Seen only as a title, abstract or search result; nothing above relies on them:** DuoGesture (2605.26236), a dual-stream co-speech DiT (2601.04236), LiveGesture (2604.10927), StreamTalk (2608.01643), BRIC (2511.20431), MoCapAnything V2 (2604.28130), Learnable SMPLify (2508.13562), ARTS (2410.15582), FloodDiffusion 2 (2609.33167), ExMR (2610.26213), LG-Tok (2602.08337), ParTY (2603.09611), FrankenMotion (2601.10909), Event-T2M (2602.04292), STRIDE (2609.32462), ETA-Motion (2610.38259), OMG (2606.10340), MotionCraft (2407.21136), SeMoCo (2608.24334), DPoser-X (2508.00599), MotionPCM (2501.19083), ScaMo (2412.14559), FlowCoMotion (2604.11083).
