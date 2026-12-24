# Branch D: latent spaces and representation learning for motion and sign

Question of this branch: which latent makes *generation from text* succeed and keeps handshape, palm
orientation, place of articulation and two-hand relations. Written 2026-12-23.

Conventions
- "Read" = I read the paper text myself (PyMuPDF extraction of the PDF, saved in `outputs/literature/`). "Abstract only" is marked.
- "Same generator" = the authors keep the generator fixed and change only the latent. Only these rows are controlled evidence.
- BT = back-translation BLEU-4. Two back-translators on the same motion can differ by a factor of 3-5, so BT is comparable only inside one table.
- PHX = PHOENIX-2014T, CSL = CSL-Daily, H2S = How2Sign.
- "Inference" marks my own reasoning, not a claim of the paper.

## Bottom line
1. For a system with an explicit sign plan: **continuous part-wise latent, supervised in pose space through its decoder; raw pose with a clean-pose target as the control arm; no discrete tokens** (section 9, with the evidence against it).
2. Changing the latent mostly moves realism. Text match moved with word-level alignment (a few BLEU points at most) and part structure (+.02 to +.04 R@3 on body motion), and as much or more with changes in the generator.
3. JEPA latents, JEPA alignment and masked pre-training give no advantage over a plain autoencoder in our own controlled tests (joint error only; recognisability was not scored). The 13% system is not a controlled test of the latent.
4. In raw space the prediction target matters: velocity gives 2.5× real jerk, the clean pose 1.7×, and 1.3× with logit-normal time sampling (2.12). Both sign papers that rejected raw pose used the velocity target.
5. No paper found measures palm orientation, place of articulation or two-hand relations of generated signs separately.

---

## 1. Sign tokenizers and sign latents

### 1.1 LaCRoS, "What's in a Sign Token?" (9 Dec 2026) — the most controlled comparison found
[arXiv 2612.15280](https://arxiv.org/abs/2612.15280). Read: whole paper (no appendix in the PDF).

- Features: SMPL-FX (SMPL-X body + FLAME face), 25 fps. Four channels: body, left hand **with its wrist**, right hand **with its wrist**, face.
- Tokenizer: 5-frame segments (0.2 s), per-segment MLP + 4 cosine bases, no temporal context in the encoder; dilated-conv decoder. One coarse code + 2 residual levels per channel; codebooks 96/192/192/128; lookup in 8-D by cosine similarity. Quantizer dropout: decode from the coarse code alone with p = .75.
- Losses: smooth-L1, commitment, FK loss on elbows and wrists, and a contrastive word-alignment loss **on the coarse codes only**. Targets are the frozen *input* embeddings of Llama 3.2 for the content words, as an unordered bag. No gloss, no text encoder.
- Generator: Llama writes the coarse codes; a 9.1M-parameter decoder adds the two refining levels.

Same generator (Llama-1B), same 3D data, same scorers, all tokenizers retrained by the authors (Table 1; Uni-Sign BT, ASL / CSL / DGS):

| Tokenizer | Generation BT | BT of its own reconstruction (Table 3) |
|---|---|---|
| Ground truth | 12.5 / 22.7 / 19.0 | – |
| SOKE (3-stream VQ) | 1.51 / 2.48 / 6.08 | 2.18 / 3.62 / 6.41 |
| M3T (4-stream FSQ) | 1.53 / 2.41 / 5.68 | 4.02 / 7.73 / 9.74 |
| SeRV (whole-body RVQ + text alignment) | 1.62 / 2.82 / 9.20 | 2.68 / 5.86 / 10.2 |
| LaCRoS-1B | 2.36 / 7.00 / 11.0 | 7.12 / 15.9 / 15.5 |
| LaCRoS-3B + pre-training on 1.55M clips | 4.71 / 11.9 / 13.5 | – |

- M3T reconstructs about twice as readably as SOKE on ASL and CSL and generates the same. So better reconstruction from FSQ did not become better generation.
- All four discrete tokenizers lose a lot at reconstruction (best 15.9 of 22.7 on CSL). For these discrete codes reconstruction *is* a bottleneck, unlike our continuous codec (72.1 vs 72.2% recall).

Ablations (Table 4, LaCRoS-1B, generation BT ASL / CSL / DGS):

| Change | Reconstruction BT | Generation BT |
|---|---|---|
| full model | 7.12 / 15.9 / 15.5 | 2.36 / 7.00 / 11.0 |
| no alignment loss | 6.75 / 16.0 / 14.9 | 1.79 / 5.99 / 10.4 |
| SeRV's alignment loss instead | 6.60 / 15.8 / 15.4 | 1.70 / 6.68 / 10.9 |
| wrist moved to the body channel | 4.98 / 12.7 / 13.9 | 2.15 / 6.89 / 11.7 |
| 4 refining levels | 7.70 / 17.7 / 15.6 | 2.04 / 7.11 / 10.8 |
| 8 refining levels | 8.13 / 18.2 / 15.9 | 1.95 / 5.53 / 9.63 |

- Cumulative build-up: adding "wrist in the hand channel" before the FK loss gave +.03 / +2.35 / +1.40; with the FK loss present the placement matters less (rows above).
- More levels reconstruct better and generate worse. Alignment changes generation (+.6 to +1.0 BLEU-4) and not reconstruction.
- Segments cut at sign boundaries or learned gain nothing: mean BT 6.50 and 6.01 against 6.65 and 7.08 for fixed segments (§3.2).
- A constant mean pose has among the lowest DTW errors (Tables 1-2) and back-translates to zero.
- User study: 10 participants, preferred in 74% of comparisons. The paper does not say they are Deaf or fluent.
- Limits: one training run per row; the baselines are the authors' reimplementations (M3T and SeRV have no released code).

### 1.2 SIGNTOK (v2, 23 Nov 2026) — continuous latent aligned to words
[arXiv 2611.23944](https://arxiv.org/abs/2611.23944). Read: main paper, 10 pages. The supplement (seeds, mask ratio, reconstruction errors) is not in the PDF.

- Masked autoencoder over frames: 50% of the frames dropped before the encoder, 8-layer encoder with d = 256, 3-layer decoder. One latent per frame, no temporal stride, no part factorisation. No KL is described.
- Training-only heads: velocity/acceleration of masked frames; sentence head (pooled latent to pooled mBART state, cosine); word head (8-frame windows matched to **non-contextual** mBART input embeddings with a learnable null word; symmetric InfoNCE; the same sentence by another signer counts as a positive).
- Generator: SignFlow, unchanged, 25 Euler steps.

Same generator, only the space changes (Table I; BT with two scorers, S = SignSparK's model, U = fine-tuned Uni-Sign):

| Space | CSL S / U | PHX S / U | H2S S / U |
|---|---|---|---|
| Ground truth | 6.89 / 23.29 | 15.00 / 8.61 | 3.53 / 11.75 |
| Pose, no latent | 4.60 / 4.73 | 15.07 / 7.12 | 1.68 / 1.36 |
| Fauré VAE (reconstruction only) | 4.33 / 5.22 | 15.01 / 6.86 | not run |
| SOKE latent before quantisation | 0.00 / 0.06 | 0.59 / 1.24 | not run |
| SIGNTOK | 5.99 / **8.14** | 18.07 / 6.79 | 2.87 / 2.93 |

- Ablation with scorer S (Table III, CSL / PHX / H2S): MAE without a text head 5.26 / 16.28 / –; + sentence head 5.53 / 17.03 / 2.73; + contextual tokens 4.93 / 17.72 / –; word head 5.99 / 18.07 / 2.87.
- Organisation (Table II, CSL): nearest neighbour is the same sentence by another signer: raw pose .023, SOKE .090, VAE .070, MAE .058, sentence head .185, contextual .349, word head .815.
- Pose-space generation is jittery: jerk 3.70× (CSL) and 3.83× (PHX) of real motion, against 1.49× and .71× in the latent (Table III).
- Joint errors are about equal between spaces; hands stay 31% above the between-signer level on CSL.
- **Confound**: the generator, SignFlow, regresses a velocity. SIGNTOK does not say so; the same first author describes it in [2611.33818](https://arxiv.org/abs/2611.33818) (§1 and §3.1, the only parts I read). With a velocity target raw motion has 2.5× real jerk even on body data (2.12), so the pose baseline is handicapped by the recipe and not only by the space.
- Limits: single runs. PHX is inconclusive (scorer S puts generated above ground truth; scorer U does not improve). The text says the MAE without a text head is "a worse generation space than the poses", but that rests on joint error only: its BT is higher (5.26 vs 4.60; 16.28 vs 15.07).

### 1.3 SEEL (25 Nov 2026) — tokenizer trained through the generator
[arXiv 2611.33588](https://arxiv.org/abs/2611.33588). Read: whole paper with appendix.

- SOKE's tokenizer (3 streams, stride 4, codebooks 96/192/192, 512-D) and a Qwen3-0.6B masked-diffusion generator. SOKE's SMPL-X data (133-D).
- GET: gradients of the *generated* motion error flow through the frozen generator into the encoder, using codebook expectations instead of straight-through. REG: soft targets for the generator from decoded motion errors.
- Table 2 (CSL), same architecture. SiCLIP R@1: two-stage 31.49; naive end-to-end 30.58; REG only 36.64; **GET only 37.47**; both 41.84. DTW-JPE hands 9.27 / 9.85 / 8.17 / 7.98 / 7.36. MPJPE 43.54 / 45.95 / 43.54 / 40.19 / 38.62.
- Same order on H2S (27.21 → 34.20 GET → 36.05) and PHX (51.81 → 58.45 → 62.46) (Tables S2-S3).
- FSQ instead of VQ (Table S6): R@1 33.15 vs 31.49 in the two-stage setting, and equal after GET+REG (41.92 vs 41.84). Fixing codebook collapse alone gives little.
- Signer rating (6 professional CSL signers, 1-10): real video 9.20, ground-truth motion 8.50, SEEL 7.20, MaDiS 6.13, SignSparK 5.17 (Fig. 6).
- Limits: no BT; the SiCLIP scorer comes from the same group; one seed.

### 1.4 SRVQ (v2, 8 Nov 2026) — semantic first level with gloss segments
[arXiv 2611.06781](https://arxiv.org/abs/2611.06781). Read: whole paper with supplement.

- 133-D SMPL-X at 25 fps; body+face, left, right hand separately; stride 4; 6 RVQ levels of 512-D (codebooks 96 body, 256 per hand). Level 0 is aligned to words (LaBSE) and to **frame-level gloss segments** (Spoken2Sign labels). Two 8-layer masked transformers.
- Same generator (Table 2, retrieval R@1 CSL / PHX): no alignment 72.96 / 52.96; text only 75.60 / 58.88; text + gloss 82.31 / 70.25. SOKE scores 51.96 / 24.14, so most of the gain over SOKE comes from the generator and its word-level conditioning, not from the aligned tokenizer. Word tokens instead of one sentence vector: 75.34 → 82.31 and 41.28 → 70.25 (Table 4).
- BT against SOKE (Tables 7-8, two scorers): PHX 7.05 → 13.47 and 7.90 → 16.39; CSL 4.33 → 5.97 and 5.50 → 7.42. No BT for the ablation rows.
- **The retrieval metric is not a recognisability measure.** Real motion scores 87.0 / 71.0, the tokenizer's reconstruction of real motion 85.97 / 64.49, generated motion 82.31 / 70.25. Replacing the predicted level 0 by the true level 0 *lowers* R@1 to 74.15 / 53.43 (Table 13).
- Level 0 alone has the best joint errors (6.296 vs 6.787 body, CSL). Cutting the last 50% of the frames improves DTW (Table 6).
- Hand codebooks are almost fully used at every level (Table 14). Gloss-boundary noise of ±4 frames costs 1.7 points; 20% gloss dropout costs 4.8 (Table 11, CSL).

### 1.5 SeRV (v2, 13 Oct 2026) — RVQ with sentence and token alignment
[arXiv 2609.05742](https://arxiv.org/abs/2609.05742). Read: whole paper with appendix.

- Whole-body RVQ, 3 levels × 512 codes, 512-D, stride 4, no face. T5 sentence vector aligned to level 0, T5 token states to the full latent.
- Same generator (Tables 4, 8): RVQ → SeRV: H2S BT 2.89 → 3.67, OpenASL 3.90 → 4.82; hand DTW-JPE 9.63 → 9.16 and 11.95 → 11.10. Reconstruction also improves (hands 6.85 → 6.13 mm).
- Alignment weight matters: .0005 reconstructs better but generates worse; .05 hurts both (Table 9).
- Replication by another group (LaCRoS Table 1): clear gain over SOKE's tokenizer on DGS (9.20 vs 6.08), almost none on ASL (1.62 vs 1.51) and CSL (2.82 vs 2.48).
- The authors list missing supervision of handshape and palm orientation as a limitation.

### 1.6 SR-RVQ / Uni-SLTP, "Bridging the Gap" (10 Aug 2026) — CTC on the first level
[arXiv 2608.09045](https://arxiv.org/abs/2608.09045). Read: whole paper.

- 133-D SMPL-X; one whole-body stream; stride 4; 3 levels × 512. Level 1 gets gloss CTC + text contrast and **no gradient from reconstruction**; levels 2-3 carry detail.
- Table 4 (PHX; WER of level-1 codes / translation BLEU-4 / hand PA-MPJPE): reconstruction-only VQ – / 4.08 / 4.38; semantic-only VQ 27.65 / 26.76 / 14.94; both losses on one codebook 44.61 / 13.97 / 6.84; SR-RVQ 28.63 / 25.75 / 4.69. One codebook cannot do both jobs; a split can.
- Generation: depth 1 → 3 raises BT from 8.64 to 11.94 (Table 8). Dropping the semantic level at generation costs little joint error (Table 5: hands 1.76 vs 1.72).
- **Gap: no BT for generation with a reconstruction-only tokenizer and the same generator.** So the paper does not show that CTC supervision improves generation.

### 1.7 M3T (v2, 2 Sep 2026) — FSQ per part
[arXiv 2603.23617](https://arxiv.org/abs/2603.23617). Read: main paper and ablations.

- SMPL-FX; body, shared mirrored hand encoder, face; stride 4; FSQ with 3 channels and codebooks 100/150/216; parts trained separately.
- Table 3, same recipe, VQ → FSQ: codebook use 67.3/72.5/78.8% → 96.4/98.1/99.0%; error body 20.67 → 16.11, hand 5.61 → 4.94, face 1.35 → 1.18 mm.
- Frozen tokens on NMFs-CSL (signs that differ only in the face): 58.3% vs 49.0% for the best pose model without large pre-training (Table 4). Face detail survives FSQ.
- An auxiliary sign-to-text loss in the generator raises BT from 1.58/4.74/10.16 to 1.72/5.80/10.58 (Table 2).
- The authors report that fast finger movement and fingerspelling suffer from 4× temporal downsampling, and that hands drift to the centre of the body.
- No VQ-vs-FSQ comparison for generation; LaCRoS (1.1) and SEEL (1.3) supply it: no real difference.

### 1.8 SignGPT (2026) — body-to-hand conditioning
[arXiv 2609.21709](https://arxiv.org/abs/2609.21709). Read: main paper.

- 230-D joint **positions** (chosen because local rotations hide relations such as finger-to-nose) + 10 expressions; body+face, left, right hand VQ (128/256/256), stride 4; hand quantisation is conditioned on the quantised body.
- Table 5 (PHX, MPJPE): one codebook 45.5 → part-wise 26.7 → + dilated TCN 24.5 → + finger position and angle losses 21.7.
- Aligning pooled codes to the pooled sentence embedding does almost nothing: DTW 4.36 → 4.32, translation BLEU-4 22.95 → 23.56 (Table 6). Compare the word-level results in 1.1 and 1.2.

### 1.9 A2V-SLP (12 Feb 2026) — part-wise VAE
[arXiv 2602.11861](https://arxiv.org/abs/2602.11861). Read: whole paper.

- 178 keypoints; per-frame MLP VAE, 80-D per frame (body 8, each hand 28, face 16); β = 1e-6; hand loss weights 10-14×. A regression transformer predicts mean and variance.
- Same generator (Table 1, PHX dev, BT; GT 12.74): one shared latent 7.38, part-wise 8.05. Small gain, one run.
- Local attention (3 frames) in the generator matters more: 8.05 → 11.59 (Table 2).

### 1.10 Fauré et al., impact of VAE design (22 Jun 2026)
[arXiv 2606.22959](https://arxiv.org/abs/2606.22959). Read: whole paper.

- PHX, 178 keypoints, 64-D per frame (10 arms, 24 per hand, 6 face), β up to .1, a fixed latent-diffusion U-Net. Four VAEs.
- Reconstruction does not predict generation: BaseVAE has twice the joint error of FactorVAE and the same BLEU-1 (30.37 vs 30.43). BLEU-4 correlates with latent velocity (|r| = .94) and effective dimension (.82), joint error .66 (Figs. 5-6).
- Fully separate latent distributions per part (FactorVAE) generate worse than the same network with one joint distribution (MultiObjVAE, the best); the authors blame lost coordination between parts. The face latent collapsed.
- Limits: four points, one seed, BLEU-4 range only about 9-10.

### 1.11 SignFML (7 Dec 2026) — latent against raw pose, and a translation-feature loss
[arXiv 2612.11238](https://arxiv.org/abs/2612.11238). Read: main paper.

- PHX, 178 keypoints (534-D); transformer AE to 256-D per frame, no temporal stride; flow matching; 100 function evaluations.
- Table 2 (BT; GT 12.78): full 12.58; **raw pose instead of the latent 9.00**; **without the feature loss from a frozen sign-translation encoder 6.89**.
- Table 4: the full model keeps its score under two independently trained scorers (12.96, 12.42; GT 13.88, 14.45). The paper says the ablation also transfers, but gives no numbers for the ablated model there.
- Generated WER is better than ground truth under the training-family scorer (81.51 vs 85.77): the metric is close to saturated on PHX.
- The raw-pose ablation uses velocity prediction, the wrong target for raw poses according to 2.12.


### 1.12 SOKE's decoupled tokenizer (CVPR 2025)
[arXiv 2411.17799](https://arxiv.org/abs/2411.17799). Read: main paper.

- SMPL-X, 133-D per frame; three VQ streams (body+face, left hand, right hand), stride 4, codebooks 96/192/192, 512-D.
- Table 4, generation DTW PA-JPE body / hand (H2S; CSL; PHX): one whole-body VQ 9.49/3.56; 9.22/3.35; 8.03/3.23. Body + both hands 7.99/3.13; 6.93/2.85; 6.24/2.18. Body + left + right 6.82/2.35; 6.24/1.71; 4.77/1.38.
- Limits: only DTW joint error, which a mean pose also scores well on (1.1); the split also adds codes per step, so capacity and factorisation are not separated.

### 1.13 MaDiS (v2) — predicting codebook embeddings of masked tokens (a JEPA-like loss inside the generator)
[arXiv 2601.19577](https://arxiv.org/abs/2601.19577). Read: main paper.

- SOKE's tokenizer, masked-diffusion language model. Table 2 (CSL, SiCLIP R@1, cumulative pre-training losses): none 31.49; + sign tokens 33.01; + text 34.76; + latent-space prediction 35.96; + physical-space loss 38.61.
- Five professional signers: 6.9 against SOKE 4.6; ground-truth motion 8.4. DTW agrees with the signers less well than SiBLEU and SiCLIP (Fig. 7b).

### 1.14 BLANC (16 Oct 2026) — different strides for body and hands
[arXiv 2610.24109](https://arxiv.org/abs/2610.24109). Read: main paper.

- Separate VQ-VAEs with **stride 4 for the body and stride 2 for the hands**, because hands move 2.47× (linear) and 2.18× (angular) faster than the body.
- Reconstruction PA-MPJPE body / hands (Table 2): PHX SOKE 25.63/4.66 → 15.48/4.37; CSL 21.56/3.41 → 11.80/3.06.
- BT of reconstructions (Table 10): PHX ground truth 13.36, SOKE 11.04, BLANC 12.49; CSL 7.35, 5.55, 6.21.
- The effect of the hand stride on *generation* is not isolated.

### 1.15 VQ-ASL, "Phonological Representation Learning for Isolated Signs" (5 Sep 2025) — streams per phonological parameter plus phonological labels
[arXiv 2509.04745](https://arxiv.org/abs/2509.04745). Read: main paper.

- 2D keypoints of isolated ASL signs (Sem-Lex, 3,149 signs, 41 signers); transformer VQ-VAE, 30 latent vectors of 32-D per clip, 200 codes. Streams: each hand relative to its wrist, each wrist path, face relative to the nose, body. Left and right hand share a codebook. Extra supervision: for signs with an ASL-LEX label, the quantiser is sometimes forced to the code reserved for that handshape, location or movement.
- Table 2, reconstruction MSE on unseen signs: baseline .058; labels .055; streams .046; both .041.
- Table 3, probes on the frozen codes, unseen signs (sign identity MRR / phonological feature MRR): baseline .381/.488; **streams alone .372/.475 (worse)**; labels alone .435/.565; both .452/.583.
- So part streams improve reconstruction and do not by themselves make the code more sign-specific; the phonological labels do. No generation from text is tested.

### 1.16 Phonology-guided sign motion generation (29 Mar 2026) — no latent, phonology in the condition
[arXiv 2603.17388](https://arxiv.org/abs/2603.17388). Read: main paper.

- Isolated signs (ASL3DWord, 103 glosses), 43 upper-body joints in 6D (258-D), 60 frames, **no latent**, clean-sample prediction, 4-layer transformer. Classifier accuracy .838 against .758 for the CVAE SignAvatar (ground truth .755, so the classifier rewards typical motion) (Table 1).
- Adding 8 ASL-LEX attributes to the gloss text: CLIP accuracy .838 → .794 with natural-language attributes, .201 with symbolic ones; T5 .496 → .546 (Table 2). Phonology as extra *text* is not a reliable gain.
- Variance of the generated hands is 1.26-1.47× real for the diffusion model, .50-.62× for the CVAE (Table 3).

---

## 2. Motion latents for text-to-motion (body, no hands unless stated)

### 2.1 MoRAE (v2, 15 Nov 2026) — representation autoencoder for motion
[arXiv 2607.29180](https://arxiv.org/abs/2607.29180). Read: whole paper with appendix.

- HumanML3D 263-D and KIT-ML; 22 joints, **no fingers**. One token per frame. Motion-JEPA teacher (8 layers × 768, EMA, 30% of joints masked over all frames, smooth-L1 to normalised teacher features); a compressor maps to 32-D per frame (MSE + 1e-4 KL); DiT-M, CLIP sentence condition, 5 RK4 steps.
- Same generator, only the latent changes (FID, HumanML3D, Table 3): AE .0349, VAE .0383, JEPA .0253; MAE with the same mask .0402 (Table S2). Uncompressed 768-D features .3970; 16-D .0501; 32-D .0253; 64-D .0262 (Table 2).
- **Text matching does not improve.** R-Top1: MoRAE .520, MAE .5215, MoMask .521. SALAD .581, MotionHiFlow .563 and MoGeFlow .589 are higher.
- The FID gain depends on the number of sampling steps (Table S1): at 12 RK4 steps a VAE with KL 1e-3 reaches .0338 and MoRAE .0395.
- What the JEPA latent drops (Tables 1, S4, S5): action probe raw 70.9, AE 77.8, VAE 78.8, JEPA 82.1; the error on the part of a joint that other joints predict is equal (.108-.111), but the error on the joint-specific residual is .690 against .556 for AE and VAE.
- The lowest-variance quarter of the latent has 7.2× the normalised recovery error of the rest (§4.4). Whitening the latent raises FID (.0253 → .0411) and leaves R-Top1 (.516 → .520, Table S13).
- Inference: handshape is mostly joint-specific residual, so this objective pushes it into the directions the flow recovers worst. The paper cannot show this because it has no hands.

### 2.2 MoLingo (v3, 13 Jul 2026) — frame labels as semantic alignment
[arXiv 2512.13840](https://arxiv.org/abs/2512.13840). Read: whole paper.

- 16-D latent, stride 4, masked autoregressive rectified flow.
- Same generator (Table 2, FID / R-Top1): VAE .049/.528; AE .051/.533; AE + cosine alignment to frame-level BABEL labels **.066/.544**. So alignment gives +.011-.016 text match and costs FID.
- Alignment strength (Table 3): weight .1 → R1 .518-.527; .01 → .524-.529; .001 → .535-.544. InfoNCE instead of cosine: .523 with FID .129.
- Larger latent dimension (16 → 128) is worse (Fig. 5).
- Text conditioning matters more: CLIP vector through AdaLN → T5 tokens through cross-attention, R1 .500 → .533.

### 2.3 DiMoT, "Improving the Diffusability of Motion Tokenizer" (6 Nov 2026)
[arXiv 2611.10160](https://arxiv.org/abs/2611.10160). Read: whole paper.

- VAE with 16 latent tokens × 32-D per sequence; fixed diffusion backbone; InterHuman, Inter-X (SMPL-X with hands), HumanML3D.
- The encoder is fine-tuned with a frozen, weak, text-conditioned diffusion critic, weighted by temporal frequency; plus a one-step generative decoder.
- Same generator (Table 2, FID / R-Top3): MLD 5.477/.636 → + critic 5.322/.689; MLD++ 5.046/.688 → + critic 4.967/.746. Inter-X (Table 1): R1 .433 → .450, FID .446 → .335.
- The critic must stay weak (weight .1; .5 lowers R-Top3 to .685, Table 6).
- User study against InterMask: loses text alignment (46.7 vs 53.3), wins overall (52.6). R-precision exceeds ground truth on InterHuman, so that metric is saturated. No seeds.

### 2.4 ACMDM (v2) — raw coordinates against latents
[arXiv 2505.19377](https://arxiv.org/abs/2505.19377). Read: main paper.

- Table 1, same DiT-S with velocity prediction (FID / R-Top1): raw coordinates .121/.502; causal AE .109/.508; causal VAE .115/.504; non-causal AE .150/.502; non-causal VAE .178/.497. The latent changes FID, not text match. In raw space velocity .121, noise .125, clean sample .133.

### 2.5 MotionStreamer — a continuous latent can fail completely
[arXiv 2503.15451](https://arxiv.org/abs/2503.15451). Read: tokenizer tables.

- Table 3, same autoregressive model with a diffusion head (reconstruction MPJPE → generation FID / R@3): VQ-VAE 63.9 mm → 13.226/.824; **plain AE 1.7 mm → 43.828/.463**; non-causal VAE 26.2 → 19.902/.735; causal VAE-type latent 22.9 → 11.790/.859.
- With a frame-by-frame generator an unregularised AE is the worst latent although it reconstructs 13-37× better. With full-sequence flow this does not happen (2.2, 2.4, section 7).

### 2.6 SALAD (CVPR 2025) — joint-group × time latent with word cross-attention
[arXiv 2503.13836](https://arxiv.org/abs/2503.13836). Read: main tables.

- Table 3 (R@3 / FID): full .857/.076; one vector per pose instead of joint groups .816/.433; without word-level cross-attention .778/.274; neither .752/.345.

### 2.7 MotionHiFlow (CVPR 2026)
[arXiv 2604.23264](https://arxiv.org/abs/2604.23264). Read: main tables.

- Table 3 (FID / R1): baseline .074/.511; + word-level conditioning .045/.557; + skeleton-aware VAE .032/.563. Coarse-to-fine time scales .051/.556 → .032/.563 (Table 2).

### 2.8 MoGeFlow (30 Sep 2026) — flow over codebook vectors
[arXiv 2606.11656](https://arxiv.org/abs/2606.11656). Read: main tables.

- Same flow recipe, only the target changes (Table 3b, R@3 / FID): quantised codebook vectors .874/.048 against unquantised encoder latents of the same tokenizer .853/.082; codebook .864/.054 against a matched variational latent .846/.088.
- Part-specific codebooks .874/.048 against a generic RVQ + flow at about the same size .833/.062 and .854/.094 (Table 4). Decoding the flow output directly beats rounding to codes (.048 vs .058 FID).

### 2.9 DisCoRD — a better decoder improves naturalness, not text match
[arXiv 2411.19527](https://arxiv.org/abs/2411.19527). Read: main tables.

- A rectified-flow decoder on frozen tokens: MoMask FID .045 → .032, R1 .521 → .524; T2M-GPT .116 → .095, R1 .491 → .476.

### 2.10 No latent: RawMo, "Back to Raw Motion" (24 Nov 2026)
[arXiv 2611.32793](https://arxiv.org/abs/2611.32793). Read: main paper.

- Raw 263-D features; tokens of 4 frames × 12 body regions plus frame tokens and a refinement head; 45.7M parameters.
- Table 2 (R@1 / FID): .615/.032 against CMDM .588/.068, SALAD .581/.076, MotionHiFlow .563/.032. KIT .488/.118.
- **For a plain transformer the prediction target decides whether raw space works** (Table 1, 3 seeds, FID, all with a velocity-space loss): clean-motion prediction .0350, velocity prediction 8.41, noise prediction 61.8. With RawMo's architecture (region tokens + refinement head) the gap almost closes: .0317, .0355, .0406.
- Without the text-motion alignment loss at high noise R1 falls from .615 to .583 (Table 5). Limits: cross-paper comparison, no hands, and the alignment encoder is trained on the same data as the evaluator.

### 2.11 No latent: DirectMotion, "Low-Redundancy Modeling" (under review, ICLR 2027)
Local file `methods/motion_alignment/docs/papers/` (submission 38995). Read: main paper.

- Root + 6D joint rotations with SO(3) paths, clean-sample prediction, 9.2M parameters. HumanML3D (67-D) FID .046, R1 .548 against ACMDM .058/.522; SnapMoGen R1 .819 against MoMask++ .802.
- Adding redundant features hurts: + positions, + velocity, + contacts gives FID 19.46 → 21.42 → 23.75 → 23.93 (Table 3).
- Table 4 (FID): linear path + velocity target 23.43; linear + clean sample 19.46; SO(3) + velocity 19.97; SO(3) + clean sample 17.48. 6D is the best rotation format (Table 5).

### 2.12 "Less Noise, More Motion" (27 Nov 2026) — raw against latent and the prediction target, same network
[arXiv 2611.38246](https://arxiv.org/abs/2611.38246). Read: main paper and appendix tables 15-20. This is the cleanest raw-against-latent comparison found.

- ACMDM's transformer (39M parameters), HumanML3D and KIT-ML, all nine combinations of prediction (velocity, noise, clean motion) and loss space; 20 evaluation repeats.
- Raw joint positions (Table 2, FID / R-Top1 / jerk; real jerk 48.9): velocity target .149/.499/120.2; **clean-motion target with velocity loss .134/.508/83.0**; noise target 1.118/.457/283.9.
- Usual text-to-motion scores hide the difference: velocity prediction looks equal on FID and R-Top1 but has 2.5× the jerk of real motion. A 5M clean-motion model is smoother than a 130M velocity model (Table 6).
- Same model on three representations (Table 7, FID / jerk):

| Representation | velocity target | clean target | clean target + logit-normal time sampling |
|---|---|---|---|
| raw joints | .149 / 120.2 | .134 / 83.0 | .087 / 62.4 |
| autoencoder latents (stride 4) | .142 / 62.7 | .172 / 66.2 | .571 / 89.9 |
| redundant features | .399 / 52.3 | .513 / 81.1 | .736 / 48.2 |

- So **in raw space the clean target is clearly better; in a latent the two targets are close** (the authors: the gap "disappears", velocity slightly ahead). The raw recipe with the best FID (.087) has a lower R-Top1 (.475), so FID and text match move apart again.
- Table 7 leaves out the best latent cell. In Table 20 noise prediction with a velocity loss reaches FID .082, R-Top1 .507, jerk 63.1. **Best against best, raw space ties the latent and does not beat it** (.087/.475/62.4 against .082/.507/63.1).
- **Text match is the same in both spaces**: R-Top1 raw .499 (velocity) and .508 (clean), latents .508 (velocity) and .513 (clean) (Tables 2 and 20).
- Limits: 22 body joints, no hands.

### 2.13 MotionSpaceFlow (28 Sep 2026) — no latent, scaled noise
[arXiv 2609.34190](https://arxiv.org/abs/2609.34190). Read: main paper.

- Flow matching on raw 263-D features or absolute joint coordinates; one 512-wide token per frame; word-level text in joint attention; clean-motion prediction.
- HumanML3D, 67-D evaluator (Table 1, R1 / FID): 263-D .571/.046, coordinates .566/.038, against CMDM .563/.078, SALAD .552/.124, ACMDM .522/.058. SnapMoGen R1 .910 against CMDM .831 and MoMask++ .802, but FID 16.34 against 14.45 (CMDM) and 15.06 (MoMask++) (Table 2).
- Matched pairs (Table 3, R@3 / FID): clean against velocity target .853/.046 vs .851/.061 (263-D) and .849/.038 vs .831/.249 (coordinates). **Noise standard deviation 5 against 1: .853/.046 vs .861/.111 and .849/.038 vs .841/.144.** Bidirectional attention is needed for coordinates (.849/.038 vs .800/1.563 causal).
- The authors' point: noise scale must be chosen for raw motion and not copied from a latent model.

**Conflict resolved.** ACMDM (2.4) reports velocity prediction as best in raw space. The same architecture re-run in 2.12, and RawMo, DirectMotion and MotionSpaceFlow, all find the clean-motion target equal or better, most clearly on jerk, which ACMDM did not report. Inference: this fits RAE's Theorem 1 (3.1) and the low intrinsic dimension of poses.

### 2.14 SiGnature (14 Jun 2026) — raw SMPL-X rotations with a time-aligned condition
[arXiv 2606.15889](https://arxiv.org/abs/2606.15889). Read: method, experiments, tables 1-5.

- Co-speech gesture. 55 SMPL-X joints **including both hands** in 6D, 30 fps, no latent, clean-motion prediction, 8 layers × 512. Audio and time-stamped words condition each frame, so timing is given, as with an explicit sign plan.
- BEAT2 (Table 1, FGD / jerk; real jerk 42.1): raw 4.72/34.9 against latent systems GestureLSM 4.10/57.7, SynTalker 4.66/55.4, EMAGE 5.54/66.8. Raters prefer it significantly over EMAGE, and over GestureLSM on realism only; the difference to SynTalker is not significant.
- A part-wise VQ-VAE trained on everyday gestures reconstructs unseen *meaningful* gestures badly: 5.3 cm on its own data, 16.3 cm on the others, 21.6 cm on the joints that carry the meaning (Table 3). Rare signs are our analogue.
- Without pre-training on AMASS the raw model loses its advantage: FGD 7.34, jerk 69.7.
- Limits: **not controlled**; the latent systems are other papers' models. No face.

### 2.15 Frequency-Aware Text-to-Motion (26 Nov 2026) — shaping the spectrum of a motion latent
[arXiv 2611.35805](https://arxiv.org/abs/2611.35805). Read: whole paper.

- SALAD's body-part latent; the encoder features get a learned gain per body part and temporal frequency (low frequencies up, high frequencies down) before the VAE head. Reconstruction stays about the same (Table I).
- Same generator (Table V, R@3 / FID): HumanML3D .857/.076 → .866/.055; KIT-ML .828/.296 → .817/.200. Realism improves on both, text match rises on one and falls on the other.
- The only controlled spectral test on a motion latent found. 22 or 21 body joints; fast finger movement is exactly what a low-pass gain could damage, and it is not tested.

---

## 3. What makes a latent easy to generate (images, except where stated)

### 3.1 RAE, "Diffusion Transformers with Representation Autoencoders" (Oct 2025)
[arXiv 2510.11690](https://arxiv.org/abs/2510.11690). Read: whole paper.

- Frozen DINOv2-B (256 tokens × 768-D), trained decoder; class-conditional ImageNet.
- A standard DiT fails on it: gFID 23.08 against 7.13 on SD-VAE (Table 2). It needs a transformer at least as wide as the token (Theorem 1, Table 3), a shifted noise schedule (23.08 → 4.81, Table 4), and a decoder trained on noisy latents (4.81 → 4.28 while reconstruction gets worse, .49 → .57, Table 5). At 80 epochs RAE 2.16, REPA-E 3.46, VA-VAE 4.29 (Table 8).
- **The best reconstructor generates worst.** Encoder → rFID → gFID without / with the noise-trained decoder (Tables 1, 15a): MAE-B .16 → 16.14/8.38; SigLIP2-B .53 → 6.69/4.93; DINOv2-B .49 → 4.81/4.28.
- The gain comes from an encoder pre-trained on far more data than the generator. We have no such encoder for 3D hands.

### 3.2 VA-VAE / LightningDiT (CVPR 2025)
[arXiv 2501.01423](https://arxiv.org/abs/2501.01423). Read: pages 1-8.

- Table 2 (reconstruction rFID; gFID with a small / medium / large generator): 16 channels .49; 16.24/9.49/8.28. 32 channels .26; 22.62/12.86/10.92. 64 channels .17; 36.83/20.73/17.24. More dimensions reconstruct better and generate worse, most for a small generator.
- Aligning the latent to DINOv2 changes gFID by -.45/+.53/+.43 at 16 channels, -6.80/-3.04/-2.70 at 32, -12.83/-5.78/-5.26 at 64. The authors call it unnecessary for low-dimensional latents (§5.2). Target matters: none 22.62, DINOv2 15.82, CLIP 18.93, SAM 19.80, MAE 19.89 (Table 4).

### 3.3 REPA-E (v3, Oct 2025) — tuning the autoencoder through the generator
[arXiv 2504.10483](https://arxiv.org/abs/2504.10483). Read: pages 1-9.

- **Back-propagating the diffusion loss into the encoder collapses the latent: gFID 444.1 against 16.3** when only the alignment loss reaches the encoder (Table 6).
- With the alignment loss: SD-VAE 24.1 → 16.3, a 32-channel VAE 22.7 → 12.7, VA-VAE 12.8 → 11.1 (Table 4). The tuned encoder keeps its gain when frozen and reused (17.20 → 5.26, Table 8). SD-VAE's latent is too noisy, the other two are over-smoothed, so smoother is not always better.

### 3.4 Spectrum and equivariance: "Improving the Diffusability of Autoencoders" and EQ-VAE (both ICML 2025)
[arXiv 2502.14831](https://arxiv.org/abs/2502.14831), read; [arXiv 2502.09509](https://arxiv.org/abs/2502.09509), read.

- More channels and **more KL both add high-frequency energy** to the latent (2502.14831, Figs. 2-3). Decoding a down-scaled latent to the down-scaled image removes it. FID plain / fine-tuned / fine-tuned with this loss: 25.41/30.51/18.06, 12.42/14.48/9.61, 12.21/10.62/9.85 for three generator sizes; **no gain on a second autoencoder** (11.69/13.59/11.85) (Table 1). Video FVD 268/271/135 and 854/877/390 (Table 2).
- KL is non-monotonic and depends on the generator: weight .1 is the best KL setting for the small generator and among the worst for the large one, with PSNR down to 23.7 (Table 3).
- EQ-VAE: gFID 43.8 → 34.1 (SD-VAE), 46.0 → 35.9 (SDXL), 58.9 → 54.0 (SD3) at unchanged reconstruction (Table 1). Scaling alone 35.8, rotation alone 41.2 (Table 5). An explicit equivariance penalty on the latent collapses it (141.3, Table 7).
- The time-axis version (decode a time-downsampled latent to the time-downsampled motion) is not tested in either paper.

### 3.5 "Diffusing in the Right Space" (2 Jun 2026) — 86 latents, one generator
[arXiv 2606.03578](https://arxiv.org/abs/2606.03578). Read: main paper.

- Correlation with generation quality over 86 tokenizers (|r|, SiT-B): **variance of the target velocity that the condition cannot explain .870**; spatial structure .800; neighbours share the class .794; spectral smoothness .695; interpolation quality .650; uniformity .641; scale equivariance .532; rotation equivariance .032. Structure and neighbour consistency together give R² = .91.
- Low variance *within a class* and an anisotropic spectrum help. Both of the best predictors can be computed per gloss before any generator is trained.
- Class-conditional images; not tested for motion or for text conditions.

### 3.6 Speech: raw-like target against a compact continuous latent (7 Dec 2026)
[arXiv 2612.12071](https://arxiv.org/abs/2612.12071). Read: whole paper.

- Same flow-matching text-to-speech model (18 layers × 768), only the target changes. 100-D mel-spectrogram against the 64-D encoder output of a codec **before quantisation** (80 per second).
- Table 2: word error 2.24 → 1.74, predicted quality 4.05 → 4.16; the baseline's final error is reached after 180k instead of 400k updates. 23 listeners: 3.90 → 4.14, p = .036 (Table 3). Speaker similarity falls, .603 → .564.
- **The best reconstructor generates worst**: DAC latents (1024-D) reconstruct best (Table 4), yet give a quality of 1.58 as a target; a learned 256-D bottleneck brings them to 3.54 (§6.2), still below the 64-D latent.
- This contradicts the motion results in 2.10-2.13: here a compact latent beats the raw-like target. Two differences: speech is learned without given timing, and both systems use velocity prediction, which section 2.12 shows is the wrong target for raw data. The paper does not test clean-sample prediction.

### 3.7 "Where Does Generative Difficulty Reside?" (1 Aug 2026) — raw, VAE, DINOv2 and MAE targets in one generator
[arXiv 2608.00626](https://arxiv.org/abs/2608.00626). Read: main paper and appendix tables 3-7.

- One masked autoregressive flow model, 256 tokens per image, same budget. FID without guidance: DINOv2 6.43, VAE 15.98, raw pixels 43.60. **With each space's best guidance the order changes: VAE 3.19, DINOv2 6.43, raw 8.70** (Table 2). A ranking of latents at one fixed setting does not carry over.
- **The prediction target depends on the space** (Tables 4-5): in the DINOv2 latent velocity 9.54 vs clean 10.70; in raw pixels velocity 104.69 vs clean 89.64. Same rule as for motion in 2.12.
- Raw space also needs a 128-D bottleneck at the input (85.05 → 71.04) and a wider local denoiser with direct access to the context (71.04 → 42.39).
- MAE features reconstruct best (rFID .16) and generate much worse than DINOv2 under the same settings (Fig. 4, §6). DINOv2 has the highest precision and the lowest recall (.301 vs .606), so part of its gain is less variety.
- Authors' conclusion: compression, reconstruction, dimension and visible class clusters do not predict generation one by one.

### 3.8 "Rethinking the Reconstruction-Generation Gap in Representation Autoencoders" (v4, 18 Nov 2026)
[arXiv 2609.31620](https://arxiv.org/abs/2609.31620). Read: pages 1-6.

- Claim: a detailed latent is not hard to generate because it holds detail, but because the flow treats all latent directions alike while the decoder is very sensitive in some of them.
- **Same generator samples, only the decoder changes** (trained on random subsets of the encoder's layers so that it tolerates errors): unguided FID 3.01 → 2.21, guided unchanged at 1.25 (Table 1).
- **Same decoder and identical reconstruction (27.04 dB), only the coordinates of the flow change** (diffusion after the decoder's first linear layer, which weights each direction by its effect on the output): guided 1.25 → 1.07, unguided 3.01 → 2.95.
- For us (inference): before replacing a codec, measure how sensitive the decoder is per latent direction, and weight the flow by it. MoRAE's finding that the low-variance quarter is recovered 7.2× worse (2.1) is the same problem seen from the generator's side.
- Images only, frozen DINOv3 encoder.

### 3.9 "On the Diffusibility of High-Dimensional Latents" (23 Sep 2026) — when to predict the clean sample
[arXiv 2609.28473](https://arxiv.org/abs/2609.28473). Read: main paper to page 14.

- Text-to-image, 1B transformer, 90k steps. Training an encoder for reconstruction concentrates its features in few directions: components for 90% of the variance, frozen DINOv2-L 672 of 1024, tuned for reconstruction 129, MAE 103 of 768 (Table 1).
- When the effective dimension is far below the token dimension, velocity prediction spends capacity on pure noise directions; predicting the clean latent does not. Text-alignment score / FID:

| Latent | velocity | clean |
|---|---|---|
| DINOv2-L tuned for reconstruction, 1024-D (Table 2) | 30.96 / 29.97 | 39.48 / 16.80 |
| MAE, 768-D (Table 3) | 36.17 / 22.20 | 40.89 / 17.24 |
| the tuned encoder squeezed to 32-D (Table 2) | 40.99 / 17.64 | not run |

- So part of "MAE reconstructs best and generates worst" (3.1, 3.7) comes from the velocity target. **Here the prediction target changes text alignment, not only FID.** A 32-D bottleneck with velocity prediction reaches about the same.
- A test to run before training: components for 90% of the variance divided by token size. Low → predict the clean sample. Poses in 133-D, and even more so several stacked frames, are in the low regime (inference, to be measured).

---

## 4. JEPA, masked autoencoders and representation latents

- **I-JEPA** ([2301.08243](https://arxiv.org/abs/2301.08243), Table 7, read): predicting features instead of pixels 66.9 vs 40.7 (1% ImageNet, linear). Recognition only, no generation.
- **V-JEPA 2.1** ([2603.14482](https://arxiv.org/abs/2603.14482), 11 Jun 2026, pages 1-7 read): a loss on masked tokens only makes local detail hard to extract. Table 1 (depth error / segmentation / action recognition): masked-only .682/22.2/72.8; + loss on visible tokens .474/33.8/62.5; + prediction at several depths .463/38.6/72.1. **Our `multimask_jepa_rae` teacher uses the masked-only loss** (`methods/multimask_jepa_rae/backbone/jepa.py`: targets are `available & ~visible`), which fits the finger readout in 6.3 (inference). The `morae_slp` JEPA in 6.1 is different: it masks joint groups inside each frame and its loss covers every valid frame token (`methods/morae_slp/core/jepa.py`).
- **V-JEPA 2** ([2506.09985](https://arxiv.org/abs/2506.09985)) and **LeJEPA** ([2511.08544](https://arxiv.org/abs/2511.08544)): only the abstract, headings and table list read. No generation test in either. LeJEPA proves an isotropic Gaussian is best for linear and nearest-neighbour *probing*; 3.5 and MoRAE's whitening test (2.1) point the other way for *generation*.
- As a generation target on motion: MoRAE (2.1) is the only controlled test found. JEPA beats AE, VAE and MAE on FID at 5 sampling steps. At 12 steps it still beats the AE (.0395 vs .0453) but loses to a VAE with stronger KL (.0338). It never improves text match. On sign: only our own test (section 6), where it does not beat a plain AE.

- **Representation autoencoders for text-to-audio** ([2610.26881](https://arxiv.org/abs/2610.26881), 9 Oct 2026, main paper read). One 275M flow model, five latents; the two representation latents come from encoders pre-trained on AudioSet. Realism (FAD, AudioCaps / WavCaps): .043/.072 and .048/.083, against .053/.112 for the AudioLDM2 VAE and .070/.095 for the Stable Audio VAE. Caption adherence (CLAP, 95% interval ±.004/±.010): .538/.493 and .550/.494 against .557/.482 and .528/.474, so about equal: the AudioLDM2 VAE leads on AudioCaps, the representation latents on WavCaps (Table 2). The representation latents reconstruct worst (Table 1) and need longer token sequences; at equal compute only one of the two keeps its advantage (Fig. 3). Same pattern as in motion: **realism improves, text match hardly.** The space trained for reconstruction plus semantic losses (SAME) generates worst here (.149/.177 and .496/.415).
- **JEPA loss inside a generator** ([2608.28787](https://arxiv.org/abs/2608.28787), 28 Aug 2026, method and Tables 1, 6, 7 read). 3D brain MRI, a VAE latent as the target, 335 and 416 patients. Adding a masked feature-prediction loss to the masked autoregressive generator lowers FID from 28.1 to 26.5 and from 25.2 to 23.6 and raises precision by .04/.06 and recall by .05/.03 (Table 7; the text quotes slightly different gains; no error bars). The features are not the generation target, and there is no text condition. With MaDiS (1.13) this is the second hint that a JEPA loss is more useful as an extra objective *in the generator* than as the latent.

---

## 5. Do learned representations keep handshape, location and sign identity?

### 5.1 Phonological perception of sign models (27 Jun 2026)
[arXiv 2606.28667](https://arxiv.org/abs/2606.28667). Read: main paper.

- Minimal pairs of ASL signs (137 differ only in handshape, 31 in location, 73 in movement); features of recognisers trained without the tested signs. Share of pairs separated better than by a random network (Table 1): **pose-based model handshape 86.1, movement 80.8, location 67.7**; video model 69.3, 74.0, 80.7. Kinetics video features 1.9 overall: generic motion features do not see sign contrasts.
- On another corpus sensitivity falls to 49.3 and 45.1% (Table 2).
- The authors blame body-normalised skeletons for the loss of location. **A pose latent therefore needs explicit hand-to-body and hand-to-face terms.** Orientation pairs were too few to test.

### 5.2 SignDEG, "DINO Eats Geometry" (v2, 15 Oct 2026)
[arXiv 2609.06296](https://arxiv.org/abs/2609.06296). Read: main paper.

- Self-distilled temporal encoders on DINOv3 crops of each hand and the face, with 3D hand pose (MANO rotations, joints) as an extra target **at visible and masked frames**, plus transfer of frame-to-frame similarities across videos.
- Handshape retrieval across signers and across different signs, P@5 (Table 4): raw DINOv3 .41; self-distillation alone .49; + geometry prediction .55; + cross-video relations .61. ASL Citizen R@1 .642 → .670 → .704 (Table 6).
- A self-supervised objective needs an explicit hand-geometry target to keep handshape. Recognition only, no generation.

### 5.3 MoGloss (19 Nov 2026) — masked motion modelling with and without pseudo-glosses
[arXiv 2611.25333](https://arxiv.org/abs/2611.25333). Read: main paper.

- 69 2D keypoints; one token per frame; 1,112 hours of ASL. Stage 1 reconstructs masked frames. Stage 2 also predicts masked pseudo-gloss words, written by a language model from the caption, from the motion.
- **Same sign is the nearest neighbour among other signers** (2,731 signs, chance .04%, no fine-tuning, §6.3 and Fig. 4): no pre-training 1.9%; **masked reconstruction 5.5%; + pseudo-glosses 42.6%.**
- Downstream translation: + .4 to .8 BLEU-4 with all data, +4.3 to 10.0 with a quarter of it (Table 4). Recognition 61.1 → 74.3 → 78.0 (Table 5).
- The strongest evidence found that reconstruction alone, even masked, does not organise a space by sign, and that word supervision without any alignment does. Representation only, no generation; single runs.

---

## 6. In-house results on latents (checked against the stored files)

### 6.1 Five latents, one generator
SignRAE V3: same DiT-M flow, mBART condition, 64-D per frame, 5 Euler steps, seed 0, dev split (`outputs/morae_slp/guided_vae/guided_vae_m0_seed0_20261212/summary.csv`, `outputs/morae_slp/ssl_ablation/table3_v3_seed0_reuse_20261204/summary.csv`).

| DTW-JPE of generated motion | JEPA | AE | VAE (KL 1e-4) | VAE aligned to JEPA | VAE aligned to a **random** encoder |
|---|---|---|---|---|---|
| hand, PHX / CSL / H2S | 6.87 / 7.63 / 10.21 | 6.84 / 7.64 / 10.10 | 7.19 / 7.98 / 10.72 | 6.95 / 7.79 / 10.44 | 6.93 / 7.64 / 10.28 |
| hand shape only (aligned), PHX / CSL / H2S | 1.34 / 1.40 / 2.33 | 1.35 / 1.40 / 2.26 | 1.39 / 1.45 / 2.36 | 1.35 / 1.41 / 2.31 | 1.35 / 1.41 / 2.26 |
| body, PHX / CSL / H2S | 5.13 / 5.81 / 7.09 | 5.10 / 5.77 / 6.94 | 5.51 / 6.20 / 7.74 | 5.32 / 6.14 / 7.69 | 5.26 / 5.76 / 6.96 |
| hand reconstruction, PHX | 1.77 | .54 | .60 | .65 | .61 |

- JEPA = AE (PHX hand, AE minus JEPA -.030 [-.109, +.051]). The VAE is worst. Aligning it to JEPA helps by .235, aligning it to a random network helps by .254. So the learned semantics of the JEPA teacher add nothing measurable, although the JEPA arm had 60k extra teacher updates (`methods/morae_slp/README.md`). The JEPA codec and the VAE use the same KL weight; the AE has none.
- Limits: one seed; joint error only. **The gloss reader was never run on these five arms, so recognisability is unknown.** That check needs no training.

### 6.2 Masked and JEPA pre-training with hand masks (2 seeds, 128 PHX clips)
`outputs/morae_slp/ssl_hand_masks_20261203/two_seed_paired.json`. Change in hand error against a plain autoencoder on clean poses; positive is worse. "Aligned" removes the position and rotation of the hand and leaves its shape.

| Pre-training | generated, unaligned | generated, aligned | reconstructed, unaligned | reconstructed, aligned |
|---|---|---|---|---|
| masked pose, block masks | +.253 [.137, .364] | +.015 [.004, .026] | -.354 [-.401, -.310] | +.070 [.065, .076] |
| masked pose, joint masks | +.175 [.092, .254] | +.032 [.022, .041] | +.133 [.097, .168] | +.034 [.031, .036] |
| JEPA, block masks | +.242 [.123, .352] | +.034 [.023, .046] | -.089 [-.122, -.055] | +.095 [.088, .103] |
| JEPA, joint masks | +.318 [.201, .429] | +.042 [.029, .054] | +.270 [.234, .308] | +.071 [.065, .076] |

- Every arm generates worse than the plain autoencoder, in position and in shape, with the same sign in both seeds. The intervals cover clips, not seeds.
- Every arm also reconstructs hand *shape* worse. The two block-mask arms place the reconstructed hand better, and that gain does not survive generation.

### 6.3 The Sign-JEPA system with 13% recognisable glosses
- PHX dev, 519 clips, same reader: ground truth 67.8%, CAF-Sign V23 25.9%, nearest training sentence 25.6%, Sign-JEPA 13.3% (`outputs/caf_diag15/logs/recog_others.log`).
- **Not a controlled comparison of latents.** The JEPA system also differs in frame rate (20), face, frozen text encoder, generator size (width 384, 8 blocks), 3 part tokens × 64-D at stride 2, a teacher taken at 4k of 80k updates, and a flow checkpoint selected by latent error (26k) although 100k was better on joint error.
- With the true latent and the same length and decoder, hand JPE is .796; with the generated latent 5.964. Wrist error 5.5 → 130.9 mm, fingertips relative to the wrist 12.7 → 108.1 mm (`PHOENIX_DEV_DIAGNOSTICS.md`). The codec is not the problem, the generated latent is.
- Teacher quality: a linear readout of fingertips from the teacher gives 3.7/3.9 mm at 4k updates and 22.0/24.4 mm at 80k, against 1.3 mm from a random encoder. As JEPA training proceeds, finger detail becomes harder to read out linearly; the probe cannot tell whether it is lost or re-coded.

### 6.4 What the proposal-15 diagnosis says about the latent
- V23's continuous codec (4 streams × 32-D, stride 4) keeps what the gloss reader needs: 72.1 vs 72.2% (CSL) and 67.8 vs 68.7% (PHX), 150 clips each.
- Replacing parts of V23's output by ground truth (recall CSL / PHX): V23 21.3/25.1; + wrist position 23.2/29.1; + palm 24.2/29.1; + handshape 32.2/37.5; + palm and handshape 56.4/56.4; all 70.6/67.8. Parts must be right *together*, so independent generation per part is a risk.
- Editing V23's latents (185 PHX clips, independent judge): unchanged 28.1%; pulled to the mean of the sign 61.8% but amplitude .68; pulled to the nearest real example 46.9% at amplitude .91; **optimised against the gloss reader 32.9% although the reader itself rises from 31 to 99%.** A recogniser used directly as a loss on the latent is gamed.

---

## 7. Answers to the six questions

**1. Which properties of a latent predict generation, not reconstruction?**
- Reconstruction does not predict it. More levels reconstruct better and generate worse (LaCRoS, 1.1); FSQ reconstructs about twice as readably as VQ on ASL and CSL and generates the same (1.1); the best reconstructor generates worst for images (3.1, 3.7), speech (3.6) and an autoregressive motion model (2.5); in-house, a hand-mask pose model places reconstructed hands better (-.354) and generated hands worse (+.253), while its hand shape is worse in both (6.2).
- Best predictor over 86 image latents: how little of the target the condition leaves unexplained, |r| = .87; neighbours sharing a class .79; scale equivariance .53; rotation equivariance .03 (3.5).
- Dimension: at a fixed generator smaller is better (3.2, 2.2, 3.6), with an optimum (MoRAE 32-D better than 16 and 64). A wide generator, a shifted schedule or a clean-sample target removes most of the penalty (3.1, 3.9).
- KL has no monotonic effect (2.1, 3.4). In-house the KL 1e-4 VAE is the worst of five latents (6.1).
- Spectrum: a learned low-pass gain improves realism on motion and text match on one of two datasets (2.15).
- What the decoder tolerates, and how the flow weights latent directions, change generation at identical content (3.8).
- **Limit: these properties move realism (FID). Text match hardly moves in MoRAE, ACMDM, "Less Noise" and text-to-audio.** Exceptions: word-level alignment (question 5), part structure (question 4), quantised against unquantised flow targets (2.8), and the prediction target in a low-rank, high-dimensional latent (3.9).

**2. Do JEPA, MAE or representation autoencoders beat a plain AE/VAE for conditional generation?**
- Motion: better FID (.0253 vs .0349 and .0383), no gain in text match, and a VAE with stronger KL wins at 12 sampling steps (2.1). Audio: better realism, equal caption adherence (section 4).
- Sign: only our own test. JEPA equals a plain AE on joint error, and aligning a VAE to a *random* encoder helps as much as aligning it to JEPA (6.1). Every masked or JEPA pre-training arm generated worse hands than a clean AE (6.2).
- Conditions under which it fails: the encoder brings no outside knowledge (ours saw only the three sign corpora, while the image and audio encoders were pre-trained on far larger collections); the detail that matters is specific to one joint (fingers, 2.1); the loss covers masked tokens only (V-JEPA 2.1; true for our `multimask_jepa_rae`, not for `morae_slp`).
- The 13% system (6.3) also differs from V23 in frame rate, face, text encoder, generator size and checkpoint choice, so it does not show that JEPA latents are worse. The controlled test says "no gain", not "worse".

**3. Continuous or discrete?**
- Fingers: FSQ beats VQ (hand 5.61 → 4.94 mm, codebook use 72.5 → 98.1%, 1.7), yet the best discrete tokenizer still loses about 30% of the back-translation score at reconstruction on CSL (15.9 of 22.7; SOKE 3.62; 1.1). Our continuous codec loses 0.1-0.9 points of gloss recall (another metric, so not directly comparable). A VQ-VAE fails on unseen meaningful gestures (5.3 → 21.6 cm, 2.14).
- Codebook use: fixing it (FSQ, RVQ) does not improve generation (1.1, 1.3).
- Generation: on body motion a flow over codebook vectors beats a flow over unquantised latents of the same tokenizer (.874 vs .853 R@3, 2.8). For sign, no paper compares the best continuous and the best discrete latent in one generator.

**4. Part factorisation.**
- For: SOKE (1.12), SignGPT (1.8), A2V-SLP (small, 1.9), SALAD (.857 vs .816, 2.6), MoGeFlow (2.8), VQ-ASL on unseen signs (1.15).
- Against full independence: separate latent distributions per part lose coordination and generate worse than one joint distribution (1.10); in-house, parts must be right together (6.4).
- Relations: code the wrist with its hand (reconstruction 12.7 → 15.9, 1.1), add finger position and angle losses (24.5 → 21.7 mm, 1.8); conditioning the hands on the body is plausible but not isolated in 1.8. Body-normalised skeletons lose location (67.7% of location pairs against 86.1% of handshape pairs, 5.1).
- **No paper found reports palm orientation, place of articulation or two-hand relations of generated signs separately.** That gap is why DTW tables cannot settle this question.

**5. Supervised or semantically aligned latents.**
- Word-level alignment, same generator: +.57/+1.01/+.60 BT (LaCRoS, +32/+17/+6%), +.78/+.92 (SeRV, +27/+24%), 5.26 → 5.99 and 16.28 → 18.07 (SIGNTOK), +9.4/+17.3 R@1 (SRVQ, but its metric rates real level-0 codes below predicted ones). Sentence-level alignment gives little (1.2, 1.8).
- Body motion: +.011-.016 R-Top1 and only at a very small weight (2.2).
- Changing the generator gives as much or more: word tokens instead of one sentence vector +7.0/+29.0 R@1 (1.4), tuning the tokenizer through the generator +6.0 R@1 (1.3), a loss from a frozen translation encoder 6.89 → 12.58 BT (1.11; the scorer is of the same family, and the independent scorers are reported only for the full model).
- A recogniser used as a direct loss can be gamed: own score 31 → 99%, independent judge 28.1 → 32.9% (6.4).
- Size of the effect: LaCRoS-1B with alignment still reaches only 7.0 of 22.7 on CSL. Alignment is an improvement, not the solution.

**6. Recommended latent.** See section 9.

---

## 8. Table: what each kind of latent keeps and what it does to generation

"n.m." = not measured by the source. "Poor", "partly" and "better" are my reading of joint errors, not terms of the papers. Generation effects are from the same generator unless marked (x). BT = back-translation BLEU-4, in the order ASL / CSL / DGS where three values are given.

| Latent type | Handshape / palm / location / two-hand relation | Effect on generation | Source |
|---|---|---|---|
| Raw pose, velocity target | all kept / kept / kept / kept, but no term enforces relations | jerk 2.5× real (body), 3.7× (sign); BT 4.60 and 4.73 vs 5.99 and 8.14 for the word-aligned latent, and vs 4.33 and 5.22 for a reconstruction-only VAE (CSL); 9.00 vs 12.58 (PHX) | 2.12, 1.2, 1.11 |
| Raw pose, clean target | same | ties AE latents: R-Top1 .508 vs .508-.513, FID .134 vs .142, jerk 83 vs 63 (real 49); best recipes .087 vs .082 FID at R-Top1 .475 vs .507. **No test on sentence-level sign found** | 2.12 |
| Whole-body VQ | poor / n.m. / poor / kept in one code | hand error 3.35 vs 1.71 for three streams (CSL, joint error only) | 1.12 |
| Part-wise VQ (SOKE) | partly / n.m. / poor (body 25.6 mm on PHX) / lost between streams | BT 1.51/2.48/6.08; its reconstructions score 2.18/3.62/6.41 | 1.1, 1.14 |
| Part-wise FSQ (M3T) | better (4.94 mm) / n.m. / n.m. / hands drift to the body centre | no gain over VQ: 1.53/2.41/5.68 | 1.1, 1.7 |
| RVQ, more levels | better with depth / n.m. / n.m. / n.m. | worse with depth: 7.00 (2 levels) → 5.53 (8) | 1.1 |
| First level aligned to words, wrist coded with the hand (LaCRoS) | best discrete / kept with the hand / FK on elbow and wrist / separate channels | +.57/+1.01/+.60 BT over no alignment | 1.1 |
| Continuous part-wise AE, stride 4 (V23) | reader recall kept (72.1 of 72.2) for all four together | 22.7-25.9% recall (x). As a plain 64-D AE: best or tied best of five | 6.1, 6.4 |
| VAE, KL 1e-4 | like the AE at reconstruction (.60 vs .54) | worse: hand 7.19 vs 6.84 | 6.1 |
| Fully separate VAE per part | good per part / n.m. / n.m. / **lost** | worse than one joint distribution, despite lower joint error | 1.10 |
| Masked AE + word head (SIGNTOK) | joints as good as raw, hands 31% above signer variation / n.m. / n.m. / n.m. | 5.26 → 5.99 BT; +30% to +72% over raw pose on CSL (velocity caveat) | 1.2 |
| JEPA (loss on every frame token in 2.1 and 6.1, on masked tokens only in 6.3) | **weakest**: joint-specific part .690 vs .556 error (2.1), hand reconstruction 1.77 vs .54 (6.1), fingertip readout 3.7 → 22 mm (6.3) / n.m. / n.m. / n.m. | sign: equal to AE on joint error; body: better FID, same text match | 2.1, 6.1, 6.3 |
| Masked or JEPA pre-training with hand masks | hand shape worse at reconstruction in all four arms / n.m. / n.m. / n.m. | worse than a plain AE in all four arms, position and shape | 6.2 |
| Self-supervised + 3D hand target (SignDEG) | handshape retrieval .49 → .55 from the 3D target, .61 with cross-video relations / wrist-relative joints keep orientation / n.m. / separate streams | not tested | 5.2 |
| Masked reconstruction + pseudo-glosses (MoGloss) | n.m. separately; same sign across signers 5.5 → 42.6% | not tested | 5.3 |

---

## 9. Recommendation for a system that already has an explicit sign plan

**Use a continuous latent. Keep the V23 type (part streams, about 32-D each, stride 4, joint generation) and change how it is supervised. Run raw pose with a clean-pose target as the control arm. Do not use discrete tokens.**

Why
1. *Discrete tokens lose their purpose.* Their advantage is that a language model can write them. With an explicit plan that is done already, and what remains is their cost: the best one keeps 15.9 of 22.7 at reconstruction (1.1).
2. *The existing codec is not the bottleneck* (6.4), and a plan can act inside it: moving V23's latents to the nearest real example of the planned sign raised recall from 28.1 to 46.9% at near-normal amplitude.
3. *The sign-specific comparisons do not favour raw pose* (1.2, 1.11), with the velocity caveat. They favour a **word-aligned** latent. A reconstruction-only latent, which is what V23's codec is today, was only level with raw pose in 1.2. So the expected gain over raw pose comes from changes 1-3 below, not from the codec as it stands.
4. *No latent will fix content.* Every controlled latent change gives a few BLEU points at most. Expect the plan and the supervision to matter more.

What to change, in this order
1. **Supervise in pose space through the decoder**: from the predicted clean latent, decode and penalise fingertips relative to the wrist, palm direction, and hand-to-face and hand-to-hand vectors. Evidence that motion-space error helps the *generator*: MaDiS's physical-space loss +2.7 R@1 (1.13), SEEL's targets from decoded motion error 31.49 → 36.64 (1.3). Both use discrete tokens and a retrieval score. The palm and contact terms are my addition, supported only by in-house part replacement (6.4). Keep the encoder frozen at first; a diffusion loss into the encoder collapses it (3.3). Tuning it later through a *frozen* generator is the exception that worked (+6.0 R@1, 1.3; 2.3).
2. **Weight the flow loss by decoder sensitivity**, so that small latent directions that move the fingers count (2.1, 3.8).
3. **Gloss-level alignment at small weight, on the hand and body streams.** With the plan giving gloss and timing, segments are available (1.4 shows ±4 frames of error cost only 1.7 points). Expected gain is small because the plan already names the sign.
4. Hands at stride 2 only if fast finger movement fails (1.7, 1.14; its effect on generation is unproven).
5. Wrist and palm coded with their own hand: later, because it needs a new codec. V23 puts both wrists and both palm orientations in the shared arm stream and only palm-relative finger pose in the hand streams (`methods/chereme_anchor_flow/codec.py`, stream table in `docs/04_method_caf_sign_v2_vi.md` §3.1). In 1.1 the same placement cost reconstruction clearly (15.9 → 12.7 on CSL) and changed generation little and in both directions (ASL 2.36 → 2.15, CSL 7.00 → 6.89, DGS 11.0 → 11.7).
6. Not now: JEPA, KL, FSQ, more dimensions.

Checks before training a generator (none needs training except the probes)
- Reader recall on reconstructions within 1 point of real motion (V23 passes).
- Separate probes for handshape, palm direction, hand-to-face place and hand-to-hand distance. No latent read here reports all four.
- Share of latent variance that gloss identity explains, per gloss (3.5), and nearest neighbour = same sign by another signer (5.3).
- Components for 90% of the variance divided by token size. Low → use the clean target (3.9).
- Add noise to real latents at the size of the generator's error and re-read. If recall falls quickly, train the decoder on noisy latents (3.1, 3.8).
- The gloss reader on the five stored in-house arms (6.1). It is cheap, and it is the only sign test of JEPA vs AE vs VAE on recognisability.

**Evidence against this recommendation**
- The best-controlled raw-against-latent study finds a tie, in text match and at the best FID of each space (2.12). Two latent-free models have the best text match reported on HumanML3D: RawMo (2.10) and MotionSpaceFlow (2.13), R-Top1 .584 and .571 against .563 for the best latent model on the same evaluator. This is a comparison across papers.
- Both sign papers that found raw pose worse used the velocity target (SignFML Eq. 2; SIGNTOK through SignFlow, 1.2). How much of the gap a clean target would close is unknown: on body data it cut jerk (120 → 83) and hardly moved text match (.499 → .508). Against a reconstruction-only latent SIGNTOK's raw pose was already level (4.60/4.73 vs 4.33/5.22).
- **Against dropping discrete tokens**: the best signer rating found belongs to a discrete system. SEEL gets 7.20 against 8.50 for ground-truth motion and 5.17 for SignSparK, which generates poses with flow matching (1.3); SRVQ roughly doubles SOKE's back-translation on PHX (1.4); and a flow over codebook vectors beat unquantised latents on body motion (2.8). None of these isolates the tokenizer from the generator on sign.
- An explicit, time-aligned plan is the case where raw pose is most attractive: planned handshapes, places or real examples can be imposed on chosen joints and frames without retraining (exactly in 2.13, blended in 2.14), and geometric losses need no decoder. SiGnature does this with SMPL-X hands.
- V23 *is* a continuous part-wise latent and signs only 23-26% recognisably. Nothing here shows that the latent is innocent, only that its reconstruction is.
- In 6.2 two arms place reconstructed hands better and generated hands worse. A codec change can hurt generation even when a reconstruction score improves.

**Decision test.** Same plan, same generator size, two seeds: (a) V23 latent with changes 1-2; (b) raw 6D pose, clean target with velocity loss, noise scale 1 / 3 / 5 (2.13 compares 1 and 5), same pose losses. Score with the gloss reader and an independent judge, never with joint error alone. If the paired interval of (b) minus (a) includes zero, take raw pose: it is simpler and lets the plan act directly. If (b) is jittery, note that SiGnature needed large-scale pre-training (jerk 34.9 vs 69.7 without it).

---

## 10. Search log and what was not read

**Searches** (arXiv API, newest first, 23 Dec 2026; in brackets: titles retrieved, and the total when the list was cut)
1. "sign language" with tokenizer / motion tokens / quantization / codebook (0; the query failed, replaced by 3)
2. "sign language" with self-supervised / masked autoencoder / pre-training / representation learning (70 of 135)
3. "sign language" with tokenizer (40 of 58)
4. "sign language" with phonological / phonology / handshape (45 of 56)
5. skeleton or "human motion" with JEPA or joint-embedding predictive (4; no skeleton JEPA for generation)
6. "human motion" or "text-to-motion" with latent and diffusability / semantically aligned / representation autoencoder / latent-free / raw motion (40 of 115)
7. "representation autoencoder" with diffusion or flow (30 of 31)
8. JEPA with flow matching or diffusion, and generation (28; none on human motion or sign)
9. speech synthesis, flow matching, mel and latent (4)
10. co-speech gesture with latent / raw motion / tokenizer and diffusion or flow (25)

Also used: papers already stored under `outputs/literature/A` and `B`, the local PDFs in `methods/motion_alignment/docs/papers/`, and the in-house files named in section 6. No search for a sign-specific raw-against-latent test with a clean-pose target found one.

**Named in the task, not read** (reading was limited to 8 more papers in the last stage)
- Downloaded only: SignRep (2503.08529), SHuBERT (2411.16765; its published scores are quoted from SignDEG), Sigma (2509.21223).
- Not opened: SignBERT+, MASA, SignCL, Uni-Sign, S-JEPA, SkeletonMAE, MAMP, SpeechTokenizer, the FSQ paper and residual FSQ. What is said about FSQ rests on M3T, LaCRoS and SEEL. What is said about sign self-supervision rests on SignDEG, MoGloss and the phonology papers.
- Read in part, as marked in the entries: V-JEPA 2, V-JEPA 2.1, LeJEPA, I-JEPA, VA-VAE, REPA-E, 2609.31620, 2609.28473, 2608.28787, 2611.33818.

**Titles seen that look relevant, not read**
- Motion: 2606.14721 DC-Motion (discrete + continuous tokens, downloaded), 2606.27547 Beyond MoCap (tokenizers on synthetic motion, downloaded), 2604.11083 FlowCoMotion, 2610.13373 PartiGen, 2609.21576 GestureFAR, 2503.14040 MAG (gesture without vector quantisation).
- Sign: 2612.31740 Orlando, 2612.20616 SignEcho, 2612.17011 KEEPSIGN, 2611.07811 MV-Sign, 2605.02094 SignMAE, 2609.18772 (zero-shot handshape recognition).
- Latents: 2612.14441 (covariance-aligned flow for representation autoencoders), 2608.01306 SPAE (spectral), 2609.39222 DC-SAE, 2605.18324 (improved representation-autoencoder baselines), 2611.29226 Tenlai-TTS 2.0.

**Not verified**
- Whether SIGNTOK changed SignFlow's velocity target; the paper only says that the generator is SignFlow with 25 Euler steps.
- Seeds and reconstruction errors of SIGNTOK (its supplement is not in the PDF).
- Recognisability of the five in-house latents of 6.1 (never scored).
- OpenReview and ACM pages were not tried, because the task excludes sites that refuse automated access.
