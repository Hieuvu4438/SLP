# C. Flow matching, diffusion, and text-to-speech as the closest solved analogue

Literature notes for choosing the architecture and training recipe of text -> 3D sign motion (133-D pose per frame, 25 fps, 40-400 frames; 7k / 18k / 31k clips). Written 2026-12-23. Sign systems are in `A_slp_systems.md`, latent spaces in `D_latents.md`, gloss planning in `E_content_planning.md`.

**Reading conventions**
- "Read" = I read the paper's own text (arXiv HTML or PDF): abstract, the method parts I cite, and the result tables. I did not read every appendix. "Abstract only" is marked.
- Every number carries its table, figure or section. FID, WER and FAD: lower is better. SIM (speaker similarity), MOS, R@k, GenEval, HPS: higher is better.
- **Time direction differs between papers.** SD3 and RAE put noise at t=1; JiT, FLaRe and Voicebox put data at t=1. I write "toward noise" or "toward data" instead of signs.
- **[Inference]** marks my own reasoning, not a claim of a paper.
- Local copies: `/home/haipd/SLP/outputs/literature/C/<arxiv id>/` (git-ignored). ICLR 2027 submissions were read from the PDFs in `/home/haipd/SLP/methods/motion_alignment/docs/papers/`; they have no public link in this note.

---

## 0. Main results for "text -> sign plan (order + durations) -> time-aligned motion decoder"

1. **With a time-aligned input, the decoder mostly adds realism, not content.** Same input, same network: regression WER 2.0, flow 2.1; the flow raises similarity, 0.520 to 0.597 (1.1). In CosyVoice 3, changing only the tokenizer moves the error between 1.68 and 18.68 (1.4). Evidence against: on 4.5 h of data one network reads 8.85-8.97 when trained with flow matching and 10.39-11.74 with score matching (2.11). On small data a poor decoder objective can still cost content.
2. **On corpora of our size, starting the generative decoder from the regression output is the better-supported choice.** 5.9 h of singing, MOS: regression 3.67, diffusion from pure noise 3.71, diffusion from the regression output 3.85. 24 h of speech: 3.68, 3.69, 3.92 (2.2). Papers 2.1, 2.3 and 2.7 agree. Evidence against: on another singing corpus (5.2 h) the two starts tie, 3.506 and 3.531, both far above regression at 2.769 (2.10). Matcha-TTS starts from pure noise and still beats a public FastSpeech 2 checkpoint by 0.55 (1.2).
3. **More frame-level conditions reduce over-smoothing more than a better loss does.** Pitch and energy as extra inputs: +0.19 MOS. Mixture output, GAN or normalizing flow instead: +0.08 to +0.14 (2.5).
4. **Durations are a separate risk.** Same decoder: WER 1.821 with true durations, 3.750 with a learned predictor, 2.028 with a plain speaking-rate rule (1.8).
5. **Without alignment, a flow decoder is fragile on small data.** Removing the even spreading of the text over time raises WER from 1.69 to 20.19 (9.3). An alignment-free model trained on 24 h over-fits after 200K updates (9.1). With 50,000 h the disadvantage is gone (9.2). [Inference] Our 5% recognisability after plain flow matching is the unaligned case.
6. **Guidance can decide content even when the input is aligned.** It has no effect on WER with a full frame alignment (1.1). Without it, WER rises from 1.82 to 6.85 when only sparse anchors are given (1.6), and from 1.85 to 16.32 when the decoder sees one language-model state per patch (3.17).
7. **For small tokens such as our 133 values, how the loss is weighted matters more than what the network outputs** (3.1, 3.2).
8. **A content loss through a few-step sampler works if a distribution term stays on:** WER 5.67 -> 1.79 with unchanged naturalness (4.1). Used alone, such losses are exploited (4.2-4.9).

The recommendation table is in Section 11.

---

## 1. TTS with an explicit duration plan and a flow or diffusion decoder

This is the design closest to "text -> sign plan (gloss order + duration) -> time-aligned motion decoder".

How the systems with aligned input differ:

| System | Training data | What the decoder sees | The flow or diffusion starts from | What counters averaging | Steps |
|---|---|---|---|---|---|
| Grad-TTS (2.3) | 24 h | mean mel, expanded by the durations | N(mean mel, I), variance divided by 1.5 | regression loss on the mean | 10 |
| DiffSinger (2.2) | 6 h, 24 h | phonemes + pitch, expanded | regression output noised to step 54 or 70 of 100 | L1 regression first, then denoising | 54 / 70 |
| PriorGrad (2.7) | 24 h | phoneme features, expanded | mean and variance of each phoneme's training frames | none | 2-12 |
| VoiceFlow (2.4) | 24 h, 585 h | phoneme features, expanded | N(0, I) | reflow on own samples | 2-10 |
| Matcha-TTS (1.2) | 24 h | mean mel, expanded | N(0, I), temperature 0.667 | regression loss on the mean | 2-10 |
| Match-TTSG (2.11) | 4.5 h, speech + body motion | mean, expanded | N(0, I) | as Grad-TTS, with flow matching as decoder loss | 50 |
| CoMoSpeech (2.10) | 24 h; 5.2 h singing | mean mel, expanded | N(mean mel, I) | regression loss on the mean | 50, or 1 after distillation |
| Shallow Flow Matching (2.1) | 24-585 h | speaker and prompt only, neither text nor coarse mel | coarse mel + missing noise, at 25-46% of the path | regression loss on the coarse mel | adaptive or fixed |
| CosyVoice 2 / 3 (1.3, 1.4) | 3,000-170,000 h | speech tokens, expanded; speaker; prompt mel | N(0, I) | guidance 0.7 | 10 |
| F5-TTS (9.1), no durations | 24-100,000 h | characters padded to the length; prompt mel | N(0, I) | guidance 2 | 32 |

#### 1.1 [Voicebox](https://arxiv.org/abs/2306.15687) (2306.15687)
Read: method and appendix tables. Frame-aligned phonemes + separate duration model + flow-matching decoder.
- **Regression against flow on the same frame-aligned input (Table B2, 1K h): WER 2.0 for regression, 2.1 for flow. SIM-r 0.520 for regression, 0.597 for flow.** Content comes from the aligned plan. Flow adds likeness, not intelligibility.
- **Data size (Table B3, 60 / 600 / 6,000 / 60,000 h): WER 2.30 / 2.11 / 2.08 / 2.05, SIM-r 0.151 / 0.417 / 0.573 / 0.645.** With the plan given, content is almost independent of data size; style is not.
- Path (Table 8, WER at 50K / 100K / 150K updates): optimal-transport path 2.5 / 2.2 / 2.1, score matching 73.3 / 17.4 / 5.1.
- Steps (Table 9, NFE 4 / 8 / 16 / 32): WER 2.4 / 2.2 / 2.2 / 2.1.
- Durations (Table C10): regression durations give WER 2.7, sampled flow durations 3.4.
- Guidance (Sec. 5.6): with the aligned input, zero-shot WER stays at 2.0 for every guidance strength, including none. On sampled voices without guidance it is 2.8-3.1. Compare 3.17, where nothing is aligned.

#### 1.2 [Matcha-TTS](https://arxiv.org/abs/2309.03199) (2309.03199)
Read: whole paper. LJSpeech, 24 h, one speaker, 18.2M parameters.
- Text encoder predicts a mean mel; monotonic alignment search gives durations; a **prior (regression) loss** trains the mean; the flow decoder is **conditioned on the mean and starts from Gaussian noise** scaled down with temperature 0.667 (Sec. 4.1).
- Table 1: WER of Matcha with 10 / 4 / 2 steps 2.09 / 2.15 / 2.34; Grad-TTS with 10 steps 3.44; same network trained as Grad-TTS but with flow matching, 4 steps, 2.70; FastSpeech 2 4.18; VITS 2.52; vocoder only 1.97.
- Table 1, MOS: Matcha 3.84 / 3.77 / 3.65 with 10 / 4 / 2 steps, VITS 3.71, Grad-TTS 3.49 (10 steps), FastSpeech 2 3.29, vocoder only 4.13. This is the strongest evidence for a flow decoder over L1 regression, but it is not controlled: FastSpeech 2 is a public checkpoint with another network (41.2M against 18.2M).
- Objective and network separated, 4 steps (Table 1, MOS): Grad-TTS 3.20, the same network with flow matching 3.57, Matcha 3.77. Grad-TTS starts from the mean, the other two from pure noise, so the first gain mixes a change of objective with a change of start.

#### 1.3 [CosyVoice 2](https://arxiv.org/abs/2412.10117) (2412.10117)
Read: method and ablation tables. Language model -> discrete speech tokens (25 per second) -> flow decoder. The decoder sees the tokens expanded to frames, a speaker embedding and a prompt mel. It starts from Gaussian noise, is trained with an L1 loss on the velocity and uniform time, and runs 10 steps on a cosine grid (more steps near noise) with guidance 0.7.
- **Content is set by the token stage.** Table 7 (WER/CER zh / en / hard): 3.63 / 4.29 / 11.75 -> pretrained LLM initialisation 2.96 / 4.57 / 9.94 -> no speaker embedding in the LM 2.56 / 3.81 / 9.66 -> better tokens (FSQ) 1.45 / 2.57 / 6.83 -> pitch loss 1.19 / 2.40 / 6.29.
- Table 8: running the same flow decoder in streaming instead of offline mode moves zh from 1.45 to 1.46. This does not compare two decoders.
- Table 11: recogniser loss applied to the tokens, zh 1.50 -> 1.29, en 4.26 -> 3.53; with DPO 1.25 / 3.17.

#### 1.4 [CosyVoice 3](https://arxiv.org/abs/2505.17589) (2505.17589)
Read: method and ablation tables.
- **Tokenizer swap, LM and flow architecture unchanged, retrained for each tokenizer (Table 12, 3,000 h, zh / en / hard):** SoundStream 14.19 / 25.34 / 27.05, HuBERT 18.68 / 6.50 / 33.83, W2v-BERT 2.62 / 6.72 / 23.89, recogniser-supervised CosyVoice 2 tokens 1.92 / 7.21 / 15.99, CosyVoice 3 tokens 1.68 / 6.60 / 27.60. At 170,000 h: 1.45 / 2.57 / 6.83 and 1.27 / 2.46 / 6.96.
- Reward: a recogniser loss is back-propagated to **tokens** (Gumbel-Softmax, token-level KL), not to audio, because audio decoded from one text is too similar to rank. 0.5B model: 1.16 -> 0.75, hard 6.08 -> 5.09; speaker similarity falls slightly, 0.718 -> 0.695.

#### 1.5 [IndexTTS 2](https://arxiv.org/abs/2506.21619) (2506.21619)
Read: tables. Feeding the LM **hidden state** as well as the tokens to the flow decoder (Tables 1 and 2): zh 1.261 -> 1.008, en 1.616 -> 1.521, emotional 2.766 -> 1.883.

#### 1.6 [MegaTTS 3](https://arxiv.org/abs/2502.18924) (2502.18924)
Read: tables. Alignment type (Table 7, WER): forced 1.80, sparse 1.82, none 2.14; listeners prefer sparse to forced (+0.17). **Without classifier-free guidance, but with the sparse anchors, 6.85, and SIM falls from 0.71 to 0.43.** Data 2k / 40k / 200k / 600k h: 4.27 / 2.98 / 2.34 / 2.10 (Table 8).

#### 1.7 [First-step guidance in few-step TTS](https://arxiv.org/abs/2611.11179) (2611.11179, Nov 2026)
Read: whole paper. Token-conditioned decoders run with 2-4 steps.
- At pure noise the network can only return the conditional mean, so guidance on the first step adds the same vector to every sample: a shift, not sharpening (Proposition 1). The size grows with the length of the first step.
- CosyVoice 2 loses 5.8 SIM points at 2 steps, 1.4 at 3, 0.5 at 4 (Fig. 3); WER stays between 1.9 and 2.7%.
- Leaving the first step unguided recovers 87% of the loss on CosyVoice 2 and 84-89% on CosyVoice 3 (Table III). Unguided first evaluation + guided midpoint recovers 97-108%.
- Limit: **the opposite holds when the decoder has to find the alignment itself.** Removing first-step guidance raises WER from 2.33 to 6.37 on F5-TTS and from 1.54 to 2.45 on ZipVoice (Sec. VIII-A).

#### 1.8 [DMOSpeech 2](https://arxiv.org/abs/2507.14988) (2507.14988)
Read: tables. **WER by duration source with the same decoder (Tables 1 and 3): true durations 1.821, speaking-rate rule 2.028, learned predictor 3.750, best of 8 predictions 1.723, reward-tuned predictor 1.752.** The duration predictor can cost more than the decoder. Few-step distillation shrinks variation: pitch variation 0.6659 for the teacher, 0.4640 for the 4-step student, 0.5932 when the teacher does the first steps (Table 1 and its discussion).

#### 1.9 [Qwen3-TTS](https://arxiv.org/abs/2601.15621) (2601.15621)
Read: tables. One semantic codebook + diffusion decoder 1.517 / 1.225, multi-codebook 2.356 / 2.812 on long speech (Table 10).

#### 1.10 [MaskGCT](https://arxiv.org/abs/2409.00750) (2409.00750)
Read: tables. Masked text-to-semantic stage, then semantic-to-acoustic. WER 2.634 (ground truth 1.94); with true length 2.012; autoregressive first stage 3.267 (Tables 2, 3); hard set 34.16 (autoregressive) against 10.27 (masked) (Table 13); first stage 315M against 695M: 2.514 / 2.466 (Table 6).

#### 1.11 [PFluxTTS](https://arxiv.org/abs/2602.04160) (2602.04160)
Read: tables. Duration-guided and alignment-free flow decoders fused at inference; WER 6.9 against ChatterBox 9.0, F5-TTS 60.2, SparkTTS 82.5 on cross-lingual, in-the-wild prompts (Table 2).

## 2. Over-smoothing of regression and how it is repaired

**Gain in MOS over L1 regression with the same kind of time-aligned input.** Compare inside a paper only; listeners and vocoders differ.

| Added to L1 regression | Gain | Where |
|---|---|---|
| Adversarial loss | +0.05 to +0.18 | 2.2: +0.07; 2.5: +0.12, +0.05 (richer conditions), +0.17 and +0.18 (many speakers); 2.8: +0.08; 2.9: +0.09 |
| Diffusion from pure noise, both models trained by the authors | +0.04, +0.01 | 2.2, two corpora. In 2.7 -0.05 at 12 steps |
| Flow from pure noise, against a public FastSpeech 2 checkpoint | +0.55, +0.48 | 1.2, 2.12 (Matcha, 10 steps). Not controlled |
| Diffusion from the noised regression output | +0.18, +0.24, +0.25, +0.07 | 2.2 (two corpora), 2.9, 2.10 (speech) |
| Diffusion from N(regression output, I) | +0.13, +0.45, +0.50 | Grad-TTS in 2.8 and 2.10, CoMoSpeech teacher in 2.10 |
| Singing, 5.2 h: from pure noise / from the regression output | +0.76 / +0.74 | 2.10. The two starts tie, against 2.2 |
| Start noise from per-phoneme statistics | +0.20 (12 steps), +0.06 (2 steps) | 2.7 |
| Extra frame-level conditions (pitch, energy) | +0.19, +0.22 | 2.5, one and many speakers |
| Lower noise at sampling (temperature) | no ablation found | used by 1.2 and 2.3 as a default |

Reading: a generative stage helps in nearly every paper, but the size depends on the baseline. The start point was tested directly in 2.1, 2.2, 2.3 and 2.7, all in favour of an informed start, and compared once by a third party with a tie (2.10).

#### 2.1 [Shallow Flow Matching](https://arxiv.org/abs/2505.12226) (2505.12226)
Read: whole paper. A regression network predicts a coarse mel from the aligned text. The flow then **starts part-way, from the coarse output plus the missing noise**, instead of starting from pure noise with the coarse output as a condition. Tested on four TTS systems.
- Controlled comparison (Table 4): "Ablated" has the same networks, uses the coarse output only as a condition and starts from noise. Listener preference of the ablated model against the shallow start: -0.27 (Matcha, LJSpeech), -0.39 (Matcha, VCTK), -0.34 (StableTTS), -0.14 (CosyVoice), -0.31 (CosyVoice-DiT). The three differences from -0.31 to -0.39 are significant.
- Content does not improve reliably: WER 3.355 -> 3.413, 1.613 -> 0.952, 1.798 -> 1.745, 3.578 -> 3.810, 3.614 -> 3.598 in the same order. Similarity is unchanged.
- Start point (Table 3, Matcha on LJSpeech): the best predicted quality is at a start time of about 0.25 (4.176). Starting later, at 0.52, gives the lowest WER (3.315 against 3.556) but lower quality (3.987).
- Using the coarse output both as start and as condition is worse than using it only as start (StableTTS -0.37).


#### 2.2 [DiffSinger](https://arxiv.org/abs/2105.02446) (2105.02446)
Read: whole paper. Score (phonemes + pitch + true durations) expanded to frames -> L1 regression decoder -> the regression output is noised to a middle step k and denoised from there ("shallow diffusion"). 27M parameters.
- **Singing, 5.9 h of training data (Table 1, MOS): L1 regression 3.67, GAN 3.74, diffusion from pure noise 3.71, shallow diffusion 3.85; real mel + vocoder 4.04.**
- **Speech, LJSpeech 24 h (Table 3, MOS): L1 regression (FastSpeech 2) 3.68, diffusion from pure noise 3.69, shallow diffusion 3.92; real mel + vocoder 4.15.**
- So with a time-aligned condition and little data, a diffusion decoder that starts from noise is not better than plain regression. The gain comes from starting at the regression output.
- Ablation (Table 2, listener preference): no shallow start -0.500; too shallow (k = 25 of 100 instead of 54) -0.053; 10 layers -0.293, 30 layers -0.445, half or double width about -0.05 to -0.07.
- Rule for the start step without a classifier (App. B): the smallest t at which the noised regression output is no further from the noised data than pure noise is.
- Training is in two stages: regression first (160k steps), then the denoiser (160k steps).

#### 2.3 [Grad-TTS](https://arxiv.org/abs/2105.06337) (2105.06337)
Read: whole paper. Encoder + monotonic alignment + duration predictor; diffusion runs from **N(mu, I)**, where mu is the regression output expanded to frames. 14.8M parameters, LJSpeech.
- **Data-dependent prior (Table 1): a model starting from N(0, I) is judged worse than the N(mu, I) model with 10 steps in 93.8% of pairs when it also uses 10 steps, 82.3% with 20 steps, 60.3% with 50 steps.** The prior mainly buys steps; the gap shrinks but does not close.
- Steps (Table 2, MOS): 4 steps 3.96, 10 steps 4.38, 100 steps 4.38, 1000 steps 4.44; Glow-TTS 4.11, Tacotron 2 4.32, ground truth 4.53. FastSpeech 3.68, but the authors warn that this is an unofficial implementation.
- Without the regression loss on the encoder output the model "failed to learn alignment" (Sec. 3.2).
- Sampling with reduced noise (a temperature above 1 dividing the variance) helps when steps are few (Sec. 3.1; no numbers).

#### 2.4 [VoiceFlow](https://arxiv.org/abs/2309.05027) (2309.05027)
Read: whole paper. Phone embeddings repeated by their durations, concatenated to the noisy mel; linear flow from N(0, I); same network as Grad-TTS, true durations for both.
- Flow against diffusion (Table 1, MOS at 2 / 10 / 100 steps): LJSpeech 3.92 / 4.10 / 4.17 against 2.98 / 3.97 / 4.03; LibriTTS (585 h) 3.81 / 3.84 / 3.85 against 2.52 / 3.43 / 3.45. Mel + vocoder 4.52 and 4.42.
- One round of reflow on its own samples is what makes 2 steps work (Table 2): without it -0.78 (LJSpeech) and -1.21 (LibriTTS) in listener preference.

#### 2.5 [Revisiting Over-Smoothness in TTS](https://arxiv.org/abs/2202.13066) (2202.13066)
Read: whole paper. One network, trained with different losses and different conditions, always with explicit durations. Sharpness = variance of the Laplacian of the mel (ground truth 0.367).

| LJSpeech | MOS | sharpness |
|---|---|---|
| L1 loss (Table 2) | 3.64 | 0.072 |
| **+ pitch and energy as extra frame conditions (FastSpeech 2)** | **3.83** | 0.184 |
| autoregressive over time | 3.81 | 0.186 |
| L1 -> SSIM loss (Table 4) | 3.68 | 0.201 |
| L1 -> Laplacian mixture output | 3.72 | 0.296 |
| L1 + GAN | 3.76 | 0.326 |
| L1 -> Glow (normalizing flow) | 3.78 | 0.310 |
| real mel + vocoder | 3.90 | |

- **More frame-level conditions help more than any better loss.** They remove the ambiguity that causes the averaging. Both together are best (Table 5): FastSpeech 2 3.81, + GAN 3.86, + mixture 3.90, + Glow 3.92.
- Many speakers, LibriTTS (Table 6): FastSpeech 2.96, + GAN 3.14, + Glow 2.94; with pitch and energy 3.18, + GAN 3.35, + Glow 3.30.
- Sharpness is not quality: GAN has almost the sharpness of real speech but a lower MOS than the better-conditioned L1 model.

#### 2.6 [PortaSpeech](https://arxiv.org/abs/2109.15166) (2109.15166)
Read: whole paper. Aligned text -> small VAE decoder (coarse mel) -> flow post-net that adds detail. LJSpeech.
- **What each part does (Table 3, listener preference):** without the flow post-net audio quality drops by 0.458 (21.8M model) or 0.162 (6.7M model), but prosody does not change (-0.012 / -0.007). A convolutional post-net does not replace it (-0.441). The coarse stage decides timing and large-scale shape; the generative post-net only repairs detail.
- Alignment: word-level hard durations with soft attention inside the word. Without it prosody falls by 0.241 / 0.312, and the duration error rises from 96.3 to 136.7 ms per word (Table 4).
- Small data favours the coarse-to-fine split: when shrunk to about 4.5M parameters, a pure flow model drops from 3.96 to 3.42 in quality, a VAE from 3.75 to 3.51 (Table 1).
- Explicit durations are robust: error sentences on 50 hard inputs 1-2 for duration-based models, 7-9 for attention-based ones (Table 9).

#### 2.7 [PriorGrad](https://arxiv.org/abs/2106.06406) (2106.06406)
Read: method, all tables, App. A.6. The start noise is N(mu, Sigma) per phoneme. **mu and Sigma are plain statistics of the training frames of that phoneme (a lookup table), expanded with the durations.** No extra loss.
- Quality after 60K / 300K training steps (Table 4, MOS): 10M decoder 4.04 / 4.09 against 3.84 / 3.91 with standard noise; 3.5M decoder 3.96 / 4.08 against 3.87 / 4.00.
- Few steps (Table 8, MOS, standard noise against the statistical prior): 2 steps 2.80 -> 4.25, 6 steps 3.67 -> 4.29, 12 steps 4.14 -> 4.39. L1 regression (FastSpeech 2) with the same encoder: 4.19. **With standard noise, up to 12 steps are no better than regression.**
- A prior whose mu and Sigma are learned jointly fails: training diverges at 60K steps, 3.32 at 300K (Table 6).

#### 2.8 [ProDiff](https://arxiv.org/abs/2207.06389) (2207.06389)
Read: method and tables. LJSpeech, durations and pitch given, 17M parameters.
- **Clean against noise prediction (Table 1, MOS).** At 128 steps they are equal (4.09). At 2 steps noise prediction falls to 2.96, clean prediction gives 3.98. In between, noise prediction gives 3.25 / 3.63 / 3.95 at 4 / 8 / 16 steps, while raters could hardly tell the 4- to 64-step clean-prediction samples apart (4.07).
- Distillation target (Table 3): training on the output of a teacher instead of the data reduces the variance of the target, 3.92 -> 4.08 at 2 steps.
- L1 regression (FastSpeech 2) 3.92, + GAN 4.00, diffusion with 128 steps 4.09 (Table 2).

#### 2.9 [DiffGAN-TTS](https://arxiv.org/abs/2201.11972) (2201.11972)
Read: tables, ablation. 228 speakers, 200 h.
- Table 1 (MOS): L1 regression 4.03, + GAN (GANSpeech) 4.12, shallow diffusion 4.28, diffusion-GAN with 4 / 2 / 1 steps 4.22 / 4.01 / 3.97, one adversarial step on top of the regression output 4.17; real mel + vocoder 4.36.
- The adversarial model does not train without the L1 mel loss and the feature-matching loss (Table 2): a GAN has to sit on top of a regression loss.

#### 2.10 [CoMoSpeech](https://arxiv.org/abs/2305.06908) (2305.06908)
Read: tables. Consistency distillation of a diffusion teacher on the mel; the encoder with durations is frozen.
- Teacher and student start from N(mean mel, I) and are conditioned on the mean mel (Algorithm 1, Sec. 3.3).
- LJSpeech (Table 1, MOS, 10 listeners): FastSpeech 2 4.034, diffusion from the noised regression output 4.103 (71 steps), Grad-TTS 4.487, teacher with 50 steps 4.538, one-step student 4.239.
- **Singing, Opencpop, 5.2 h (Table 2): L1 regression 2.769, DiffSinger from the regression output 3.506 (60 steps), DiffSinger from pure noise 3.531 (100 steps), teacher 4.050, one step 3.794.** The tie between the two DiffSinger versions contradicts the gain reported in 2.2. The versions were run from the public code and also differ in the number of steps.
- Frechet distance (Table 3): the teacher needs its steps (1 / 4 / 10 / 50 steps: 7.526 / 2.477 / 1.197 / 0.748); the student has 0.774 at one step and does not improve with more.
- Contradiction: here DiffGAN-TTS (3.889) and ProDiff (3.374) score below FastSpeech 2. MOS rankings of few-step models do not transfer between papers.

#### 2.11 [Match-TTSG](https://arxiv.org/abs/2310.05181) (2310.05181): the same design with 3D body motion as output
Read: whole paper. Text -> encoder mean, expanded with predicted durations -> flow decoder from N(0, I) that outputs mel and upper-body motion (no fingers) together. **About 4.5 h of training data**, 30.2M parameters.
- Motion MOS (Table 2): flow 3.44 with 500 steps and 3.43 with 50 steps; the same network trained with score matching 3.13; the earlier diffusion system 3.11; real motion 4.01.
- WER (Table 1): flow 8.85-8.97, score matching 10.39-11.74, earlier system 12.42.
- Shows that a duration-based encoder with a flow decoder can be trained on a corpus as small as ours. It says nothing about hand shapes.

#### 2.12 [RapFlow-TTS](https://arxiv.org/abs/2506.16741) (2506.16741): few-step training on small aligned data
Read: whole paper. Matcha-TTS network (18.2M), LJSpeech and VCTK. Flow matching first, then velocity-consistency training, then a discriminator.
- Table 1, LJSpeech (WER / MOS): Matcha with 10 steps 3.28 / 3.83, with 2 steps 3.15 / 3.32. **With a time-aligned condition, fewer steps cost naturalness, not content.** RapFlow with 2 steps 3.33 / 3.89, with all additions 3.11 / 4.01; FastSpeech 2 5.58 / 3.35.
- What helps at 2 steps (Table 2, predicted quality): plain flow 3.46, + consistency 3.71, + frozen encoder 3.73, + same dropout mask for both time points 3.78, then + schedule for the time gap 3.90, or **+ adversarial loss 4.19**; all together 4.25. More steps at test time then add almost nothing (4.28 at 10, 4.29 at 25).

## 3. Flow-matching choices with controlled evidence

### 3A. Prediction target and loss weighting

#### 3.1 [JiT, "Back to Basics"](https://arxiv.org/abs/2511.13720) (2511.13720)
Read: whole paper.
- **High-dimensional tokens (768 values, Table 2a, FID):** clean prediction 10.14 / 10.45 / 8.62 (clean / noise / velocity loss); noise prediction 372-395; velocity prediction 97-127. Only clean prediction works.
- **Low-dimensional tokens (48 values, Table 2b), by loss (clean / noise / velocity prediction):** clean-sample loss 5.76 / 6.20 / 6.12, noise loss 3.56 / 4.02 / 3.76, velocity loss 3.55 / 3.63 / 3.46. **When the token is much smaller than the network width, what the network outputs hardly matters, but how the loss is weighted does:** an unweighted clean-sample loss is much worse than the velocity loss for every output type.
- Time sampling (Table 3, logit-normal, sigma 0.8, t=1 is data): mean 0.0 14.44, -0.4 9.79, -0.8 8.62, -1.2 8.99. The best choice leans toward noise.
- Bottleneck on the token embedding (Fig. 4): 32-512 dimensions improve FID (7.35-8.15 against 8.62).
- Condition as 32 in-context tokens: 6.69 -> 5.49 (Table 4).
- Auxiliary classification loss at a middle block (Table 11): 4.37 -> 4.14 (B), 2.79 -> 2.50 (L).
- Regularisation: dropout 0.2 and early stopping for the largest model (App. A).

#### 3.2 [Pixel MeanFlow](https://arxiv.org/abs/2601.22158) (2601.22158)
Read: tables. Confirms the dimension rule for one-step models (Table 2): at 768-value patches clean prediction 9.56, velocity prediction 164.89; at 48-value patches 3.80 and 3.82.

#### 3.3 [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) (2403.03206)
Read: method, Tables 1-4.
- Average rank over 61 formulations (Table 1): rectified flow with logit-normal(0,1) time 1.54 (best), rectified flow with uniform time 5.67, noise prediction with linear schedule 2.88, EDM 15.58.
- Table 2 (25 steps): ImageNet FID 49.70 (uniform) -> 45.78 (logit-normal); CC12M 94.90 -> 89.91.
- Shift for resolution: t_m = s t_n / (1 + (s-1) t_n), s = sqrt(m/n) (Eq. 23). In a human study shift above 1.5 is preferred; 3.0 is used at 1024 x 1024.
- Fig. 4: two-stream joint attention > cross-attention > U-ViT > plain concatenation.

#### 3.4 [SiT](https://arxiv.org/abs/2401.08740) (2401.08740)
Read: tables. Path (Table 4): variance-preserving 39.8, linear 34.8, cosine-type 34.6. Target (Table 3): score 43.6, weighted score 39.1, velocity 39.8. Deterministic sampling is better at few steps (Fig. 5).

#### 3.5 [Flow Matching](https://arxiv.org/abs/2210.02747) (2210.02747) and [Rectified Flow](https://arxiv.org/abs/2209.03003) (2209.03003)
Read: tables. FM: super-resolution (Table 2) regression FID 15.2 / PSNR 27.9, flow 3.4 / 24.7, so sampling costs 3.2 dB. RF: one Euler step gives FID 378 without reflow and 12.21 with one reflow (Table 1a); reflow only helps below about 80 steps.

### 3B. Time shift and token dimension

#### 3.6 [RAE](https://arxiv.org/abs/2510.11690) (2510.11690)
Read: whole paper.
- Shift alpha = sqrt(m/n), n = 4096, m = tokens x channels: FID 23.08 -> 4.81 (Table 4).
- Network width must be at least the token dimension (Theorem 1, Fig. 3).
- Wide head: S 3.50 -> 2.42, B 4.28 -> 2.16, L 6.09 -> 2.73 (Table 6) on 768-dimensional latents. **On low-dimensional latents the same head hurts: 7.13 -> 11.70 (Table 10).**

#### 3.7 [RAE for text-to-image at scale](https://arxiv.org/abs/2601.16208) (2601.16208)
Read: tables. Without the shift GenEval 49.6 -> 23.6 (Sec. 3.2). The wide head gives +11.2 GenEval at 0.5B parameters, but the gain vanishes above 2.4B (Sec. 3.3).

#### 3.8 [UNITE](https://arxiv.org/abs/2603.22283) (2603.22283), [FlowWM](https://arxiv.org/abs/2606.29059) (2606.29059), [FLaRe](https://arxiv.org/abs/2610.06666) (2610.06666)
Read: tables and schedule sections. UNITE (ablations, App. C): 32-dimensional latents want a weak shift (0.5); no shift gives FID 3.14. FlowWM (Table 5, DINOv3 features): shift 1 / 7 / 11 / 13 / 15 / 17 gives AP_L 14.3 / 18.1 / 18.7 / 19.1 / 19.0 / 18.7. FLaRe: uniform time is worst, and "the required shift grows with latent dimension".

### 3C. Coupling and source distribution

#### 3.9 [OT-CFM](https://arxiv.org/abs/2302.00482) (2302.00482) and [Multisample FM](https://arxiv.org/abs/2304.14772) (2304.14772)
Read: tables. Unconditional gains are small in quality (CIFAR-10 3.577 against 3.659, Table 5) and moderate in steps (NFE to reach FID 10: 20 -> 14, multisample Table 1).

#### 3.10 [C2OT](https://arxiv.org/abs/2503.10636) (2503.10636)
Read: tables. **Plain minibatch OT harms conditional generation:** ImageNet with captions, Euler-10 (Table 2), independent coupling 9.996, OT 15.638, condition-aware OT 10.000. The class can be predicted from the OT-coupled noise at 20-30% (chance 10%).

#### 3.11 [Semidiscrete FM](https://arxiv.org/abs/2509.25519) (2509.25519)
Read: tables. Helps only at few steps (Table 2): Euler-4 34.51 -> 26.04, Euler-16 7.39 -> 7.32.

#### 3.12 [CrossFlow](https://arxiv.org/abs/2412.15213) (2412.15213), [FlowTok](https://arxiv.org/abs/2503.10772) (2503.10772), [CSFM](https://arxiv.org/abs/2602.05951) (2602.05951): starting from the condition
Read: tables.
- CrossFlow (Table 3): deterministic text source 66.65 -> +noise 59.91 -> variational 40.78 -> +contrastive 33.41 -> +guidance indicator 24.33. A deterministic source fails. It needs scale: it underperforms cross-attention for small models.
- CSFM (Tables 1, 2): Gaussian source 3.036, learned source with cosine alignment 2.453, with MSE alignment 2.942, collapses without regularisation. CrossFlow in the same table has better FID than Gaussian (2.957) but far worse text agreement (VQAScore 0.2613 against 0.4819).

### 3D. Few-step training

#### 3.13 [MeanFlow](https://arxiv.org/abs/2505.13447) (2505.13447), [improved MeanFlow](https://arxiv.org/abs/2512.02012) (2512.02012), [AlphaFlow](https://arxiv.org/abs/2510.20771) (2510.20771), [Decoupled MeanFlow](https://arxiv.org/abs/2510.24474) (2510.24474)
Read: tables. ImageNet 256, one network evaluation (system tables): MeanFlow 3.43; AlphaFlow 2.95 (Table 1); Decoupled 2.83 (Table 2); improved MeanFlow 1.72 (Table 2). MeanFlow needs instantaneous-velocity samples as well: share of r≠t samples 0 / 25 / 50 / 100% gives 328.9 / 61.06 / 63.14 / 67.32 (Table 1).

#### 3.14 [DMD2](https://arxiv.org/abs/2405.14867) (2405.14867)
Read: tables. ImageNet (Table 3): DMD 2.62, + two-time-scale update 2.61, + GAN 1.51. SDXL 4 steps (Table 4): without distribution matching the FID improves (13.77) but CLIP falls (0.332 -> 0.307); without GAN 26.90 against 19.32.

#### 3.15 Velocity Scaling (ICLR 2027 submission) and [MixFlow](https://arxiv.org/abs/2512.19311) (2512.19311): the few-step sampler lags
Read: tables. Velocity Scaling: at 25 steps, scaling the velocity by a lag-based gain above 1 brings FID from 28.0 to 12.21 (XL/2, Table 1). The lag is a sampler effect, not a training deficit. The best gain falls below 1 when guidance is strong. MixFlow trains on slightly delayed states: SiT-B 17.97 -> 15.64 (Table 2), gains larger at few steps (Table 4), SD3.5 GenEval 0.64 -> 0.69 (Table 7).

### 3E. Guidance

#### 3.16 [Guidance interval](https://arxiv.org/abs/2404.07724) (2404.07724) and [Autoguidance](https://arxiv.org/abs/2406.02507) (2406.02507)
Read: tables. EDM2-S (Table 1 of each): no guidance 2.56, guidance 2.23, guidance only in the middle 1.68, autoguidance 1.34. Guidance is harmful at high noise and useless at low noise. For autoguidance the weak model must be both smaller and less trained (less trained only 1.51; smaller only 2.13).

#### 3.17 [VoxCPM](https://arxiv.org/abs/2509.24650) (2509.24650): guidance and content
Read: tables. **Table 9, guidance 1.0 / 1.5 / 2.0 / 3.0 / 5.0: English WER 16.32 / 1.86 / 1.85 / 2.16 / 12.78, Chinese 14.47 / 1.16 / 0.93 / 1.12 / 17.23.** Without guidance the content is mostly lost; too much is as bad as none.

## 4. Training through the sampler, rewards, distillation

#### 4.1 [DMOSpeech](https://arxiv.org/abs/2410.11097) (2410.11097): the closest analogue of our rollout fine-tuning
Read: method and tables. Diffusion TTS distilled to 4 steps with distribution matching (DMD2), then a recogniser (CTC) loss and a speaker loss are back-propagated through the 4-step generator.
- WER / SIM / MOS-N (Table 4): teacher with 128 steps 9.51 / 0.55 / 4.22; distilled only 5.67 / 0.53 / 4.19; **+ recogniser loss 1.79 / 0.55 / 4.25**; + speaker loss only 6.62 / 0.70 / 4.07; both 1.94 / 0.69 / 4.27.
- Safeguards: the distribution-matching and adversarial terms stay on; the recogniser loss is off for the first 5,000 iterations; its weight is matched to the gradient norm of the distribution term. Cost: pitch variation falls from 0.70 to 0.57-0.61.

#### 4.2 [DRaFT](https://arxiv.org/abs/2309.17400) (2309.17400)
Read: tables. HPSv2 by number of differentiated last steps (Table 2): 50 0.3033, 30 0.3116, 10 0.3431, 5 0.3500, 1 0.3467, low-variance variant 0.3536; ReFL 0.3427; base 0.2695. **Differentiating the full chain is worse than the last 1-5 steps.** Uncontrolled training collapses to one image.

#### 4.3 [ReFL / ImageReward](https://arxiv.org/abs/2304.05977) (2304.05977), [SRPO](https://arxiv.org/abs/2509.06942) (2509.06942)
Read: tables. ReFL keeps the pre-training loss as a regulariser; keeping only the last step's gradient is unstable. SRPO (human "excellent" rate, Table 1): SRPO 29.4%, base 5.3%, ReFL 3.1%, DRaFT 4.7%, DanceGRPO 3.7%.

#### 4.4 [Adjoint Matching](https://arxiv.org/abs/2409.08861) (2409.08861)
Read: tables. DRaFT-1 halves diversity (Table 2, DreamSim 56.53 -> 27.39); Adjoint Matching keeps 37.24 with equal or better held-out scores.

#### 4.5 [Flow-GRPO](https://arxiv.org/abs/2505.05470) (2505.05470), [DiffusionNFT](https://arxiv.org/abs/2509.16117) (2509.16117), [DanceGRPO](https://arxiv.org/abs/2505.07818) (2505.07818)
Read: tables. Flow-GRPO (Table 2): GenEval 0.63 -> 0.95, text rendering 0.59 -> 0.92; without the KL term image quality falls (DeQA 4.07 -> 2.77). DiffusionNFT (Table 1): without guidance the base model has GenEval 0.24, with guidance 0.63, after RL without guidance 0.94. DanceGRPO (Table 3): single-reward training drops GenEval 0.659 -> 0.561; two rewards avoid this (0.687).

#### 4.6 [FewStepRL](https://arxiv.org/abs/2611.08240) (2611.08240, Nov 2026)
Read: Tables 6, Secs. 6.3 and 6.6. Four-step generators, eleven methods, one run each.
- "Where it is affordable, the reward gradient is our recommended approach ... ReFL alone is already a strong baseline."
- Images (Tables 6 and 7): the two reward-gradient methods reach the highest training reward (1.641 and 1.623, against 1.461-1.519 for five RL methods) and are the cheapest per iteration (268 and 219 s, against 304-435 s). **Video (Table 8): the order reverses.** They need the most GPU hours (2623 and 2426, against 1631-1824) and end below the starting reward (16.26 and 16.46, start 16.54).
- Reward hacking is visible in held-out scores: the best text-rendering run reaches 0.936 while held-out HPSv3 falls 12.86 -> 5.05. Held-out scores peak by iteration 100 while the training reward keeps rising.
- More steps at test time do not help a few-step fine-tuned model.

#### 4.7 [FlowBP](https://arxiv.org/abs/2606.11075) (2606.11075)
Read: tables. Computing the reward on the real end of the rollout instead of the one-step estimate improves every metric (ReFL HPSv2.1 0.3930 -> 0.3993, Table 4).

#### 4.8 [DRL, "The Reward Was in Your Data All Along"](https://arxiv.org/abs/2606.19162) (2606.19162)
Read: tables, Fig. 11. A discriminator on frozen features as reward, with KL: SiT without guidance FID 9.38 -> 2.62 (Table 2). **A student trained with flow matching on more than 50M samples from that model does not reach it (Fig. 11).** The flow-matching loss itself is the limit, not the data.

#### 4.9 [SPM](https://arxiv.org/abs/2611.25998) (2611.25998), [RISE-DMD](https://arxiv.org/abs/2612.01483) (2612.01483), [CoRe](https://arxiv.org/abs/2609.36245) (2609.36245), [MeanFlowAdvantage](https://arxiv.org/abs/2609.37670) (2609.37670), [DualHeads](https://arxiv.org/abs/2610.28858) (2610.28858)
Read: tables. All combine a reward with a distribution term. SPM (Table 2): GenEval 0.94 at 4 steps with image quality kept, while DiffusionNFT at 40 steps reaches 0.95 with ImageReward down to 0.30. CoRe (Table 1): a fixed video reward raises the score 0.636 -> 0.742 while motion collapses (dynamic degree 68.06 -> 27.78); the fix is refitting the reward on real videos.

#### 4.10 [FLaRe](https://arxiv.org/abs/2610.06666) (2610.06666): LLM plus flow, trained through the rollout
Read: whole paper. Answer loss back-propagated through the full rollout (Table 6): +3.8 points. One-step rollout 56.3, five-step 58.8, full 59.1. The gain is lost if the end point is detached. Several targets per condition is the largest data gain (51.9 -> 54.0 direct, 56.7 -> 59.7 decoded, Table 5); "diffusion models trained on few samples per condition tend to memorize them".

#### 4.11 [Self Forcing](https://arxiv.org/abs/2506.08009) (2506.08009) and [Diffusion Forcing](https://arxiv.org/abs/2407.01392) (2407.01392)
Read: tables. Self Forcing 84.31 against 82.32 for teacher-forced distillation (Table 2); needs a strong pretrained teacher. Relevant only for autoregressive rollout in time.

#### 4.12 TTS reinforcement: [F5R-TTS](https://arxiv.org/abs/2504.02407) (2504.02407), [Voxtral TTS](https://arxiv.org/abs/2603.25551) (2603.25551)
Read: tables. F5R (Table 1): WER 2.10 -> 1.48, SIM 0.698 -> 0.730. Voxtral (Table 6): preference optimisation improves WER in 9 of 10 languages (German 4.08 -> 0.83), Hindi gets worse (3.39 -> 4.99).

#### 4.13 [TACD](https://arxiv.org/abs/2610.02867) (2610.02867): few-step text-to-motion
Read: tables. Velocity matching on a fixed grid over-weights errors near the end point; capping that weight brings the FID of an 8-step student from 2.486 to 1.011-1.041 (Table 5). Table 1, 8 steps (R@1 / FID): TACD .479 / 1.041, distribution matching .426 / 1.829, consistency .394 / 2.908, reflow .370 / 3.341; teacher with 50 steps .455 / 0.541.

## 5. Distortion against realism

#### 5.1 [PMRF](https://arxiv.org/abs/2410.00418) (2410.00418)
Read: whole paper. Posterior sampling has exactly twice the minimum MSE. The best estimator with perfect realism transports the **posterior mean** to the data, so the flow starts from a regression output plus little noise (sigma 0.025-0.1).
- **Table 2, steps -> PSNR / FID: 3 -> 27.668 / 81.81; 5 -> 27.498 / 63.77; 10 -> 27.017 / 44.39; 25 -> 26.373 / 37.46; 50 -> 26.028 / 36.63; 100 -> 25.810 / 36.57.** Few steps give low error and low realism.

#### 5.2 [Flow Map Denoisers](https://arxiv.org/abs/2606.19802) (2606.19802), [FIRM](https://arxiv.org/abs/2609.12953) (2609.12953)
Read: tables, theorem statements. One model gives both ends: a short look-ahead (or 2 steps) has the best PSNR, a long look-ahead (or 25 steps) the best LPIPS/FID (Table 1 of each). FIRM Table 10 (toy posterior): one step puts 100% of the mass at the mean, 2 steps 23%, 4 steps 7%, 50 steps 0.5%.

#### 5.3 [Perceptual Flow Matching](https://arxiv.org/abs/2607.03524) (2607.03524)
Read: whole paper. Supervising the clean prediction in a pretrained feature space makes the regression target favour modes instead of the mean. SD3-M with 8 steps (Table 3): FID 33.93 / HPSv3 11.42, against DMD2 36.16 / 10.19 and LCM 34.18 / 9.19, without teacher. The feature network must be trained: a random ViT fails (CLIP 20.94 against 31.53, Table 6).

#### 5.4 [PMD](https://arxiv.org/abs/2611.26629) (2611.26629), [PCFlow](https://arxiv.org/abs/2608.10544) (2608.10544)
Read: tables. PMD (Table 6): mode-covering term alone has large diversity but poor quality (FID 56); GAN alone 34.19; both 24.12. PCFlow (Table 1): better FID than PMRF on faces (35.89 against 37.22), worse PSNR (24.44 against 25.85).

## 6. When the condition is ignored; alignment and auxiliary terms

#### 6.1 [Contrastive Flow Matching](https://arxiv.org/abs/2506.05350) (2506.05350)
Read: tables. Adds a term that pushes the velocity away from other samples' velocities. Without guidance (Tables 1, 2): SiT-B/2 42.28 -> 33.39, XL 20.01 -> 16.32; on top of representation alignment 27.33 -> 20.52 and 11.14 -> 7.29. With guidance the gain is small (2.09 -> 1.97, Table 4). Weight 0.05 is best, 0.15 degenerates.

#### 6.2 [REPA](https://arxiv.org/abs/2410.06940) (2410.06940), [REPA-E](https://arxiv.org/abs/2504.10483) (2504.10483)
Read: tables. REPA: SiT-L/2 18.8 -> 9.7, B 33.0 -> 24.4, XL 17.2 -> 7.9; weight 0.25-1.0 makes little difference (Tables 2, 3, 5). REPA-E: back-propagating the diffusion loss into the VAE destroys the latent space (FID 444.1, Table 6); the alignment loss may pass, the diffusion loss may not.

#### 6.3 Without an external encoder: [SRA](https://arxiv.org/abs/2505.02831) (2505.02831), [LayerSync](https://arxiv.org/abs/2510.12581) (2510.12581), [Self-Flow](https://arxiv.org/abs/2603.06507) (2603.06507), Semantic Self-Flow (ICLR 2027 submission)
Read: tables. SRA (Table 1): B/2 33.02 -> 29.10. **LayerSync on motion (MDM, HumanML3D, Table 4): FID 0.5206 -> 0.4801, R-Precision 0.7202 -> 0.7454.** Self-Flow: 8.3 -> 5.70 (Table 1), text-to-image 4.08 -> 3.61 (Table 2). Semantic Self-Flow: relations between objects are learned only when the noise mask hides one of the related parts; correct pairs 3% -> 37% while FID hardly changes (Table 1). FID does not see this failure.

#### 6.4 [Semantic Routing](https://arxiv.org/abs/2602.03510) (2602.03510): which LLM layer to use
Read: tables. GenEval / GenAI-Bench (Table 1): penultimate layer 64.54 / 74.96, uniform average of layers 66.51 / 76.82, learned routing per block 67.07 / 79.07; routing per time step is worse (63.41 / 76.20); deep fusion of the LLM's own layers is worst (60.95).

#### 6.5 Dynamism of a Trajectory (ICLR 2027 submission): the condition is put into the source noise
Read: main tables. Robot policies from 100 demonstrations: writing the coarse command into the source raises success from 45% to 73%; commands outside the training set are followed 60/65, 50/50, 50/50 times (Table 1), against 24/65, 7/50, 3/50 when the same command is given to a policy trained without it. "A flow that was never trained to carry a command in its source largely ignores it."

## 7. Small data, network size, regularisation

#### 7.1 [Hard-Clock FM](https://arxiv.org/abs/2612.16330) (2612.16330, Dec 2026)
Read: tables. Unconditional DiT-L/2 on about 5k images: FFHQ 18.06 -> 12.79, CelebA-HQ 17.50 -> 10.42 (Table 1). The gain reverses above 10-14k images. Extra noise on the interpolant gives the same gain (10.74, Table 4). Weight decay 0.2 alone 17.50 -> 14.48 (Table 3). At 2.5k images 19.84% of the plain model's samples are near-copies (Sec. 5.6). Plain FM gets worse after its optimum, so early stopping is needed.

#### 7.2 Memorisation: [2611.19587](https://arxiv.org/abs/2611.19587), [2605.06077](https://arxiv.org/abs/2605.06077), [2603.13419](https://arxiv.org/abs/2603.13419), [2609.26392](https://arxiv.org/abs/2609.26392), [2612.31842](https://arxiv.org/abs/2612.31842)
Read: result sections. Consistent points: over-fitting starts when parameters reach the order of the sample count and is harmful (2609.26392); more data delays it, larger models start earlier (2605.06077); the train/validation gap sits at middle noise levels (2603.13419); fresh noise per sample is an essential augmentation, a fixed noise vector per sample memorises almost fully (2612.31842); early stopping and strong regularisation beat a smaller unregularised model (2609.26392).

#### 7.3 [LightningDiT / VA-VAE](https://arxiv.org/abs/2501.01423) (2501.01423)
Read: Table 1. Cumulative FID: 19.50 -> rectified flow 17.20 -> logit-normal time 13.99 -> velocity direction loss 12.52 -> SwiGLU 10.10 -> RMSNorm 9.25 -> RoPE 7.13 -> aligned latents 4.29.

#### 7.4 [MAR](https://arxiv.org/abs/2406.11838) (2406.11838), [Drifting Models](https://arxiv.org/abs/2602.04770) (2602.04770), [CorrFlow](https://arxiv.org/abs/2610.24750) (2610.24750)
Read: tables. MAR: small per-token diffusion head 3.43 against cross-entropy 8.75 without guidance (Table 1); an L2 loss instead of the diffusion head gives FID above 100 (App. D.3). Drifting: one-step generator trained in a frozen feature space, FID 1.54 (Table 5), as good as a 100-step diffusion policy on robot tasks (Table 6); the feature network decides the result (Table 3). CorrFlow: a light refiner on the residual of the velocity gives a small gain (1.03 against 1.08).

## 8. Flow models for body motion

#### 8.1 DirectMotion (ICLR 2027 submission)
Read: whole paper. A 9.2M-parameter transformer on raw rotations: HumanML3D FID 0.046, R@1 0.548 (MoMask 0.116 / 0.490; a 596M latent model 0.058 / 0.522).
- **Table 4 (FID): linear path + velocity 23.427, linear + clean prediction 19.458, SO(3) path + velocity 19.969, SO(3) + clean prediction 17.479.**
- Table 3: adding redundant features (joint positions, velocities, contacts) makes it worse, 19.458 -> 23.929. Table 5: 6D rotations best (17.479; Euler angles 19.217). Table 9: 27.2M 16.243.
- Settings: width 256, 6 blocks, T5-base, weight decay 0, 8 steps, guidance 3.6-4.6, inference steps concentrated at high noise.

#### 8.2 [RoKiFlow](https://arxiv.org/abs/2609.30761) (2609.30761)
Read: main tables. **Letting text tokens read the noisy motion drops left/right accuracy to chance (52%) while R@3 falls by only 0.07; masking this direction restores it (79%), level with cross-attention.** With few steps, a flow trained with a frame-wise loss is 2-7 times as jerky as captured motion; a loss on relative rotations between frames fixes this without hurting text alignment (Fig. 1, Sec. 3.2). Forward-kinematics loss is called indispensable. On KIT-ML (under 4k motions): 61M parameters, dropout 0.3, EMA 0.9999.

#### 8.3 [HY-Motion 1.0](https://arxiv.org/abs/2512.23464) (2512.23464)
Read: method, Tables 1-4. 1B flow transformer; text is masked from motion for the same reason as RoKiFlow; motion attention limited to a 121-frame window at 30 fps; a separate LLM predicts duration. Instruction following 3.10 / 3.20 / 3.34 at 0.05B / 0.46B / 1B parameters (Table 4).

#### 8.4 [MotionHiFlow](https://arxiv.org/abs/2604.23264) (2604.23264)
Read: tables. Coarse-to-fine in time: one scale 0.051, two 0.038, three 0.032 (Table 2). Two-stream text-motion blocks 0.074 -> 0.045 and R@1 0.511 -> 0.557 (Table 3).

#### 8.5 [FlowCoMotion](https://arxiv.org/abs/2604.11083) (2604.11083)
Read: tables. Discrete tokens + continuous latent (Tables 3, 4) 0.061 / R@3 0.832 against latent only 0.087 / 0.796.

#### 8.6 [FlowMotion](https://arxiv.org/abs/2504.01338) (2504.01338)
Read: Table 3. Steps 1 / 5 / 10 / 20: FID 2.515 / 1.528 / 0.610 / 0.413, jitter 188 / 47.4 / 38.6 / 38.1.

#### 8.7 MoGeFi (ICLR 2027 submission)
Read: abstract, tables, objective. Average-velocity latent flow, 133M backbone, trained on its own short rollouts with a joint loss and a feature-statistics (Frechet) loss. Table 5: base backbone joint error 34.89 cm; with output supervision through the rollout 16.28; with explicit geometric feedback 8.41. The Frechet term lowers FID 0.178 -> 0.083 and joint error 11.01 -> 10.28 together.

## 9. TTS without an explicit alignment, and small-data evidence

#### 9.1 [F5-TTS](https://arxiv.org/abs/2410.06885) (2410.06885)
Read: whole paper. No durations: the characters are padded to the length of the audio and concatenated with the noisy mel. Starts from Gaussian noise; 32 steps, guidance 2 (App.).
- **Table 9: 158M model on LibriTTS (585 h), WER at 100K-600K updates 29.5 / 4.58 / 2.71 / 2.44 / 2.20 / 2.23. On LJSpeech (24 h) 5.64 / 2.93 / 3.26 / 3.90 / 4.68 / 5.25: it over-fits after 200K updates** (ground truth 2.36).
- Sec. 5.1: a plain adaLN DiT fed with padded characters "failed to learn alignment" until a small convolutional text encoder was added; MM-DiT "learned fast and collapsed fast". Sway sampling (more steps near noise) 2.84 -> 2.41.

#### 9.2 [E2-TTS](https://arxiv.org/abs/2406.18009) (2406.18009)
Read: tables. WER 2.0 against 2.2 for Voicebox on the same 50K h (Table 1; Voicebox is their reproduction). It needs far more training: Voicebox already has a good WER at 10% of the training, "owing to the use of frame-wise phoneme alignment". So alignment is mainly a small-data and training-speed advantage.

#### 9.3 [ZipVoice](https://arxiv.org/abs/2506.13053) (2506.13053)
Read: tables. **Spreading the text tokens evenly over the frames before the decoder: WER 1.69 with, 20.19 without (Table IV, 555 h, 123M).** Even a crude time alignment replaces most of the learning problem. Steps 1 / 2 / 4: 92.17 / 15.00 / 2.11, distilled 18.81 / 2.33 / 1.68 (Table VI).

#### 9.4 [ARCHI-TTS](https://arxiv.org/abs/2602.05207) (2602.05207), [DELTA-TTS](https://arxiv.org/abs/2607.04140) (2607.04140), [DiTAR](https://arxiv.org/abs/2502.03930) (2502.03930)
Read: tables. ARCHI-TTS: small model on 585 h 2.88 / SIM 0.55, on LibriHeavy 2.16 / 0.71 (Table 4). DELTA-TTS: pretrained TTS language model adapted with LoRA on 585 h reaches 1.75, better than F5-TTS on 100K h (2.00) (Table 2); Table 5, for this token model (not an acoustic decoder): a convolution module gives the largest gain, 2.59 -> 1.61, against 2.13 for the same number of parameters without convolution; training all 494M parameters is worse (1.97) than adapters (1.75). DiTAR: scaling the language model four times helps more (1.876 -> 1.695) than scaling the flow decoder (1.785) (Table 4).

#### 9.5 Joint tokenizer training: [Phoenix TTS](https://arxiv.org/abs/2608.11737) (2608.11737), [E2E-TTS](https://arxiv.org/abs/2606.09234) (2606.09234), [dots.tts](https://arxiv.org/abs/2606.07080) (2606.07080)
Read: tables. Phoenix (Table 6): tokenizer trained with the flow decoder 1.56, without 2.36. E2E-TTS (Table 1): 1.89 -> 1.56 (en). dots.tts (Table 2): distillation to 4 / 3 / 2 steps WER 2.94 / 3.21 / 3.43.

#### 9.6 [Low-resource TTS for Mansi](https://aclanthology.org/2026.iwclul-1.8/) (IWCLUL 2026)
Read: whole paper. 52 h of studio speech: fine-tuned F5-TTS 12.34% WER, VITS 29.98%, XTTS-v2 35.52% (Table 1). Pre-training on a language with the same script beats a related language with another script (12.68 against 16.54).

---

## 10. Answers to the six questions

### Q1. Interpolant, noise, time sampling, target, weighting

| Choice | Best evidence | Size of the effect |
|---|---|---|
| Path: linear | 3.3 (best of 61), 2.4 and 2.11 (same network, only the objective changed) | MOS +0.13 and +0.41 at 10 steps in 2.4; body-motion MOS 3.13 -> 3.44 in 2.11 |
| Path on SO(3) for rotations | 8.1, one paper | FID 19.458 -> 17.479 |
| Start: regression output or class statistics | for: 2.1, 2.2, 2.3, 2.7; tie: 2.10 | against a start from noise, MOS +0.14 to +0.25 at 12 or more steps, +1.45 at 2 steps; -0.025 in 2.10 |
| Start: source learned jointly | 2.7 diverges or gets worse; 3.12 collapses without regularisation | avoid |
| Coupling: independent | 3.10 | minibatch OT makes conditional generation worse, 9.996 -> 15.638 |
| Time: logit-normal instead of uniform, leaning toward noise | 3.3 (uniform 49.70 -> logit-normal 45.78), 3.1 (leaning toward noise 14.44 -> 8.62) | clear for images. CosyVoice 2 (1.3) and DirectMotion (8.1) train with uniform time |
| Output: clean, noise or velocity | 3.1, 3.2: irrelevant for small tokens. 2.8 and 8.1: clean is better at few steps | 2 steps: MOS 2.96 -> 3.98 against noise prediction; motion FID 23.427 -> 19.458 against velocity |
| Weighting: velocity loss | 3.1, 48 values per token | FID 5.76 -> 3.55, i.e. 38%, for a clean-predicting network |

- **Shift against token dimension.** The tested rule is shift = sqrt(tokens x channels / 4096) (3.6, 3.7). It was worth 23.08 -> 4.81 at 768 channels. At 32 channels the best shift is below 1 (3.8).
- [Inference] For 133 values and 40-400 frames the rule gives 1.1 to 3.6. Neighbouring frames are redundant, so treat 1 to 3 as a search range, not a prediction. If the flow starts from the regression output, the noisiest part of the path is never visited and the question mostly disappears.
- **Gaps.** No paper I read tests long-tailed conditions. None compares temporally correlated (Gaussian-process) noise with white noise for motion.
- **Correction to our notes.** `docs/proposal7/sources/lit_flow.md` says clean prediction with velocity loss is worth about 15%. That is the 768-value case. At 48 values per token it is 38%.

### Q2. Network design and regularisation

- **Aligned condition: add or concatenate it frame by frame.** All systems with durations in Section 1 do this. None needs cross-attention for content.
- **Raw text as input:** cross-attention or one-way joint attention. Two-way joint attention loses left/right (52% against 79%, 8.2). In TTS without durations MM-DiT "learned fast and collapsed fast", and a plain DiT learned the alignment only after a small text encoder was added (9.1).
- **Global conditions:** in-context tokens beat adaLN (3.1, 6.69 -> 5.49).
- **Wide head: no.** It hurts at low token dimension (3.6, 7.13 -> 11.70).
- **Size.** Working acoustic models on 5-24 h have 7-30M parameters in total (Section 2). In DiffSinger both 10 and 30 layers were worse than 20 (2.2). For motion, a 9.2M model beats a 596M latent model (8.1).
- **Convolution.** Most small TTS decoders in Section 2 are U-Net or WaveNet convolutions, but I found no ablation against attention for the decoder. In a speech-token model a convolution module was the largest single gain (2.59 -> 1.61, 9.4).
- **Regularisation.** Early stopping is needed (7.1, 9.1). Weight decay 0.2: 17.50 -> 14.48 (7.1). Dropout 0.3 for a 4k-clip motion corpus (8.2). Contradiction: DirectMotion uses neither (8.1).

### Q3. Why the condition is ignored, and what was measured to fix it

| Cause | Evidence | Measured fix |
|---|---|---|
| The input is not aligned in time: the network has to learn order, duration and motion together | 9.1 "failed to learn alignment"; 9.3 | even spreading over time 20.19 -> 1.69; real alignment 2.14 -> 1.80 (1.6) |
| At pure noise the best output is the conditional mean; with few steps this decides much of the path | 1.7; 5.2 (one step puts 100% at the mean, 4 steps 7%) | start from a regression output; no guidance on the first step |
| Neighbouring noisy frames already reveal the target, so the condition gets little gradient | 6.3, Semantic Self-Flow | hide the related parts with noise: 3% -> 37% correct |
| Noise leaks into the text representation | 8.2 | one-way mask 52% -> 79% |
| The condition is too weak at sampling, even if it is aligned per patch or by sparse anchors | 3.17, 1.6, 4.5 | guidance: WER 16.32 -> 1.85 and 6.85 -> 1.82; GenEval 0.24 -> 0.63. No effect with a full frame alignment (1.1) |
| The flow-matching loss has a floor | 4.8 | reward or discriminator step |

- A contrastive term helps mainly when guidance is off (6.1: 42.28 -> 33.39 without, 2.09 -> 1.97 with guidance).
- An auxiliary prediction of the condition gives small gains (3.1: 4.37 -> 4.14).
- [Inference] Our system has the first cause for sure: spoken text is neither aligned nor in sign order. An aligned plan removes that cause. The weak condition at sampling can remain, so guidance still has to be tuned.
- [Inference] Eight seeds giving the same motion is not a fault in itself. With an aligned input a decoder is close to deterministic, and distilled TTS also loses variation (1.8, pitch variation 0.6659 -> 0.4640). Low recognisability is the fault.

### Q4. Distortion-like evaluation

- The best estimator for squared error is the conditional mean. A perfect sample from the posterior has exactly twice that error (5.1). [Calculation] The average of K samples has 1 + 1/K times the minimum, so 1.125 for eight samples.
- Measured price: super-resolution PSNR 27.9 for regression, 24.7 for flow (3.5). PMRF: 3 steps 27.668 dB with FID 81.81, 100 steps 25.810 dB with FID 36.57 (5.1).
- [Inference] The number of steps is therefore a hidden knob on DTW. **Do not compare systems on DTW at different step counts.**
- [Inference] DTW to one reference should be reported on the regression output or a 2-4 step sample; realism and recognisability on the final sample. One model can serve both (5.2).
- Regression + flow from the regression output is the theoretical optimum for "lowest error at perfect realism" (5.1) and also what worked in TTS (2.1, 2.2).

### Q5. Training through the sampler

- **Gains.** WER 5.67 -> 1.79 (4.1); +3.8 points from full-rollout training of an LLM + flow model (4.10); GenEval 0.63 -> 0.95 (4.5); joint error 34.89 -> 16.28 cm in motion (8.7).
- **Direct gradient against RL.** For 4-step image models the reward gradient beat five RL methods and was the cheapest per iteration. For video it was the most expensive and did not beat the starting reward (4.6). One run per method. Pose sequences are small, so the image case is closer [Inference]. RL is for rewards without a gradient.
- **How much of the chain.** For 50-step image models, differentiating the last 1-5 steps is best (4.2). In FLaRe a 5-step rollout gets almost all of the gain: 56.3 with one step, 58.8 with five, 59.1 with ten (4.10).
- **Hacking.** Text rendering up to 0.936 while a held-out score falls 12.86 -> 5.05 (4.6). Video reward up, motion down 68.06 -> 27.78 (4.9). Diversity halved (4.4).
- **Safeguards with evidence.** Keep a distribution term (4.1, 4.8, 4.9) or KL (4.5). Start the content loss only once the generator works and match its gradient norm (4.1). Use more than one reward (4.5). Score with a recogniser that was not used in training and stop on it (4.6). With a plan stage, apply the reward to plan tokens (1.4).
- [Inference] A DTW loss through the rollout is a distance to one reference. Without a distribution term it pulls toward the mean of all plausible motions, which fits the shrunken dominant hand.

### Q6. What TTS teaches

- **Where content comes from.** Another tokenizer, same architecture: 1.68 to 18.68 (1.4). Another start point in the decoder, same input: between -0.66 and +0.23 points of WER in five systems (2.1, differences calculated from Table 4). Scaling the language model beats scaling the decoder, 1.695 against 1.785 from 1.876 (9.4). Feeding its hidden state as well as the tokens helps (1.5).
- **Alignment and data.** With an aligned input, 60 h gives WER 2.30 and 60,000 h gives 2.05 (1.1). Without it, 24 h over-fits after 200K updates and never gets below 2.93 (9.1). With 50,000 h the alignment-free model is as good (9.2).
- **Best with little data.** Durations + regression mean + small flow decoder. Matcha-TTS on 24 h: WER 2.09 against 1.97 for real speech through the same vocoder (1.2). F5-TTS on the same corpus: 2.93 at best against 2.36 for real speech (9.1). The two papers use different recognisers, so compare only the distance to real speech.
- **With 585 h**, a pretrained TTS language model with adapters reaches 1.75; training all its parameters gives 1.97 (9.4). [Inference] Sign language has no such pretrained model; a text LLM can only help the planning stage.
- **Limit of the analogy.** Speech follows the order of the text, sign order does not follow spoken text. Monotonic alignment tricks apply between sign plan and motion, not between text and motion. A phoneme inventory is small (61 units in 2.2) and every unit is frequent; a gloss vocabulary has a long tail. [Inference]

---

## 11. Choice -> evidence -> recommendation

For 7k-31k clips, 133-dimensional pose at 25 fps, frame-aligned condition. Numbers in brackets are entries above. The last column says how well the evidence carries over to sign motion.

| Choice | Evidence | Recommendation | Confidence |
|---|---|---|---|
| Where to spend effort | Decoder barely changes content (1.1, 2.1); tokens and plan do (1.3, 1.4, 9.4). Exception on 4.5 h (2.11) | Put pretraining, capacity and content losses into the plan stage | High in speech, untested for sign |
| Language model in the plan stage | Pretrained text LLM as start: Chinese 3.63 -> 2.96, hard set 11.75 -> 9.94, but English 4.29 -> 4.57 (1.3). Adapting a pretrained speech model on 585 h: adapters 1.75, all parameters 1.97 (9.4) | Pretrained text LLM with adapters, not full fine-tuning; compare with a small model trained from scratch | Medium |
| Form of the condition | Expanded to frames and concatenated in all small-data systems (Section 1); 20.19 -> 1.69 (9.3) | Repeat each sign embedding over its duration, add the relative position inside the sign, concatenate it to the noisy frame | High |
| Hard or soft boundaries | Hard at word level, soft inside: duration error 136.7 -> 96.3 ms (2.6). Sparse and forced alignment equal in WER (1.6) | Hard sign order, but let the decoder see the neighbouring signs, because sign boundaries are noisy and blend | Medium |
| Extra frame-level conditions | +0.19 MOS, more than any better loss (2.5) | Predict a few per-frame variables from the plan and feed them in: active hand, handshape class, location, movement or hold | Medium: the variables are my proposal |
| First decoder stage | Regression first, then the generative part (2.2, 2.9; similar split in 2.6) | L1 regression decoder, trained alone. It is also the baseline and the DTW output | High |
| Generative stage | Start from the regression output beats start from noise (2.1, 2.2; also 2.3, 2.7). Tie in 2.10 | Flow that starts from regression output + noise. Try starting at 25%, 35% and 50% of the path, and keep the start from pure noise as control. Condition on the plan; giving the regression output again as a condition hurt once (2.1), but Grad-TTS does it | Medium-high for the idea, low for the value |
| Alternative start noise | Per-phoneme statistics (2.7) | Mean and variance per sign from training frames, pulled toward the global values for rare signs. Do not learn them jointly | Medium: long tail untested |
| Path and coupling | 3.3, 2.4, 2.11, 3.10 | Linear path, independent coupling. SO(3) path as a later test (8.1) | High |
| Network output and loss | 3.1, 3.2, 2.8, 8.1 | Predict the clean pose, weight the loss as a velocity loss (clip near the data end), 6D rotations | High for the weighting, medium for clean output |
| Time sampling | 2.1, 3.1, 3.3, 3.6 | With a regression start: uniform over the remaining path. From pure noise: logit-normal toward noise, shift 1 to 3 | Medium |
| Steps | WER 2.4 / 2.2 / 2.1 at 4 / 8 / 32 steps (1.1); few steps cost naturalness (2.12) and give jerky motion (8.2, 8.6) | 4-10 steps, with a temporal loss | High |
| Guidance | No effect with full frame alignment (1.1), large with sparse anchors (1.6) or language-model states (3.17). On the first step it costs similarity at 2-3 steps (1.7) | Drop the condition in 10% of training samples (used in 3.17, 8.1, 8.2). Tune the scale from 1 to 2 on recognisability. No guidance on the first step if there are 4 steps or fewer and the input is aligned | Medium: papers disagree |
| Network | 2.2, 3.6, 8.1 | 5-30M parameters, width 256 or a little more, convolution + self-attention, no wide head. If raw text is an extra input, it must not attend to the noisy motion (8.2) | Medium |
| Regularisation | 7.1, 7.2, 8.2, 9.1 | Dropout 0.1-0.3, weight decay, EMA, new noise for every sample. Stop on held-out recognisability, not on the loss | Medium |
| Motion losses | 8.2, 8.7 | Relative rotation between frames and forward kinematics from the start | Medium |
| Adversarial loss | +0.05 to +0.18 on top of regression, fails alone (2.9); largest single gain at 2 steps (2.12) | Cheap alternative if the flow stage fails, or a last step on the hands | Medium |
| Durations | 1.82 -> 3.75 with a learned predictor (1.8); regression beats sampling, 2.7 against 3.4 (1.1) | Regression on log duration per sign. Always score with true and with predicted durations. Keep a plain signing-rate rule as baseline | High |
| Few-step distillation | 2.10, 2.12, 3.13 | Skip at first: 4-10 steps on 400 frames are cheap | High |
| Training through the rollout | 4.1, 4.2, 4.6, 4.10, 1.4 | Last step. Recogniser loss through at most 5 steps, with the flow loss or a discriminator kept on, or on plan tokens with KL. Not DTW alone | Medium |
| Which output to score | 5.1, 5.2 | Same step count for every system; regression or 2-4 steps for DTW, final sample for recognisability | High |

**Three cheap tests that would decide most of this**
1. True plan -> regression decoder. If recognisability is near the 70% of real motion, the decoder is solved and all remaining loss is in the plan. If it stays low, the plan lacks information, and a flow will not add it (1.1).
2. Same decoder with true and with predicted durations (1.8).
3. Same network, three outputs: regression, flow from noise, flow from the regression output (2.2). Score recognisability, DTW and hand range.

---

## 12. Search log

Searches of the first pass (web search; arXiv HTML read afterwards):
1. flow-matching TTS, small data, semantic tokens, WER ablation 2026 -> 2606.13989, 2509.09631, 2609.12728, 2603.25551, 2608.11737, 2602.05207.
2. flow matching ignores the condition, small text-to-motion data -> 2504.01338, 2604.11083, 2604.23264, 2609.30761, 2512.23464. **No paper on exactly this failure.**
3. diffusion transformer, small data, memorisation -> 2510.01378, 2609.26392, 2611.19587, 2605.06077, 2603.13419, 2612.31842, 2612.16330.
4. time shift and token dimension -> 2606.29059, 2601.16208, 2612.35523, 2610.06666, 2603.22283.
5. reward hacking, differentiable reward, few-step rollout -> 2609.36245, 2609.37670, 2606.11075, 2612.01483, 2611.25998, 2611.08240, 2606.19162, 2610.28858.
6. successors of PMRF -> 2608.10544, 2609.12953, 2611.26629, 2607.03524, 2610.20071, 2606.19802.
7. low-resource TTS, tokens + flow against end-to-end -> 2606.07080, 2606.09234, 2608.11737, 2601.09239, 2607.04140, 2606.18072.
8. recognition loss, few-step motion generator -> 2610.02867. **No motion paper with a recogniser loss through the sampler.**
9. guidance and ignored conditions, late 2026 -> snippets only, nothing on shortcuts through local context.
10. pretrained LLM backbone, layer fusion -> 2602.03510, 2610.24750.
11. low-resource TTS, few hours -> 2611.11179, 2602.04160, IWCLUL 2026.

Second pass:
12. flow matching from a coarse regression output, duration-aligned TTS -> 2505.12226 (read), 2506.16741 (read), 2410.12399, 2505.12800. **No 2026 paper with this ablation.**
13. sign production, durations, data-dependent prior, over-smoothing, October to December 2026 -> only the systems already in `A_slp_systems.md`. **No sign paper tests a regression or data-dependent start.**

## 13. Not read, partly read, not verified

**Found but not read:** SF-Speech (2410.12399), OZSpeech (2505.12800), OmniGen2 (2506.18871), Mask, Sample, Revise (2606.13989), States Before Pixels (2612.35523), Support-Conditioned Flow Matching (2605.13386), DiFlow-TTS (2509.09631), DSA-Tokenizer (2601.09239), One-Step Token-to-Waveform (2606.18072), Prediction Horizons in MeanFlow (2610.20071), Dispersive loss (2506.09027), 2601.22107.

**Abstract and first tables only (local ICLR 2027 submissions), not used above:** SCION, Dual Flow Matching, FlowBender, TIME, Hessian-Informed Flow Matching, MSFM. Selective Underfitting (2510.01378): abstract only.

**Sites:** OpenReview and ACM PDFs were not tried, as instructed.

**Not verified**
- Nothing here was measured on sign language. Section 11 transfers results from speech, body motion and images.
- MOS values are not comparable between papers. CoMoSpeech ranks DiffGAN-TTS and ProDiff below FastSpeech 2, their own papers rank them above (2.8-2.10). It also finds no gain from the shallow start that DiffSinger reports (2.10). I cannot tell which result is right.
- Low sampling temperature is standard in Grad-TTS and Matcha-TTS, but I found no ablation with numbers.
- Late-2026 preprints and ICLR 2027 submissions are not peer reviewed; several report one run per method (4.6, 7.1).
- In `docs/proposal7/sources/lit_flow.md` I checked only the JiT, SD3 and MeanFlow numbers. `docs/proposal2/evidence/M11_generator_foundations.md` was not checked.

### PrediFlow (added 24 Dec 2026)

**PrediFlow** — https://arxiv.org/abs/2512.13903 — Tian, Zheng, Liang. Read: abstract, Section III (method), Algorithms 1 and 2, start of Section IV; results tables not read.
- Task: human motion *prediction* (0.5 s observed, 2 s predicted) beside a robot, in DCT coefficients.
- A frozen stochastic predictor (SwiftDiff, one denoising step) gives a coarse prediction. A flow draws the residual to the truth: source N(0, I), residual scaled to unit variance, one Euler step.
- The refiner is conditioned on the coarse prediction, the observed human motion (tokens) and the robot motion (AdaLN). Several residuals are averaged or used one by one.
- So it samples a residual given the prediction. It does not start at the prediction and does not hide the condition: the counterpart of our `kind=sample`, not of the transport.
- Found by a web search of 24 Dec 2026 for flows that start at a deterministic motion estimate; FMPose3D (2602.05755), Ani3DHuman (2602.19089) and FlowMotion (2504.01338) came up as well, search summaries only.
