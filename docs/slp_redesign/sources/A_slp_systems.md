# A. Text-to-sign-language production systems, 2024 to December 2026

Literature notes for choosing the best-performing architecture for text -> 3D sign motion (SMPL-X, 133-D per frame; PHOENIX-2014T, CSL-Daily, How2Sign; "SOKE protocol"). Written 2026-12-23. Latent spaces are treated in more depth in `D_latents.md`, gloss planning and retrieval in `E_content_planning.md`. **The comparison table, the answers to the decision questions and the search log are at the end (Sections 8 to 10).**

## 0. Main results

1. **A predicted sign plan makes signing more recognisable, but only when it is laid out in time.** In SIGNER on CSL-Daily, reading the glosses through cross-attention gives a word error rate (WER) of 84.9; repeating each gloss over its predicted duration and mixing it only with its neighbours gives 55.1. Text-only SOKE scores 85.7 with the same evaluator, real motion 37.9. This agrees with the in-house pilots (Section 3).
2. **No published system joins such a plan to a generator of SEEL's level.** On PHOENIX and CSL-Daily the only SOKE-protocol numbers for a predicted plan come from SignSparK's retrieval mode, whose released code uses the identity of the test clip's signer.
3. **The plan evidence covers PHOENIX and CSL-Daily, not How2Sign.** How2Sign has no gloss labels. With predicted timed glosses and retrieved real poses, SignSparK reaches BLEU-4 1.18 there; from text alone 0.79; with poses of the test clip itself 3.40; real motion 3.52 (Orlando, Appendix F).
4. **A plan does not repair handshape.** Even with annotated glosses SIGNER stays 17 WER points behind real motion. The remaining loss sits between gloss and motion, where no paper measures handshape separately.
5. **Best comparable DTW-JPE:** SEEL, on all three corpora (PHOENIX 4.45/6.19, CSL 5.48/7.36, How2Sign 5.62/8.88), among text-only systems that predict their own length on the SOKE poses. Every lower printed number uses other target poses, retrieved clips or the test clip's length, or does not state its length policy (Section 2).
6. **DTW-JPE is close to blind to content.** A constant mean pose is level with trained systems, and cutting off half of every generated clip improves DTW while retrieval accuracy falls from 70% to 16% (Section 4.2).
7. **Discrete tokens or continuous flow is not decided by the literature.** No paper compares them on recognisability under equal conditions.

## 1. How to read this file

- **Read** = I read the paper's own text (PDF, PyMuPDF extraction). Partial reading is stated. "Calculated" = my arithmetic from printed numbers. Local copies: `/home/haipd/SLP/outputs/literature/A/<arXiv id>/paper.{pdf,txt}`.
- **SOKE protocol**: DTW-JPE and DTW-PA-JPE, Body / Hand (mean of left and right), accumulated DTW path cost, averaged over clips and not divided by path length. JPE removes only root or wrist translation; PA adds Procrustes alignment. Because the cost is a sum over the path, shorter or fewer target frames give lower scores.
- B4 = BLEU-4, WER = word (gloss) error rate, BT = back-translation (a sign-to-text model reads the generated motion). R@1 = top-1 retrieval of the right text. **BT and retrieval scores are comparable only inside one table**, so I give the ground-truth (GT) row whenever it is printed.
- "x/y" after a corpus name means Body/Hand. PHX = PHOENIX-2014T, CSL = CSL-Daily, H2S = How2Sign. T1 = Table 1.
- **Sign plan** = an explicit sequence of glosses (or sign clips), with or without durations, that exists before the motion is generated.

## 2. Which published DTW numbers can be compared

### 2.1 SignSparK, settled from the released code

**Text-only mode: yes, it uses the test clip's own length.** `signspark/pose_datasets_lmdb.py` sets `data_len = len(data['segment'])` for the test clip (line 235) and turns it into the length mask that `sample.py` passes to the network. Dropping all keyframes does not drop this mask, and the repository has no length predictor. The paper never mentions sequence length.

**Retrieval mode: yes, `train` uses the test clip's signer.** In https://github.com/JianHe0628/SignSparK_Retrieval, `pipeline.py` calls `dictionary.signer_of(s.video)`, where `s.video` is the test clip, and then looks up that signer's clip in the training split.
- The signer comes from the PHOENIX corpus files, test split included (`tools/make_signer_table.py`), and from the file name in CSL-Daily.
- The README says the same, and adds that "the original paper reports `--mode train` with sparse keyframes". So the paper's retrieval row most likely has the same advantage. The paper's own text does not mention how the signer is chosen.
- Length is *not* taken from the test clip: it is the sum of the retrieved clips plus 7 transition frames between signs. Glosses are predicted by default.
- When the signer is unknown, the code falls back to the most typical clip over all signers. No number is published for that setting, so the value of knowing the signer is unknown.

**`best_case` uses the test clip's own motion.** Its dictionary is cut from the test split, and a gloss that occurs in the sentence is taken from that same sentence. The README calls it an upper bound.

### 2.2 Numbers that must not be set against a text-only system

| Numbers (Body/Hand) | Test-side information or other difference | Evidence |
|---|---|---|
| SignSparK text-only: PHX 4.40/7.10, CSL 6.27/10.63, H2S 6.30/11.43 (T3) | test clip's length; own pose fits | released code |
| SignSparK re-run by others: SEEL T1 (4.88/6.73, 6.08/9.95, 6.24/10.76), SIGNTOK, BLANC, LaCRoS | test clip's length, if they used the released sampler | inferred |
| SOT 4.76/6.06, 6.87/4.43; SIGNTOK 5.16/6.48, 7.49/9.41, 8.54/11.07 | both build on SignFlow, whose only released sampling script uses the reference clip's length (`vis_csl.py`, line 73); SIGNTOK also has other poses | code for SignFlow, inferred for these two |
| SignSparK sign retrieval: PHX 3.51/4.82, CSL 4.89/6.56 (T3) | test clip's signer; real poses inserted; own fits | README statement and released code; not stated in the paper |
| SignSparK_Retrieval `train`: 4.86/5.12, 6.08/6.23 | test clip's signer; refitted poses | released code |
| SignSparK_Retrieval `best_case`: 2.74/3.09, 3.58/4.04 | the test clip's own signs | released code |
| SignSparK keyframe mode: 1.92/2.25, 2.02/2.71, 1.68/2.80 (T4) | three real poses per sign from the test clip | paper |
| GARD: 6.69/6.90, 7.73/9.32 | takes a gloss sequence; annotated or predicted is not stated | paper |
| MV-Sign H2S 4.98/7.95; M3T; BLANC; LaCRoS | other target poses; MV-Sign also cut idle frames out of the test clips | papers |

*Open case:* **SignNMFlow** (PHX 4.37/5.57, CSL 5.73/7.43, H2S 6.76/9.72) does not state its length policy. It should be neither dismissed nor counted as beating SEEL until its authors or code settle this. Its How2Sign poses are also different.

## 3. Systems with an explicit sign plan

In-house pilots (validation, not in any paper) found that a small network given the reference gloss order aligned to time beats the best end-to-end model, and that text -> predicted gloss -> time-aligned regression doubles sign recall. This section therefore asks what the published plan systems do and where they still fail. `E_content_planning.md` has more on the gloss translators themselves.

### 3.1 What conditions the motion, and where durations come from

| System | Gloss source | What conditions the motion | Durations |
|---|---|---|---|
| **SIGNER** (2506.07460) | predicted, released mBART of Spoken2Sign | the embedding of each gloss, repeated for its duration; in every layer it sets a scale and shift per time step, followed by a convolution over 3 steps | 2-layer MLP on the gloss embedding; total length is the sum. The source of the training durations is not stated |
| **SignSparK retrieval** (2603.10446) | predicted, own mBART (release: test WER 58.9 PHX, 49.5 CSL) | first, middle and last pose of one real clip per gloss, held fixed, plus the sentence | paper: keyframes 8 frames apart; release: clip lengths plus 7 transition frames |
| **GARD** (2606.21234) | gloss sequence, origin not stated | current gloss, previous gloss and the previous sign's motion, joined by self-attention; one sign at a time | predictor reads the previous motion and both glosses; training boundaries from a pretrained recogniser |
| **Spoken2Sign** (2401.04730) | predicted, mBART (dev B4 29.27 PHX, 31.88 CSL) | no motion network: the real clip with the highest recogniser confidence | sign: the clip's own; transition: 4-layer MLP on the joints before and after (mean error 1.04 frames; 1.83 for a fixed 4) |
| **Sign Stitching** (2405.07663) | predicted (test B4 18.11 PHX) together with durations, face and filter cut-off | no motion network: a dictionary clip, resampled | predicted per gloss, then the whole sequence is resampled "to match the ground truth" |
| **SignRR** (2608.28568) | **annotated** | the joined real clips; glosses only set the total length | clip lengths plus a predicted offset |
| **BRAID** (2605.14705) | LLM with retrieved examples | dictionary clips; a diffusion model repaints only the joins, two signs at a time | predicted per sign pair, and again per sentence |

### 3.2 Representation, loss and remaining failures

| System | Motion representation | Generator and loss | Remaining failures (reported or visible in the tables) |
|---|---|---|---|
| **SIGNER** | 43 joints x (position, 6-D rotation, velocity) plus jaw and face, 529-D; separate tokens for body, hands, face | discrete diffusion, 14 layers, 512-d, 50 steps; log-likelihood of the clean tokens | depends on the gloss translator (WER 55 to 70 over four of them); 17 WER points behind real motion even with annotated glosses |
| **SignSparK retrieval** | 6-D rotations, one network per part | flow matching + reconstruction + velocity loss, 2:1:1 | "near-average poses" without keyframes (author, GitHub issue 5); no recognisability score for predicted glosses in the paper; weak on How2Sign (Section 3.3) |
| **GARD** | root and joint positions plus 6-D rotations | diffusion, noise MSE, guidance 7, 1000 steps, then refinement of each join and of the full sequence | slow; body DTW-JPE 4 to 9% worse than its own SOKE run (hands 5 to 12% better) |
| **Spoken2Sign** | SMPL-X fits, joined in joint space | L1 on the transition length only | too few text-gloss pairs; pose-fitting errors, above all depth |
| **Sign Stitching** | joint angles on one skeleton | interpolation and a low-pass filter | DTW-MJE 2 to 5 times worse than regression models; isolated dictionary clips give half the B4 of clips cut from continuous signing (3.12 against 6.67) |
| **SignRR** | 61 joints | deterministic residual autoencoder per part; smooth L1 weighted towards the hands, velocity | no mouth or eyes; unseen glosses replaced by the closest spelling; all compared methods sign a few frames late |
| **BRAID** | SMPL-X, MANO, FLAME | diffusion; reconstruction and velocity loss weighted towards hands and face | no facial grammar; errors of the 3D fits |

### 3.3 What the plan buys

One evaluator, all systems retrained on the same representation (SIGNER T4; DTW on its own scale):

| | WER CSL | WER PHX | DTW-JPE CSL | DTW-JPE PHX |
|---|---|---|---|---|
| SOKE, text only | 85.69 | 87.74 | .256/1.283 | .231/1.102 |
| G2P-DDM, glosses | 74.28 | 88.00 | .249/1.248 | .236/1.138 |
| NAT-EA, glosses with durations, mixed over the whole sentence | 67.80 | 75.65 | **.532/1.598** | **.453/1.475** |
| **SIGNER**, glosses with durations, mixed locally | **55.05** | **67.16** | .242/1.189 | .229/1.096 |
| Real motion | 37.86 | 39.32 | | |

- SIGNER closes 64% (CSL) and 43% (PHX) of the gap between SOKE and real motion; NAT-EA 37% and 25% (calculated).
- **A time-aligned plan can cost a lot of DTW.** NAT-EA has the second-best WER and about twice SOKE's body error. SIGNER shows that this cost is not necessary.

How2Sign, one system and one scorer (Orlando, 2612.31740, T1 and Appendix F; SignSparK's released model):

| SignSparK is given | B4 |
|---|---|
| nothing relevant (motion of another test sentence) | 0.52 |
| the text | 0.79 |
| the text, predicted timed glosses, real poses from training clips | 1.18 |
| the text and poses of the test clip (oracle) | 3.40 |
| *real motion* | 3.52 |

So a predicted plan with real examples closes about 22% of the gap on How2Sign, text alone 9% (calculated). The oracle result shows that the generator can carry the content when the poses are right.

### 3.4 Which parts of the plan matter

| Part | Measured effect | Source |
|---|---|---|
| Laying glosses out in time | WER 84.90 -> 72.52 | SIGNER T1, CSL |
| Mixing only with neighbouring steps (3-step convolution) | WER 72.52 -> 55.05, B4 7.85 -> 15.60 | SIGNER T1, CSL |
| Quality of the gloss translator | WER 55.05 to 70.48 over four translators, B4 only 14.78 to 15.60; annotated glosses 54.70 | SIGNER T3a |
| Duration errors | random error of up to 4 (unit not stated): WER 55.05 -> 60.74. True durations: WER 57.76 (no gain), hand DTW -62% | SIGNER T3b |
| True total length | joint error 53.70 -> 47.61, B4 10.96 -> 10.28 | SignRR T4 |
| Exact sign boundaries in training | uniform cuts instead of a recogniser: B4 10.96 -> 10.58; 16-frame jitter costs at most 0.42 | SignRR Sec. 4.4 |
| Knowing the previous sign | WER 76.24 -> 72.71; with refinement of the full sequence 63.24 | GARD T2, T3 |
| Real clips as the starting point | WER 80.98, against 90.02 for a repair network that starts from content-free motion and reads glosses by cross-attention | SignRR T6, annotated glosses |
| Learned repair of joined clips | WER 81.50 -> 81.11 (random clips) and 83.78 -> 80.98 (selected clips); joint error -21 to -23% | SignRR T5 |
| Attention between body, hands and face | WER 61.31 -> 55.05, B4 13.27 -> 15.60 | SIGNER T2, CSL |
| Extra reconstruction and velocity losses on top of flow matching | hand joint error 3.97 -> 3.91, far inside the spread of 1.4 | SignSparK T6, keyframe mode |

Reading: alignment and local mixing carry the content; rough durations and rough boundaries are good enough for that; precise timing matters for DTW only; the gloss translator should be judged by WER, because BLEU-4 hides the difference.

### 3.5 What a plan leaves unsolved

- **From gloss to motion.** SIGNER stays 16.8 WER points behind real motion even with annotated gloss (calculated). *Correction, 23 Dec 2026:* its 0.35-point difference between annotated and predicted gloss is not the cost of predicting the gloss. The paper does not say which gloss the WER is counted against; the value fits a score against the gloss that was fed in (`E_content_planning.md` 1B). My reading: handshape, palm orientation and hand choice belong to the second part. SIGNER does not measure them.
- **Hands and arms together.** In gloss-to-pose with annotated glosses, real fingers on generated wrists recover only 2.2 of 14.5 WER points and real arms 0.6 (PIDiffSign Sec. 4.6). The authors conclude that the coordination of handshape with arm location is missing.
- **Corpora without glosses.** SignSparK leaves How2Sign out of its retrieval table "due to its lack of gloss annotations". MV-Sign's LLM pseudo-gloss, not aligned to time, changes PA error by 2% or less.

## 4. Cross-system evidence

### 4.1 Recognisability against the ground-truth ceiling of the same evaluator

| Evaluator (source) | Corpus | GT | Systems | Share of GT (calculated) |
|---|---|---|---|---|
| SiCLIP R@1 (SEEL Table 1; GT from MaDiS Table 6) | CSL | 59.10 | SEEL 41.84, MaDiS 38.61 | 71%, 65% |
| | PHX | 68.85 | SEEL 62.46, MaDiS 57.94 | 91%, 84% |
| | H2S | 41.33 | SEEL 36.05, MaDiS 34.27 | 87%, 83% |
| Uni-Sign BT, B4 (LaCRoS Tables 1, 5) | CSL | 22.7 | LaCRoS-3B pretrained, greedy 13.5; MaDiS 4.82; SOKE 0.30; SignSparK text-only 0.24 | 59%, 21%, 1%, 1% |
| | PHX | 19.0 | 15.2; 5.80; 3.17; 0.35 | 80%, 31%, 17%, 2% |
| | H2S | 12.5 | 5.10; 1.00; 0.93; 0.78 | 41%, 8%, 7%, 6% |
| SIGNER's SMPL-X evaluator, B4 (Table 4) | CSL | 22.44 | SIGNER (predicted gloss) 15.60; SOKE 4.09 | 70%, 18% |
| | PHX | 20.73 | SIGNER 11.46; SOKE 5.52 | 55%, 27% |
| SeRV: Uni-Sign on reprojected 2D, B4 | H2S | 8.2 | SeRV 3.67, MaDiS 3.04, SOKE 2.70 | 45%, 37%, 33% |
| SignSparK scorer, B4, **oracle keyframes** (Table 4) | PHX / CSL / H2S | 14.77 / 6.83 / 3.37 | 11.70 / 5.85 / 2.99 | 79%, 86%, 89% |
| SLRTP2025 scorer, B4 | PHX | 12.78 | SignFML 12.58; A2V-SLP 13.31; gloss + dictionary winner 12.06; Progressive Transformers retrained 12.1 | 98%, 104%, 94%, 95% |

Two warnings. The same MaDiS checkpoint reaches 65-84% of the ceiling with SiCLIP and 8-31% with Uni-Sign, so "how good are we" depends on the reader. The SLRTP2025 scorer is saturated: a 2020 baseline retrained with a small loss fix reaches 95% of ground truth (2606.22959, Table 4).

### 4.2 What a DTW value means

| Observation | Numbers | Source |
|---|---|---|
| A constant mean pose is as good as real systems | PA Body/Hand: PHX 5.57/1.26 (best trained rows 5.71/1.20, LaCRoS 5.98/1.26); CSL 7.92/1.75 (LaCRoS 7.82/1.43); H2S 7.68/2.11 (LaCRoS 8.91/2.10). BT of the mean pose is 0.00-0.10 | LaCRoS, Table 1 |
| Humans differ almost as much on the same sentence as on another one | per-frame hand JPE on CSL: same sentence, other signer 47.6 mm; other sentence 69.0 mm; generators 57-58 mm | SIGNTOK, Table III |
| Models sit nearer to random pairs than humans do | DTW relative to random pairs: human-human .74 PHX / .59 CSL; models .86 / .76 | Conditional Collapse, Sec. 6.2 |
| Deleting half of the output improves DTW | keep 50% of frames: PHX 5.33/6.92 -> 4.85/6.27 while R@1 70.25 -> 16.36; CSL 6.79/8.54 -> 6.53/8.35 while R@1 82.31 -> 43.45 | SRVQ, Table 6 |
| The lowest DTW-MJE in a challenge came from outputs 2.46 times too long and B4 2.05 | .0403 against .0448 for the winner with B4 12.06 | SLRTP2025, Table 2 |
| Real signs stitched together: BLEU-1 x2-3, DTW-MJE 2-5 times worse | mDGS B1 7.18 -> 18.64, DTW .2245 -> .637 | Sign Stitching, Table 4 |
| Changing the target poses moves DTW more than any model change | the same SOKE model on cleaned targets: PA 7.92/3.07 -> 4.58/1.95 | MV-Sign, Table 1 |
| More residual levels raise retrieval and worsen DTW | six residual levels against one: R@1 +4.5/+12.8 points, DTW 8-13% worse on the body | SRVQ, Table 1 |

## 5. Systems, one entry each

### 5.1 Motion tokens and language models

**SEEL (2611.33588, 25 Nov 2026, Imperial).** https://arxiv.org/abs/2611.33588. Read in full.
- *System.* Text only. 133-D SOKE fits; three VQ streams (96/192/192 codes, 512-d, stride 4) that start from random weights and are trained **together with** the generator, a Qwen3-0.6B masked language model; EOS on a 100-token canvas; 25 unmasking steps at temperature 0; no guidance mentioned. 150 epochs per corpus, two H200 GPUs with 96 GB each, 66 GPU hours, no sign pretraining.
- *Two training signals.* REG: the token loss is weighted by the motion error of 8 candidate codes, computed over 16 decoded frames relative to the pelvis. GET: gradients pass between generator and tokenizer.
- *Results (Table 1, test).* All/Body/Hand/R@1: CSL 10.86/5.48/7.36/41.84; H2S 10.93/5.62/8.88/36.05; PHX 8.47/4.45/6.19/62.46.
- *Ablations.*

| Variant (All / R@1) | CSL (Table 2) | H2S (S2) | PHX (S3) |
|---|---|---|---|
| Two stages, frozen tokenizer | 13.81 / 31.49 | 13.56 / 27.21 | 10.32 / 51.81 |
| Naive end-to-end | 14.41 / 30.58 | 14.43 / 26.67 | 10.90 / 49.42 |
| REG only | 12.38 / 36.64 | 12.50 / 31.81 | 9.63 / 56.68 |
| GET only | 11.73 / 37.47 | 11.86 / 34.20 | 9.18 / 58.45 |
| Both | 10.86 / 41.84 | 10.93 / 36.05 | 8.47 / 62.46 |

  Net effect -18 to -21% DTW and +9 to +11 points R@1. The same signals on the *autoregressive* SOKE-Qwen3 (Table 6, CSL): 7.29/9.59/25.05 -> 5.75/7.64/39.27. With FSQ instead of VQ (S6): 6.82/8.83 -> 5.56/7.43. Candidate errors measured in latent space instead of motion space: 13.07 instead of 12.38 (S5).
- *People.* 6 professional CSL signers, 25 clips, /10: SignSparK 5.17, MaDiS 6.13, SEEL 7.20, GT motion 8.50, GT video 9.20.
- *Limits.* No BT and no gloss recognition; no seeds; does not cite SignNMFlow; the code link returned 404.

**MaDiS (2601.19577 v2, Mar 2026, Imperial).** https://arxiv.org/abs/2601.19577. Main text read.
- Text only; frozen SOKE tokenizer; Qwen3-0.6B masked language model; 200 epochs of pretraining on the three corpora together, then 150 per corpus; 25 steps; EOS length.
- *Ablations (CSL Body/Hand/R@1).* Pretraining signals: none 6.93/9.27/31.49 -> token 6.81/8.90/33.01 -> +latent 6.22/8.39/35.96 -> +physical space 5.99/7.96/38.61 (Table 2). Unmasking with temporal checkpoints: none 6.61/9.05/32.81 -> 5.99/7.96/38.61 (Table 3). Mixing the three part streams with learned experts instead of averaging: 6.35/8.50/35.95 -> 5.99/7.96/38.61 (Table 4).
- DTW correlates more weakly with signers' ratings than SiBLEU and SiCLIP (Fig. 7b). GitHub issue 1: a third party reproduced the DTW numbers from the released weights within 1%, but not SiBLEU.

**SOKE (2411.17799 v3, ICCV 2025).** https://arxiv.org/abs/2411.17799. Read in full.
- Text, language tag and a **word-level sign dictionary**; three VQ-VAEs, stride 4; mBART-large fine-tuned; one model for three languages; parallel heads for body and hands.
- *Ablations (PA, hand).* One whole-body tokenizer -> three part tokenizers: H2S 3.56 -> 2.35, CSL 3.35 -> 1.71, PHX 3.23 -> 1.38 (Table 4). Dictionary: 3.10 -> 2.35, 2.17 -> 1.71, 1.85 -> 1.38 (Table 2). Monolingual -> multilingual: 3.07 -> 2.35, 3.04 -> 1.71, 2.85 -> 1.38 (Table S8); SignNMFlow finds no such gain.
- *Code facts.* The author advises against BT as a guide (issues 1, 3). The default metric in the code is JPE although keys say PA (issue 6). Users re-running it get hand errors within about 5-10% of the paper.

**LaCRoS (2612.15280, 9 Dec 2026, Surrey).** https://arxiv.org/abs/2612.15280. Read in full. The most controlled comparison of tokenizers.
- Text only. Own SMPL-FX fits. Body, two hands and face with 3 residual levels, 5-frame segments at 25 fps; **the wrist rotation is coded with its hand**; coarse codes aligned to Llama word embeddings; **forward-kinematics loss on elbows and wrists**; Llama 1B/3B/8B fully fine-tuned writes only the coarse codes, a 9.1M-parameter decoder adds the rest; optional pretraining on 1.55M clips.
- *Results (Table 1; Uni-Sign B4, PA Body/Hand).* All tokenizers with the same Llama-1B:

| Tokenizer | H2S | CSL | PHX |
|---|---|---|---|
| SOKE | 1.51, 8.86/2.20 | 2.48, 7.96/1.47 | 6.08, 5.84/1.26 |
| SeRV | 1.62, 8.89/2.06 | 2.82, 7.89/1.45 | 9.20, 5.71/1.20 |
| LaCRoS | 2.36, 8.91/2.10 | 7.00, 7.82/1.43 | 11.0, 5.98/1.26 |
| LaCRoS-3B + pretraining | 4.71, 9.02/2.09 | 11.9, 7.77/1.39 | 13.5, 5.92/1.25 |
| Ground truth | 12.5 | 22.7 | 19.0 |

  DTW moves by at most 3% while CSL BLEU-4 rises 2.8-fold.
- *What the tokenizer alone destroys (Table 3, B4 of reconstructed ground truth).* GT 12.5/22.7/19.0 (H2S/CSL/PHX): SOKE tokenizer 2.18/3.62/6.41, LaCRoS 7.12/15.9/15.5, without the kinematics loss 6.00/13.5/14.4, wrist not coded with hand 4.98/12.7/13.9. Hand error is the same (3.85 against 3.97 mm on CSL); arm error is not (27.8 against 11.8 mm). Pasting only LaCRoS arms and wrists into the baselines recovers most of the gap.
- *Generation (Table 4, B4 H2S/CSL/PHX).* One code 1.37/2.84/8.24; +refining levels 1.65/4.00/8.91; +word alignment 2.15/4.86/10.9; +wrist in hand 2.18/7.21/12.3; +kinematics loss 2.36/7.00/11.0. Eight levels reconstruct better (18.2 on CSL) and generate worse (5.53).
- *Scale (Table 5).* CSL: 1B 7.00, 3B 8.93, 8B 9.49; with pretraining 9.04, 11.9, 12.1; 3B pretrained with greedy decoding **5.10/13.5/15.2**.
- *Limits.* Own poses; does not compare SEEL or SignNMFlow; code not yet released. On SOKE fits with Llama-1B: LaCRoS 1.00/7.46/10.2 against the SOKE tokenizer 0.76/2.41/3.64, so the gain does not depend on the new poses.

**SRVQ (2611.06781 v2, 8 Nov 2026, Trento).** https://arxiv.org/abs/2611.06781. Main paper and supplement read.
- Text only at test time; the first residual level is trained with words and gloss segments; masked transformers; length predictor; guidance 2.5; 10 steps.
- Table 1, R@1 (GT 87.0 CSL / 71.0 PHX): SOKE 51.96 / 24.14; coarse level only 77.81 / 57.48; full 82.31 / 70.25.
- Ablations (R@1 CSL/PHX): no alignment 72.96/52.96, text 75.60/58.88, text + gloss 82.31/70.25 (Table 2); sentence vector only 75.34/41.28 -> plus word tokens 82.31/70.25 (Table 4); levels 1/2/4/6: 61.21/65.89/68.85/70.25 on PHX (Table 5).
- Three seeds: R@1 82.74 +/- .45, DTW +/- .02 (Table 18). On PHX the generated motion (70.25) beats the *reconstructed ground truth* (64.49, Table 13), a sign that the retriever rewards text-like motion.

**SeRV (2609.05742 v2, 13 Oct 2026).** https://arxiv.org/abs/2609.05742. Read in full.
- ASL only; frozen T5; one whole-body residual tokenizer (3 levels) with sentence and word alignment; hierarchical GPT.
- Same tokenizer, other generators (Table 5, H2S): flat AR 7.73/10.41, two-stage 7.21/9.86, hierarchical 6.44/9.16. OpenASL: 13.43/15.33 -> 8.81/11.10.
- Alignment losses (Table 4): H2S 6.82/9.63, B4 2.89 -> 6.44/9.16, 3.67; OpenASL B4 3.90 -> 4.82. The alignment weight that reconstructs best is not the one that generates best (Table 9).
- The authors state that handshape and palm orientation receive no supervision.

**Uni-SLTP, "Bridging the Gap" (2608.09045, ACM MM 2026).** https://arxiv.org/abs/2608.09045. Read in full.
- Text only at test time; the first residual level is trained with CTC on glosses; mBART trained for translation and production together. PA only.
- PHX 5.54/1.67, B4 12.04 (SOKE without dictionary 6.16/1.85, 10.43); CSL 6.28/1.65, B4 12.01 (7.58/2.17, 10.31) (Table 2). No GT row for BT.
- **The language model hardly matters**: Llama-3.2-1B, Gemma, mT5, mBART all give B4 11.32-11.97 (Table 6). Residual depth 1 -> 3: body 7.71 -> 5.80, B4 8.64 -> 11.94; a fourth level adds nothing (Table 8).

**M3T (2603.23617 v2, Sep 2026, Surrey).** https://arxiv.org/abs/2603.23617. Method, tables and training appendix read.
- Text only; finite scalar quantisation for body, hands, face; mBART-large (396M parameters), 200 epochs; EOS when any stream stops.
- Table 1: JPE 4.86/9.44 (H2S), 4.63/9.28 (CSL), 4.02/8.55 (PHX) on its own fits. Body below SEEL by 10-16%, hands above by 6-38%.
- Adding a sign-to-text loss: B4 1.58 -> 1.72, 4.74 -> 5.80, 10.16 -> 10.58 (GT 2.04, 7.11, 11.84); hands improve on CSL and PHX and get worse on H2S in JPE (8.94 -> 9.44) (Tables 1, 2).
- FSQ instead of VQ: hand vertex error 5.61 -> 4.94 mm, code use 73% -> 98% (Table 3).

**BLANC (2610.24109, 16 Oct 2026, Yonsei).** https://arxiv.org/abs/2610.24109. Read, including appendix E.
- Text only; **hands at stride 2, body at stride 4**; block-wise discrete diffusion whose block lengths come from a learned clock; hands re-predicted once with the body fixed. Own poses, baselines retrained on them.
- Table 1 (JPE, B4): PHX 7.33/7.00, 9.85 (GT 13.36); CSL 9.54/8.25, 2.13 (GT 7.35). SOKE without dictionary: 8.69/8.07, 5.13; 9.63/8.70, **2.66** (BLANC loses BT on CSL).
- Table 3 (PA, B4): token-by-token AR 9.10/1.69, 6.37; fixed blocks of 5-20 are *worse* (10.95-11.79); learned block lengths 7.58/1.48, 9.85.
- Table 10, B4 of reconstructed ground truth: SOKE tokenizer 11.04 of 13.36 (PHX) and 5.55 of 7.35 (CSL). **This contradicts the size of LaCRoS' finding**: with BLANC's own translator the SOKE tokenizer keeps 76-83%, with Uni-Sign 16-34%.

**SignGPT (2609.21709, Tsinghua/Tencent).** https://arxiv.org/abs/2609.21709. Main paper and appendices A-C.2 read.
- Llama-3.2-1B with LoRA; body-to-hand conditioned VQ; 1000 + 300 + 100 epochs; joint positions.
- Useful ablations: initialising motion-token embeddings from the codebook instead of at random: average error 10.54 -> 4.36 (PHX), 8.85 -> 4.82 (H2S) (Table 12). Parallel heads instead of serial tokens: 5.48 -> 4.36 (Table 13). Body-to-hand conditioning in the tokenizer: about zero (Table 10).
- **Table 1 cannot be used**: it prints SOKE at 2.58/5.89 (PHX), which matches neither metric in the SOKE paper.

**MV-Sign (2611.07811, 5 Nov 2026).** https://arxiv.org/abs/2611.07811. Read in full. *Prints lower How2Sign numbers than SEEL, on other targets.*
- SOKE's generator (mBART-large) with new How2Sign poses (AiOS + WiLoR, repaired with the side view), GPT-5.2 pseudo-gloss, retrieved ASL Citizen tokens, one tokenizer that encodes body and hands jointly.
- Table 2: JPE 4.98/7.95. **Nearly all of the gain is the data** (Tables 1, 5, PA): SOKE on NSA poses 7.92/3.07; the unchanged SOKE on the new poses 4.58/1.95; +pseudo-gloss 4.49/1.96; +retrieval 4.52/1.94; +joint tokenizer 4.58/1.86.
- Idle intervals were cut from all splits: 16.8% of the test frames, 58% of the test clips (Table 16). This lowers an accumulated DTW by itself. The authors call the table "an end-to-end pipeline comparison", not a model comparison. Poses and code are announced at https://github.com/ronggong000/MV-Sign.
- Retrieval detail (Table 11): the 10 most informative tokens of a dictionary sign work better than the whole clip (hand 7.95 against 8.17-8.40).

**T2S-GPT (2406.07119, ACL 2024).** https://arxiv.org/abs/2406.07119. Main text read. Variable-length tokens and a duration transformer; PHX B4 11.87 (GT 14.34). Fixed stride-4 tokens instead: 8.39; no duration model: 9.39 (Table 3). No DTW.

### 5.2 Flow matching and diffusion

**SignNMFlow (2609.33339, 27 Sep 2026).** https://arxiv.org/abs/2609.33339. Read in full, including the appendix.
- Text only; unit quaternions for 41 joints plus expression; mBART-large **fine-tuned jointly**; 8-layer decoder (512-d); predicts the clean sample; 300 epochs; a small network corrects geodesic paths towards natural poses; 5 Euler steps; 233M parameters.
- Tables 1-2: JPE PHX 4.37/5.57, CSL 5.73/7.43, H2S 6.76/9.72. Multilingual version about equal.
- Ablations on CSL (Table 3, Body/Hand): straight line in quaternion space 6.84/9.73; geodesic 6.14/8.05; plus naturalness correction 5.73/7.43. 6-D rotations with straight lines 6.70/9.25. Velocity instead of clean-sample prediction: 6.44/8.13 (Table 5). More than 5 steps bring nothing (Table 8).
- *Limits.* **Length policy not described anywhere** (searched the text). BT B4 of 16.88 on H2S exceeds the ceiling every strong evaluator reports. No official code, no seeds.

**SignSparK (2603.10446 v4, ECCV 2026, Surrey).** https://arxiv.org/abs/2603.10446. Paper read; supplement not accessible (Springer). Released code read.
- One U-Net per part, conditional flow matching with a reconstruction loss, multilingual CLIP text, 10 steps, 0.01 s per clip. Trained to fill in motion between sparse real keyframes.
- *Three modes (Tables 3, 4; JPE).* Text only: PHX 4.40/7.10, CSL 6.27/10.63. Predicted glosses with three retrieved keyframes each: **3.51/4.82, 4.89/6.56**. Oracle keyframes: 1.92/2.25, 2.02/2.71. Retrieval against text only: hand -32% and -38%, body -20% and -22%.
- *Text-only mode is weak.* The author writes that it "predicts near-average poses" (GitHub issue 5). Others measure BT 0.24-0.78 for it (LaCRoS Table 1) and 0.00-0.72 (SIGNTOK Table I).
- *Length and signer.* The released text-only sampler uses the test clip's length; the released retrieval mode uses the test clip's signer (details in Section 2.1).
- *Released retrieval pipeline* (https://github.com/JianHe0628/SignSparK_Retrieval, 1 Oct 2026). Text -> gloss (mBART; test WER 58.92 PHX, 49.49 CSL) -> training clips -> 7-frame transitions. `train` mode PHX 4.86/5.12, CSL 6.08/6.23: against SEEL hands 15-17% lower and body 9-11% higher, on other poses. Three poses per sign or the whole clip give the same result.
- *Losses and keyframes (Table 6, keyframe mode).* Joint error Body/Hand: flow loss alone 1.61/3.97, all three losses 1.60/3.91; training on random instead of sign-based keyframes 1.76/4.37.
- 16 BSL signers (6 Deaf) prefer it to SOKE and S-MotionGPT in 86.7% of cases and to stitching in 73.3%.

**SignFlow (ICMI 2025) and SOT (2611.33818, 25 Nov 2026, same group).** https://arxiv.org/abs/2611.33818. SOT read in full; of SignFlow only the code (paper behind ACM DL).
- Frozen mBART-large encoder states, 6-D poses, 1-D U-Net, minibatch optimal transport, 25 steps. **SignFlow's only released sampling script takes the reference clip's length** (`vis_csl.py`: `x_size = len(sample.x)`), and SOT's paper links to the same repository.
- SOT adds condition dropout, guidance 4 and a transport cost that compares motion spectra. Table 1: CSL 6.87/4.43, PHX 4.76/6.06; B4 9.09 and 9.78 (GT 9.27, 10.75).
- Table 2 (B4 CSL/PHX): plain 6.84/8.91; trained with dropout but unguided 6.21/8.80; guided 8.44/8.97; SOT + guidance 9.09/9.78.
- *Suspicious.* The CSL hand value of plain SignFlow is 4.51 here, 8.82 in SignNMFlow and 9.42 in SIGNTOK, while the PHX values agree (6.52, 6.21, 6.66).

**SIGNTOK (2611.23944 v2, 23 Nov 2026).** https://arxiv.org/abs/2611.23944. Main paper read; supplement not in the PDF.
- Per-frame masked autoencoder latent (256-d) aligned word by word to mBART input embeddings; SignFlow as unchanged generator; one model per corpus. Length not stated.
- Table I, same generator, other spaces (JPE, B4 with two scorers): CSL raw pose 7.35/9.42, 4.60/4.73; **SOKE's latent before quantisation 9.80/16.70, 0.00/0.06**; SIGNTOK 7.49/9.41, 5.99/8.14. PHX raw 5.25/6.66, 15.07/7.12; SIGNTOK 5.16/6.48, 18.07/6.79. H2S raw 8.49/11.53, 1.68/1.36; SIGNTOK 8.54/11.07, 2.87/2.93.
- So a word-aligned latent leaves DTW unchanged and raises BT by 30-115% on CSL and H2S; on PHX the two scorers disagree, and one is above ground truth (15.00).
- Table II: nearest neighbour is the same sentence by another signer: raw pose 2.3%, SOKE codes 9.0%, SIGNTOK 81.5%.

**SignFML (2612.11238, BMVC 2026).** https://arxiv.org/abs/2612.11238. Main paper read; supplement not in the PDF.
- PHOENIX only, lifted keypoints, SLRTP2025 metrics (not SOKE). Frozen mBART-50; length predictor (mean error 16 frames); per-frame autoencoder latent; transformer flow with a learned prior; **loss in the feature space of a frozen sign translation model**; 100 function evaluations; guidance 6.
- Table 2 (B4 / WER / DTW-MJE): full 12.58/81.51/.0434; **without translation loss 6.89/94.81/.0461**; raw pose instead of latent 9.00/90.54/.0508; without learned prior 10.83/84.20/.0495.
- Table 3: guidance 0 gives B4 4.59, 2 gives 11.75, 6 gives 12.58, while DTW moves 2.5%.
- *Limits.* Generated WER is better than ground truth (81.51 against 85.77). Two other translators confirm the final score (12.96 of 13.88; 12.42 of 14.45, Table 4) but not the ablation.

**SIGNER, formerly GLOS (2506.07460 v2, Jun 2026).** https://arxiv.org/abs/2506.07460. Read in full with supplement. *Best evidence for a predicted gloss plan; compared with other plan systems in Section 3.*
- Text -> released text-to-gloss model -> duration per gloss (MLP) -> gloss embeddings repeated along the timeline -> 4-part tokens with discrete diffusion (14 layers, 50 steps).
- **Table 1, CSL, identical predicted glosses** (DTW Body/Hand on its own scale, WER, B4):

| How the plan enters | DTW | WER | B4 |
|---|---|---|---|
| Cross-attention to the gloss sequence | .251/1.258 | 84.90 | 5.81 |
| Per-frame modulation, no local mixing | .249/1.217 | 72.52 | 7.85 |
| Per-frame modulation + 3-frame convolution | .242/1.189 | 55.05 | 15.60 |

- Table 4, one evaluator for all: CSL SOKE 85.69 / 4.09, SIGNER 55.05 / 15.60, GT 37.86 / 22.44. PHX SOKE 87.74 / 5.52, SIGNER 67.16 / 11.46, GT 39.32 / 20.73. DTW also slightly better (CSL .242/1.189 against .256/1.283).
- Table 3: ground-truth durations cut hand DTW from 1.189 to .448 and leave WER unchanged (57.76). Ground-truth glosses give no gain over predicted ones (54.70 against 55.05), which is odd.

**GARD (2606.21234, Jun 2026).** https://arxiv.org/abs/2606.21234. Read in full.
- Diffusion gloss by gloss, conditioned on the previous gloss and its motion; SOKE fits; guidance 7; 1000 steps. **Takes a gloss sequence and does not say whether it is annotated or predicted.**
- Table 1 JPE: PHX 6.69/6.90, CSL 7.73/9.32. Its own SOKE re-run: 6.12/7.80 and 7.41/9.79.
- Refining each sign after its boundary is fixed: B4 10.63 -> 13.11 (Table 3). Geodesic instead of squared boundary distance: hand 7.87 -> 6.90 (Table 4). One layer count more or less moves body error by 20%, so single runs are unstable.

**One-pass latent predictors (Hacettepe).** DARSLP (2504.06610 v3), A2V-SLP (2602.11861). https://arxiv.org/abs/2504.06610, https://arxiv.org/abs/2602.11861. Both read, except DARSLP's supplement.
- Text only, BERT, length predictor, 80-d per-frame latent split by body part, one forward pass, lifted keypoints, SLRTP scorer.
- Split instead of shared latent: B4 6.13 -> 7.25 (DARSLP Table 1), 7.38 -> 8.05 (A2V Table 1). Matching the latent statistics in a second phase: 8.72 -> 11.40 dev (DARSLP Table 3). **Self-attention limited to 3 neighbouring frames instead of the whole clip: 8.05 -> 11.59 dev** (A2V Table 2), though windows of 5 to 11 scatter between 10.1 and 11.5.
- A2V reaches 13.31 on PHX test against ground truth 12.81: scorer saturated. On CSL 3.15 of 4.02.

**VAE design study (2606.22959, Fauré et al., Jun 2026).** https://arxiv.org/abs/2606.22959. Read in full. Four pose VAEs under the same latent diffusion model: a VAE with twice the joint error generates equally well (BLEU-1 30.4 both); livelier latents with more effective dimensions go with better BT. Four points, one seed.

**PIDiffSign (2607.14836 v2, Nov 2026, Bari).** https://arxiv.org/abs/2607.14836. Read in full. *The only production paper with three to five training runs per row and a mean-pose floor.*
- Gloss-to-pose with annotated glosses; joint positions; small diffusion model.
- Bone-length and bone-direction losses do nothing (WER 93.79 -> 94.06 and 93.83, p > .28). **Predicting root, bone directions and lengths instead of joint positions: WER 93.47 -> 88.70 (PHX) and 87.31 -> 82.68 (CSL)**; constant bone length is not the reason. No gain inside Sign-IDD, which already uses bone coordinates (Tables 3, 4).
- L1 instead of L2 denoising loss: 88.70 -> 86.79. Generated motion has 39-67% of real kinetic energy, but amplifying it does not help (Tables 5, 6).
- **Swap test (Sec. 4.6):** real fingers on generated wrists recover 2.2 of 14.5 WER points, real arms under generated fingers 0.6. "Most of what is missing is the coordination of hand shape with arm location".
- Sign-IDD retrained five times: WER 81.87 +/- 2.39 against 76.66 in its paper; two further runs collapsed to the mean pose.

**Focal-General Diffusion (CVPR 2026).** Local PDF, main text read. Gloss-to-pose with annotated glosses; 50 lifted joints; PHX. Joint-level graph layers: WER 79.76 -> 73.91; CTC gloss loss: 78.12; both 70.70 (Table 3), which is better than ground truth (71.94).

**Neural Sign Actors (2312.02702 v2, CVPR 2024).** https://arxiv.org/abs/2312.02702. Main text read. Text only, one CLIP sentence vector, graph + LSTM diffusion. H2S body DTW 7.83; without LSTM 10.82, transformer instead 8.17, without graph 9.19 (Table 3). No code or weights; SEEL's table lists it at 9.16/18.51, Conditional Collapse could not reproduce it (correlation 1.00, that is, full collapse).

**Text2SignDiff (2509.10845).** https://arxiv.org/abs/2509.10845. Read in full. Latent diffusion with a pose-text aligner. PHX B4 without the alignment loss 6.35, full 11.23; H2S 3.17 -> 5.68 (Table III). Baselines copied from papers with other scorers.

**Conditional Collapse (2606.01643 v2, Nov 2026).** https://arxiv.org/abs/2606.01643. Main text and first appendix pages read.
- Measures whether outputs differ as much between sentences as real clips do (1.0 = the text is ignored). On How2Sign 14 checkpoints score .89-1.00; more data (500 -> 26K sentences) does not help.
- **Glosses as one pooled vector do not help**: PHX sentence .839, gloss .852, both .852; CSL .798, .788, .750 (Table 3).

### 5.3 Retrieval and stitching of real signs

**Spoken2Sign (2401.04730, ECCV 2024).** https://arxiv.org/abs/2401.04730. Read in full.
- Text -> gloss (mBART, dev B4 29.27 PHX, 31.88 CSL) -> clip cut from the training split with the highest recogniser confidence -> predicted transition length -> interpolation -> SMPL-X.
- PHX test B4 25.46, CSL 21.44 (Tables 1, 2). Without transitions 20.82, random clip instead of the best-recognised one 23.81 (Table 6). Pose source alone moves B4 from 19.69 to 25.46 (Table 2).
- *Limit.* The scorer and the tool that cut the dictionary belong to the same recogniser family, so the score favours this pipeline. No ground-truth row, no DTW-JPE.

**Sign Stitching (2405.07663 v2, BMVC 2024).** https://arxiv.org/abs/2405.07663. Main paper read. Predicts gloss, duration, face and a smoothing cut-off. PHX B1/B4/DTW-MJE: from text 25.14/6.67/.572, Progressive Transformers 11.45/4.04/.191, NAT-EA 15.12/6.66/.146 (Table 4). The sequence is resampled "to match the ground truth", so its length may be oracle.

**SLRTP2025 challenge report (2508.06951).** https://arxiv.org/abs/2508.06951. Read in full.

| PHX test (Table 2) | B1 | B4 | WER | DTW-MJE |
|---|---|---|---|---|
| Ground truth | 34.40 | 12.78 | 85.77 | 0 |
| USTC: text -> gloss -> dictionary | 34.85 | 12.06 | 93.49 | .0448 |
| Hacettepe: latent + one-pass transformer | 30.44 | 9.59 | 88.88 | .0423 |
| hfut: diffusion | 16.96 | 2.05 | 147.85 | **.0403** |
| Progressive Transformers | 22.17 | 5.43 | 101.45 | .0418 |

On the hidden test the baseline has the lowest DTW and the worst BLEU. The report says DTW-MJE "tended to favor methods that produced less articulated or longer sequences".

**SignRR (2608.28568 v3, BMVC 2026).** https://arxiv.org/abs/2608.28568. Read in full. **Annotated gloss sequence as input.** Retrieves training clips, then repairs them with a deterministic residual autoencoder per body part (not a diffusion model). PHX test, WER / B4: joined clips 83.78 / 8.31 when selected for smooth joins, 81.50 / 9.13 when drawn at random; repaired 80.98 / 10.96 (Table 5). If the repair network starts from content-free periodic motion and reads the glosses by cross-attention: 90.02 / 8.72 (Table 6). Ground-truth length lowers joint error 53.7 -> 47.6 but not B4 (Table 4).

**SignaVox / BRAID (2605.14705 v2, Dec 2026).** https://arxiv.org/abs/2605.14705. Main text read. A sign-dialogue model; the relevant part turns gloss sequences into dictionary clips plus diffusion-inpainted transitions. DTW error .0738; without a sentence duration predictor .0863; hard joins .0745 (Table 4): **timing matters far more than transition repair**. BT is near zero for all systems (0.01-1.10).

### 5.4 Isolated signs: the cleanest recognisability tests

**SignEcho (2612.20616 v2, 16 Dec 2026, Trento).** https://arxiv.org/abs/2612.20616. Read in full, including the appendix. Gloss -> motion, not sentences.
- Qwen3-0.6B with LoRA for recognition and generation; three part streams with 3 residual levels, stride 4; masked decoding, 10 steps, guidance 2.5, length head. Scored by a separately trained recogniser (Rec@1; real motion 87.19 NationalCSL-DP, 77.30 ASL Citizen).
- **SiMPL-X representation**: the same 133 SMPL-X parameters rewritten as (a) finger rotations relative to the wrist, (b) arm and wrist rotations relative to the upper spine, so **palm orientation is one rotation instead of a product along the arm**, (c) wrist position and velocity. 268-D, exactly convertible back.

| Single change (Rec@1, one sample) | ASL Citizen | NationalCSL-DP | Table |
|---|---|---|---|
| SMPL-X -> SiMPL-X | 54.92 -> 61.52 | 93.11 -> 93.83 | 4, 11 |
| Continuous regression -> discrete masked tokens | 40.35 -> 61.52 | 71.69 -> 93.83 | 3, 10 |
| Motion-encoder pretraining | 57.78 -> 61.52 | 92.08 -> 93.83 | 4, 11 |
| Best of 10 by its own recogniser | 61.52 -> 75.61 | 93.83 -> 96.24 | 12 |
| *Oracle choice among the 10* | 90.66 | 99.05 | 12 |

- **The "continuous" side is a deterministic regressor** (Smooth-L1 loss with learned queries, Appendix E), not flow matching or diffusion. It shows that regression collapses to the mean, not that tokens beat flow.
- Tokenizer reconstruction (Table 15, Rec@1): real 87.19 / 77.30; SOKE 61.77 / 36.98; MoMask++ 79.02 / 43.46; SignEcho 86.38 / 62.76. Generated signs after selection (75.61) beat their own tokenizer's reconstruction (62.76), so the recogniser prefers canonical signs.
- Three seeds: +/- .24 without and +/- .39 with selection (Table 14).

**MySign (2611.11115, NeurIPS 2026 datasets track).** https://arxiv.org/abs/2611.11115. Experiments read. 1,000 Malaysian signs, five Deaf signers, motion capture. The same generator trained on motion capture instead of video fits: accuracy .704 -> .747 (Table 6). One, two, three, four signers per sign: .500, .629, .705, .758 (Table 11). **Number of examples per sign matters more than any architecture change in this list.**

**Phonology-guided generation (2603.17388 v2, Mar 2026).** https://arxiv.org/abs/2603.17388. Read. 103 ASL signs. Adding handshape, location and movement labels as text *lowers* accuracy (.838 -> .794) while FID improves (62.4 -> 55.1); as raw symbols it collapses (.201) (Table 2). No evidence that phonological text conditioning helps.

**SignFLIP (2609.35225).** https://arxiv.org/abs/2609.35225. Main results read. Translation and generation with one LLM on 600-700K pairs, 2D keypoints, own DTW scale. Pretraining and a translation stage lower DTW .034 -> .025 (Table 8). Signers rate the output 1.69 and 1.94 of 5, ground truth 3.48 and 3.44; authors report collapse to mean hands.

### 5.5 On the reading list, but little to use

- **SignAvatars / SignVAE** (2310.20436, ECCV 2024, main text read): top-1 retrieval from sentences .265 (real .375), from HamNoSys .429 (real .455), from words .475 (real .499) (Table 6). Sign-level or articulatory input is much easier than sentences.
- **"When Frequency Meets Sign"** (local PDF, read to p. 16): sentence *segmentation* from video, no generation. No evidence for production.
- **Orlando** (2612.31740, 18 Dec 2026; production part read): video generation from timed glosses. Useful as a third-party test of SignSparK's released model on How2Sign with one scorer (Table 1, Appendix F), B4: text only 0.79, predicted timed glosses with poses from training clips 1.18, poses of the test clip 3.40, real motion 3.52, motion of another sentence 0.52. **Two thirds of the oracle score disappear without test-clip poses.**
- **SignPR, HybridSign, MATE** (local PDFs): abstracts only; none uses a sign plan (Section 10). **KeepSign** (2612.17011): 3D reconstruction, not read.

## 6. Single changes, ranked

Within-paper comparisons only. Percentages are calculated. "Runs" = training runs per row.

### 6a. DTW error

| Change | Effect | Source | Caveat |
|---|---|---|---|
| Oracle timing or oracle keyframes | hand -62% (ground-truth duration); JPE down to about 2/2.5 | SIGNER T3; SignSparK T4 | upper bounds, not methods |
| Cleaner targets, idle frames removed | body -42%, hand -36% (PA) | MV-Sign T1 | the test targets change too |
| Whole-body -> three part tokenizers | hand -34 to -57%, body -28 to -41% (PA) | SOKE T4 | we have this already if the latent is split |
| Predicted gloss + retrieved real keyframes | hand -32 to -38%, body -20 to -22% | SignSparK T3 | other poses; probably the test clip's signer; weak text-only baseline |
| Hierarchical instead of flat decoding of residual codes | -12 to -17% (H2S), -28 to -34% (OpenASL) | SeRV T5 | |
| Dictionary tokens as extra input | hand -21 to -25%, body -14 to -23% (PA) | SOKE T2 | |
| **Tokenizer trained with the generator, loss weighted by motion error** | -18 to -21%, all corpora | SEEL T2, S2, S3 | one run |
| Geodesic path + naturalness (flow on rotations) | hand -24%, body -16% | SignNMFlow T3 | length policy unknown |
| Learned block lengths instead of token-by-token | body -17%, hand -12% (PA) | BLANC T3 | own poses |
| Pretraining in token, latent and physical space | -14% | MaDiS T2 | |
| Predicting the clean sample instead of velocity | body -11%, hand -9% | SignNMFlow T5 | |
| Word-aligned tokenizer | -5 to -6% (SeRV), about 0 (SIGNTOK), -2 to -3% on CSL (LaCRoS) | SeRV T4, SIGNTOK TI, LaCRoS T1 | |
| Autoregressive -> masked language model, same training signals | -2.5% | SEEL T6 | |

### 6b. Recognisability

| Change | Effect | Source | Caveat |
|---|---|---|---|
| Same gloss plan, local fusion in time instead of cross-attention | WER 84.90 -> 55.05, B4 x2.7 | SIGNER T1 | CSL, one run |
| Guidance for flow models | B4 4.59 -> 12.58 (SignFML); 6.84 -> 8.44 CSL, 8.91 -> 8.97 PHX (SOT) | SignFML T3; SOT T2 | SignFML's scorer is saturated |
| Token design: refining levels, word alignment, wrist with hand | CSL B4 2.84 -> 7.00, PHX 8.24 -> 11.0, H2S 1.37 -> 2.36 | LaCRoS T4 | |
| Larger LM + 1.55M clips + greedy decoding | CSL 7.00 -> 13.5, PHX 11.0 -> 15.2, H2S 2.36 -> 5.10 | LaCRoS T5 | 3B model, extra data |
| Translation-feature loss | B4 6.89 -> 12.58 (SignFML); 4.74 -> 5.80 CSL, 10.16 -> 10.58 PHX (M3T) | SignFML T2; M3T T2 | trained and scored by translators |
| Best of 10 samples by a recogniser | Rec@1 +14.1 / +2.4 points | SignEcho T12 | isolated signs; the recogniser and scorer are different models |
| Discrete tokens instead of regression | Rec@1 +21 / +22 points | SignEcho T3, T10 | isolated signs; not against flow |
| Pose-text alignment loss | B4 +77% (Text2SignDiff); +24 to +27% (SeRV); +30 to +115% CSL and H2S (SIGNTOK) | T III; T4; T I | PHX mixed |
| Words and glosses in the first residual level | R@1 +9 / +17 points | SRVQ T2 | uses gloss labels in training |
| Word tokens in addition to a sentence vector | R@1 +7 / +29 points | SRVQ T4 | |
| Local instead of global self-attention | B4 8.05 -> 11.59 | A2V-SLP T2 | dev, saturated scorer |
| SEEL's joint training | R@1 +9 to +11 points | SEEL T2, S2, S3 | |
| Kinematic-chain output instead of joint positions | WER -4.8 / -4.6 points | PIDiffSign T3 | three runs; SMPL-X rotations already have it |
| Repair network starts from real clips instead of content-free motion + gloss cross-attention | WER 90.02 -> 80.98 | SignRR T6 | annotated glosses; not a comparison with a strong generator |
| Attention between body, hands and face | WER 61.31 -> 55.05 | SIGNER T2 | CSL, one run |
| Choice of language model of similar size | about 0 | Uni-SLTP T6 | |
| Gloss as one pooled vector | about 0 | Conditional Collapse T3 | |

### 6c. Handshape and palm orientation

No sentence-level paper reports a handshape or palm-orientation score. Closest evidence, strongest first:

1. **Explicit palm orientation and wrist-relative fingers** (SiMPL-X): Rec@1 +6.6 points on ASL Citizen, +0.7 on NationalCSL-DP, recognition +3.8 / +1.3 (SignEcho T4, T11). Isolated signs, one run each.
2. **Wrist coded with its hand**: B4 CSL 4.86 -> 7.21, PHX 10.9 -> 12.3, H2S unchanged (LaCRoS T4). The **kinematics loss** clearly helps reconstruction (CSL 13.5 -> 15.9) but is mixed in generation (CSL 7.21 -> 7.00, PHX 12.3 -> 11.0, H2S 2.18 -> 2.36).
3. **Real hands via retrieval**: hand JPE -32 to -38% (SignSparK T3, probably with the test clip's signer); starting from real clips helps recognition (SignRR T6).
4. **Better hand labels**: motion capture instead of video fits +4.3 points accuracy; four signers per sign instead of one +25.8 points (MySign T6, T11).
5. **Finer time resolution for hands** (stride 2): B4 of reconstructed motion 11.04 -> 12.49 PHX, 5.55 -> 6.21 CSL against SOKE's tokenizer (BLANC T10); not isolated from its other changes.
6. **Counter-evidence that hands alone are the problem**: replacing generated fingers with real ones recovers only 15% of the WER gap, arms 4% (PIDiffSign Sec. 4.6); LaCRoS traces the loss of SOKE-type tokens to arms and wrists, not fingers.
7. Phonological labels as text input do not help accuracy (2603.17388 T2).

## 7. What this means for the design (my reading, not a published result)

1. **Build the plan path first and align it to time:** text -> glosses -> a duration per gloss -> one gloss embedding per motion step -> mixing over about three steps. The forms that failed are glosses read by cross-attention alone (SIGNER T1) and glosses as one pooled vector (Conditional Collapse T3).
2. **Choose the generator separately.** Published plan systems use discrete diffusion (SIGNER), flow (SignSparK) and Gaussian diffusion (GARD); none was compared with another under equal conditions. SEEL's joint training is the best documented way to lower DTW (-18 to -21%) and raise retrieval (+9 to +11 points) together. Whether it adds to a plan is untested.
3. **Select the gloss translator by WER, not BLEU-4.** A weak one costs up to 15 WER points.
4. **A simple duration model is enough for recognisability.** Better timing pays off in DTW only, and there it pays a lot.
5. **Watch the DTW of a time-aligned regression model.** NAT-EA, the published system closest to that pilot as SIGNER describes it, has good WER and about twice SOKE's body error.
6. **Treat handshape as a second problem.** Options with measured effects: palm orientation as its own coordinate (SignEcho), wrist coded with its hand (LaCRoS), real poses as conditions (SignSparK, SignRR), best-of-N with a recogniser (SignEcho).
7. **Decide separately for How2Sign.** The only published test of a predicted plan with retrieved poses there reaches 1.18 of 3.52 BLEU-4.
8. **Never use the test clip's signer or length**, and say so in the paper. If clips are retrieved, use one fixed policy for all test sentences.
9. **Measure what the current latent destroys:** reconstruct ground truth through the 4x32-D latent and read it with our recogniser. Published tokenizers of this type lose between 17% and 84% of BT, depending on the reader. If the reconstruction already falls well below about 70%, no generator can repair it.

## 8. Comparison table

DTW-JPE Body/Hand, lower is better. **Every row is the test split.** Rows are comparable only inside group A.

| Method | Input at test time | Motion data | Latent | Generator | PHX | CSL | H2S | Table |
|---|---|---|---|---|---|---|---|---|
| **A. Length predicted, SOKE poses** | | | | | | | | |
| **SEEL** | text | SOKE fits | 3 VQ streams, stride 4, trained with the generator | Qwen3-0.6B, masked, 25 steps | **4.45/6.19** | **5.48/7.36** | **5.62/8.88** | T1 |
| MaDiS | text | SOKE fits | SOKE's VQ, frozen | Qwen3-0.6B, masked, pretrained on 3 corpora | 4.97/6.59 | 5.99/7.96 | 6.59/9.45 | T1 |
| SOKE | text, language tag, word-level sign dictionary | SOKE fits | 3 VQ streams, stride 4 | mBART-large, autoregressive | 6.04/7.72 | 7.38/9.68 | 7.75/10.08 | T1 |
| SRVQ | text (glosses in tokenizer training) | SOKE fits | 3 streams x 6 residual levels | masked transformers, guidance 2.5 | 5.33/6.92 | 6.79/8.54 | - | T1 |
| SRVQ, coarse level only | same | SOKE fits | first level only | same | 4.70/6.41 | 6.30/8.38 | - | T1 |
| SeRV v2 | text | How2Sign SMPL-X annotations, source not named; baselines copied from SOKE and MaDiS | whole-body residual VQ, 3 levels | hierarchical GPT | - | - | 6.44/9.16 | T1 |
| **B. Length not stated, or the test clip's** | | | | | | | | |
| SignNMFlow | text; length policy not stated | SOKE fits; H2S: NSA fits | none (41 quaternions + expression) | flow, 8-layer transformer, fine-tuned mBART, 5 steps | 4.37/5.57 | 5.73/7.43 | 6.76/9.72 | T1, T2 |
| SOT | text; probably test clip's length | SOKE fits | none (6-D rotations) | flow, U-Net, frozen mBART, guidance 4 | 4.76/6.06 | 6.87/4.43 | - | T1 |
| SignSparK, retrained by SEEL's authors | text; probably test clip's length | SOKE fits | none | flow, one U-Net per part | 4.88/6.73 | 6.08/9.95 | 6.24/10.76 | SEEL T1 |
| SignSparK, text only | text + **test clip's length** (released code) | own fits | none | same | 4.40/7.10 | 6.27/10.63 | 6.30/11.43 | T3 |
| SIGNTOK | text; probably test clip's length | SignSparK's released fits | per-frame autoencoder aligned to words, 256-d | SignFlow, unchanged | 5.16/6.48 | 7.49/9.41 | 8.54/11.07 | T I |
| **C. Sign plan or retrieved signs** | | | | | | | | |
| SignSparK retrieval | predicted glosses + 3 real poses each; **test clip's signer** (README) | own fits | none | flow, one U-Net per part, 10 steps | 3.51/4.82 | 4.89/6.56 | - | T3 |
| Released pipeline, `train` | predicted glosses + clips of the **test clip's signer** | refitted | none | same, retrained; not on PHX | 4.86/5.12 | 6.08/6.23 | - | README |
| Released pipeline, `best_case` | predicted glosses + **the test clip's own signs** | refitted | none | same | 2.74/3.09 | 3.58/4.04 | - | README |
| SignSparK keyframes | text + 3 poses per sign **from the test clip** | own fits | none | same | 1.92/2.25 | 2.02/2.71 | 1.68/2.80 | T4 |
| GARD | gloss sequence, origin not stated | SOKE fits | none | diffusion, sign by sign, 1000 steps | 6.69/6.90 | 7.73/9.32 | - | T1 |
| SIGNER (**own DTW scale**) | predicted glosses and durations | 43 joints + face, source not stated | 4-part VQ | discrete diffusion, 14 layers, 50 steps | .229/1.096 | .242/1.189 | - | T4 |
| MV-Sign | text + LLM pseudo-gloss + ASL Citizen clips | own H2S-MV3D, idle frames cut | one VQ over body and hands | mBART-large, autoregressive | - | - | 4.98/7.95 | T2 |
| **D. Text only, length predicted, other poses** | | | | | | | | |
| M3T | text | own SMPL-FX fits | scalar quantisation for body, hands, face | mBART-large, autoregressive | 4.02/8.55 | 4.63/9.28 | 4.86/9.44 | T1 |
| BLANC | text | own fits (SMPLer-X + WiLoR) | VQ; hands stride 2, body stride 4 | block diffusion with learned block lengths | 7.33/7.00 | 9.54/8.25 | - | T1 |

- **PA errors only:** Uni-SLTP (PHX 5.54/1.67, CSL 6.28/1.65, T2); LaCRoS on its own fits (Section 5.1).
- **No SOKE-protocol DTW at all:** Spoken2Sign, Sign Stitching, SignRR, BRAID, Focal-General Diffusion, PIDiffSign, SignFML, DARSLP, A2V-SLP, T2S-GPT, Text2SignDiff, SignEcho.
- SeRV at 6.51/9.22 in older notes is version 1; version 2 prints 6.44/9.16.

## 9. Answers to the decision questions

**1. Which techniques have the largest measured effect?** Full rankings with caveats are in Section 6.

| Rank | DTW-JPE | Recognisability |
|---|---|---|
| 1 | separate tokenizers per body part: hand -34 to -57% (PA, SOKE T4) | gloss plan aligned to time and mixed locally: WER 84.9 -> 55.1, B4 x2.7 (SIGNER T1) |
| 2 | real poses retrieved for predicted glosses: hand -32 to -38%, body -20 to -22% (SignSparK T3; probably with the test clip's signer) | token design, then scale: CSL B4 2.84 -> 7.00 -> 13.5 (LaCRoS T4, T5) |
| 3 | tokenizer trained with the generator: -18 to -21% (SEEL T2, S2, S3) | guidance B4 4.59 -> 12.58, translation-feature loss 6.89 -> 12.58 (SignFML T2, T3; saturated scorer) |
| 4 | sign dictionary tokens: hand -21 to -25% (PA, SOKE T2) | best of 10 samples by a recogniser: +14.1 / +2.4 points (SignEcho T12; isolated signs) |

True timing alone would cut hand DTW by 62% (SIGNER T3b). The two lists hardly overlap: LaCRoS and SIGNTOK raise BT strongly while DTW moves by about 3% or less.
*Handshape:* no sentence-level paper measures it. Indirect evidence favours explicit palm orientation (+6.6 / +0.7 points, SignEcho), coding the wrist with its hand (CSL B4 4.86 -> 7.21, LaCRoS) and real hands from retrieval.

**2. Does a predicted sign plan beat text-only systems in recognisability?** Yes on PHOENIX and CSL-Daily, if it is laid out in time.
- *Size:* SIGNER against SOKE, WER 55.05 against 85.69 (CSL) and 67.16 against 87.74 (PHX).
- *What must condition the motion network:* one gloss embedding per time step, mixed with its neighbours. The same glosses through cross-attention give 84.90, no better than text only.
- *Durations:* a small predictor per gloss is enough; random errors of up to 4 cost about 6 WER points and true durations bring no gain.
- *Representation and loss:* no plan system ablates its motion representation. Losses matter little: SignSparK's extra terms change hand error by less than 2% (T6). Attention between body, hands and face does matter: WER 61.31 -> 55.05 (SIGNER T2).
- *Remaining failures:* handshape and hand-arm coordination between gloss and motion (Section 3.5), and dependence on the gloss translator.
- *Cost in DTW:* none for SIGNER (0.5 to 7% better than SOKE); for GARD body 4 to 9% worse and hands 5 to 12% better than its SOKE run; for NAT-EA about twice the body error; for stitched real clips DTW-MJE 2 to 5 times worse.
- *Limits:* SIGNER's baseline is SOKE, not SEEL. Text-only LaCRoS-3B with pretraining reaches 59% (CSL) and 80% (PHX) of real-motion B4 and SIGNER 70% and 55%, but with different scorers. On How2Sign a predicted plan with real poses reaches 1.18 of 3.52.

**3. Discrete tokens or continuous flow?** Not decided.
- Equal poses, SEEL T1, SignSparK (flow) against MaDiS (masked tokens): CSL 6.08/9.95, R@1 36.84 against 5.99/7.96, 38.61; PHX 4.88/6.73, 58.76 against 4.97/6.59, 57.94; H2S 6.24/10.76, 32.48 against 6.59/9.45, 34.27. Body and retrieval are about equal; tokens have better hands on two corpora, although the flow model probably had the true length.
- SEEL leads through its training signal, not its family: the same signal gives an autoregressive model 11.14 and the masked one 10.86 (all-joint error, CSL).
- SignEcho's 20-point advantage of tokens is over regression, not over flow.
- Flow without guidance or a text-aligned latent is weak in BT (SignFML 4.59; SignSparK text-only 0.24 to 0.78). Flow in SOKE's latent fails completely (SIGNTOK T I, B4 0.00).

**4. Best published test numbers, and does anything beat SEEL?** Group A of Section 8: SEEL leads on all three corpora. I found no system that beats it under its own conditions.
- *SignNMFlow* prints lower PHOENIX numbers (4.37/5.57: body -2%, hand -10%) but does not state its length policy; it is worse on CSL (+5%/+1%).
- *SOT* prints lower hands only (PHX 6.06, CSL 4.43) with worse body; its code base uses the test clip's length and the CSL value is not credible.
- *SignSparK retrieval, MV-Sign and M3T* (body only) print lower values on other poses. The first also uses the test clip's signer.
- SEEL reports one run, no back-translation and no gloss recognition.

**5. Which claims are not trustworthy?**
- *DTW as evidence that the right content is signed* (Section 4.2).
- *Rankings in which only some systems get the test clip's length or signer* (Section 2.2).
- *Retrieval results presented as text-to-sign.* With one scorer SignSparK falls from 3.40 with test-clip poses to 1.18 with predicted glosses and training clips (Orlando Appendix F).
- *Annotated-gloss papers read as text-to-sign:* SignRR, Focal-General Diffusion, PIDiffSign; GARD does not say.
- *Scores above ground truth:* A2V-SLP and SIGNTOK (PHX B4), SignFML and Focal-General Diffusion (WER), SRVQ (above its own reconstructed ground truth). The scorer rewards typical motion.
- *The SLRTP2025 scorer*, saturated by a 2020 baseline (12.1 of 12.78).
- *How2Sign BLEU-4 of 13 to 17* (NSA, SOKE, SignNMFlow): strong evaluators give real motion 2 to 12.5.
- *Spoken2Sign's B4 of 25.46:* the scorer and the tool that cut the dictionary come from the same recogniser family, and there is no ground-truth row.
- *SignSparK's translator* returns a memorised training sentence for 56.5% of real CSL test clips (LaCRoS).
- *Tables with copied or inconsistent baselines:* SignGPT T1, Text2SignDiff, SOT's CSL hands.
- *Single runs:* a published baseline retrained five times was 5 WER points worse than printed, with a spread of 2.4 (PIDiffSign).
- *Comparisons across pose fits:* new targets alone moved the same model by 36 to 42% (MV-Sign T1).

## 10. Search log and gaps

**Searches (22-23 Dec 2026).** Ten web queries. First round: (1) text to 3D sign motion SMPL-X outperforming SEEL or MaDiS, December 2026; (2) sign language production 2026 "MaDiS" "SOKE" DTW-JPE; (3) reinforcement learning, DPO or reward for sign generation (only sign-to-text work found); (4) gloss-free production, November 2026, SMPL-X flow/diffusion/tokens; (5) handshape, palm orientation, phonology conditioning 2026; (6) SiMPL-X (only SignEcho); (7) sign production arXiv December 2026, gloss plan, duration, retrieval, LLM. Second round, on sign plans: (8) gloss duration prediction with time-aligned conditioning, SMPL-X, flow matching; (9) predicted glosses, dictionary keyframes, diffusion, November-December 2026; (10) gloss-level plan, temporal grounding, DTW-JPE. **The second round found no plan system that was not already here.** Also: arXiv abstract pages for 13 leads; the first 25 entries of arXiv cs.CV on 23 December (no sign paper); GitHub code, READMEs and issues of SOKE, MaDiS, SignSparK, SignSparK_BT, SignSparK_Retrieval and SignFlow; the ECVA index.

**Not accessible or not read**
- SignSparK's supplement (Springer refused automated access); the SignFlow paper and SRPro (ACM DL), SignFlow's code read instead; AHA-JEPA (IEEE), abstract only.
- The supplements of SIGNTOK and SignFML are not in the arXiv PDFs; length policy and seeds may be described there.
- SEEL's code (404). No official SignNMFlow code found.
- Main text only: MaDiS, SignaVox/BRAID, Sign Stitching, Neural Sign Actors, SignAvatars, T2S-GPT, Focal-General Diffusion.
- Abstract only (local PDFs): SignPR (CVPR 2026) and HybridSign (ACL 2026) go from text to pose without a sign plan; MATE (ICLR 2026) is general text-to-motion. They would not change a decision, so I did not read further. KeepSign (2612.17011) is 3D reconstruction, not read.
- NAT-EA and G2P-DDM: only their rows in SIGNER's and other papers' tables; `E_content_planning.md` covers G2P-DDM from the paper itself.
- Names met but not confirmed as papers I could open: Stable Signer, SignMask. Not used above.

**Not verified**
- Whether the published SignSparK (text only), SOT and SIGNTOK numbers, and SEEL's retrained SignSparK, were computed with the test clip's length. The released samplers do this and neither repository contains a length predictor, but no evaluation script for those tables is public.
- Whether SignSparK's paper row used the test clip's signer. The README of the released pipeline implies it.
- SignNMFlow's length policy; GARD's gloss source; where SIGNER's training durations and SMPL-X poses come from.
- No number here was reproduced by us; they are the authors' or a third party's.
