# C. How sign language production is evaluated, and what to measure when the reference is itself an estimate

Date: 28 Dec 2026. Scope: evidence for a benchmark made of a pseudo-ground-truth (pseudo-GT) and metrics.

Tags: [full text] = I read the relevant section of the paper; [abstract only]; [code] = read in released code; [inference] = my deduction, not a published claim; [proposal] = suggestion, not validated. "Searched, not found" means not found with the queries in the last section. It is not a priority claim.

Short names: BT = back-translation. PA = after per-frame similarity Procrustes alignment. Distances from the SOKE protocol are path sums, not millimetres.

---

## 1. Answers

### In five lines

1. DTW-JPE and DTW-PA-JPE in the SOKE protocol are **sums** over the path. A frozen pose scores as well as a second human signer on CSL-Daily (5.09 against 5.32), and better than SOKE (6.03) [full text, 2612.41070 Table 1].
2. Human ceilings exist and are recent. They are solid only on CSL-Daily, the one corpus here where other signers repeat the test sentences at scale.
3. Neither an SLP metric weighted by the reliability of the reference, nor a reference noise floor (two fitters, same video), turned up in the search.
4. Correlation with human judgement of signing is measured in four studies, all with few raters or few items. The strongest pose distance (0.76) falls to 0.04-0.26 inside a single system.
5. Evaluators do not transfer between pose sources for free: BT of the *same real signing* loses 3.5 to 10 BLEU-4 points against real 2-D detections (25.2), and still 3 to 6 after an adapter is calibrated for each source.

### Q1. What exactly is DTW-JPE / DTW-PA-JPE?

Read in the released SOKE code, commit 5cbc55d [code]:

| Item | What the code does | Where |
|---|---|---|
| Sum or mean over the path | **Sum.** `dtw()` returns the last accumulated cell; steps diagonal/up/left have weight 1; no window; no division by path length. The corpus score is the mean over clips of these sums | `mGPT/metrics/dtw.py`, `t2m.py` |
| Cost of one frame pair | Mean Euclidean distance over the scored joints, metres | `l2_dist_align` |
| Body joints | 12: neck, shoulders, elbows, wrists (7), plus ears, eyes, nose (5) | `joint_part['upper_body']` |
| Hand joints | 21 per hand, regressed from the mesh. Left and right have separate paths and are reported separately; papers average them | `t2m.py` l.145-172 |
| JPE alignment | Translation only: pelvis for the body, wrist for each hand | `align_idx=0` |
| PA alignment | Similarity Procrustes (scale, rotation, translation) for every frame pair, `align_idx=None` | `l2_dist_align` |
| Points used to fit PA for the body | All joints passed in, hands and face included, before the 12 are selected | `l2_dist_align` |
| Body shape and global orientation | One hard-coded 10-D shape for prediction and reference; root and lower body set to zero | `mGPT/data/H2S.py` l.106-125 |
| Trap | The released file calls `align_idx=0` but logs the value as `*_DTW_MPJPE_PA_*`. Run as is, the "PA" names hold root-aligned JPE. A code comment says so | `t2m.py` |

Papers confirm the sum: 2612.41070 App. B, LaCRoS 2612.15280, BLANC 2610.24109 Eq. 42-44 [full text]. One conflict: 2612.41070 App. B describes PA as fitted on "the scored joints", the code and BLANC App. D.2 fit it on the full joint set. PA body numbers of different papers may therefore not be comparable. Per-frame variants exist and must not be mixed in: SIGNTOK reports mm per aligned frame.

**What it cannot see** [inference from the code]
- Hand-PA removes the rotation of the hand, so **palm orientation is not scored**. Hand-JPE keeps it.
- Both hand scores are wrist-relative, so **location** enters only through the two wrists in the body score, 2 of 12 joints, averaged with five head joints that hardly move.
- Three separate paths let body, left and right hand be warped differently, so **loss of two-hand synchrony** costs nothing.
- One fixed shape means that contact (hand on chin, hand on hand) is judged on a body that is not the signer's.

**What it rewards, with published numbers** [full text]

| Output | CSL-Daily body / hands, DTW-PA-JPE | BT BLEU-4 (Uni-Sign) | SiCLIP R@1 |
|---|---|---|---|
| Reference | 0 / 0 | 22.4 | 53.9 |
| Second signer, same sentence (756 clips) | 5.32 / 1.21 | 22.2 | 53.5 |
| Frozen mean pose of the reference clip | **5.09** / 1.66 | 0.1 | 4.3 |
| Frozen mean pose of the training set | 6.11 / 1.85 | 0.0 | - |
| Reference at 25 % amplitude | **3.85** / 1.26 | 0.3 | 7.3 |
| SOKE tokeniser round trip of the reference | 3.69 / 0.78 | 4.8 | 18.6 |
| SOKE (re-implemented) | 6.03 / 1.55 | 3.0 | 17.0 |
| Wrong sentence, length matched | 7.53 / 2.07 | 0.3 | - |

Source: 2612.41070 Table 1 / A2, SOKE fitting, n = 1176 unless stated.

- *Static*: the frozen clip mean is closer than SOKE on 76 % of clips (Table A3). LaCRoS Table 1: a mean pose scores 7.68 / 7.92 / 5.57 (body, How2Sign / CSL / PHOENIX) against 12.1 / 10.9 / 7.87 for real signing of another sentence.
- *Short clips*: a constant output gets the same score for every duration up to that of the reference (2612.41070 App. B). In the same paper, longer training moves body error 6.33 to 6.03 while the length ratio falls 0.95 to 0.87 and BT falls 3.7 to 3.0 (Table A5). SRVQ 2611.06781 Table 6: keeping only the first 70 % of each generated clip *improves* DTW-B 6.787 to 6.613, while R@1 falls 82.31 to 64.37.
- *Low articulation or excess length*, 2-D version: in SLRTP 2025 (2508.06951 Table 3) the baseline has the best hidden-test DTW (.0467) with BLEU-4 0.78 and 0.322 of the real hand travel.

### Q2. Is there a human ceiling?

Yes, from late 2026 onward in what I found. All use repeated sentences.

| Source | Corpus | Same sentence, other rendition | Other sentence | Caveat |
|---|---|---|---|---|
| 2612.41070 Table 1 | CSL-Daily, SOKE fits, 756 clips | PA 5.32 / 1.21; BT 22.2 of 22.4; SiBLEU 3.6 / 7.4; R@1 53.5 | 7.53 / 2.07 | Path sums |
| same, SignSparK fits | CSL-Daily | PA 5.35 / 1.24; BT 18.7 of 18.9; R@1 52.1 | 7.46 / 2.12 | Same finding on a second pose source |
| SIGNTOK 2611.23944 Table III | CSL-Daily, SignSparK fits, mm per aligned frame | PA body 36.13, JPE body 34.35, PA hand 5.32, JPE hand 47.55 | 52.02 / 47.48 / 9.14 / 69.04 | No PHOENIX or How2Sign row |
| 2606.01643 Table 1 (distance to own / to random reference, in a motion autoencoder) | ASL3DWord .752, PHOENIX .874, CSL .673, How2Sign .849 | see left | 1.0 by construction | CSL 99.6 % cross-signer; How2Sign repeats are largely the *same* signer; some PHOENIX repeats share a signer |
| 2606.01643 Table S7 (frame DTW / random, 40 pairs) | PHOENIX .743, CSL .585 | see left | 1.0 | Generated: .859 and .756 |

Consequences
- On CSL-Daily the usable range of DTW-PA is narrow: body 5.32 to 7.53, and the frozen pose lies outside it on the good side. **Anchoring DTW to a human does not repair it.** With 1 = second signer and 0 = wrong sentence, the frozen clip mean gets 1.10 on the body, 25 % amplitude 1.67, SOKE 0.68 [inference, computed from Table 1; approximate because the second-signer row has 756 clips].
- BT, SiBLEU and SiCLIP place the second signer correctly on CSL-Daily.
- On How2Sign and PHOENIX no clean cross-signer ceiling was found. A benchmark must say so rather than borrow the CSL number.

### Q3. Reliability weighting, or a noise floor of the reference?

**Searched, not found**: (a) an SLP metric that weights or masks by reference confidence; (b) the distance between two fitters of the same video used as the noise floor of an SLP score.

Nearest precedents
- Ham2Pose 2211.13613 [full text]: nDTW-MJE defines a distance for *missing* keypoints; confidence also weights the training loss. Missing or present, not graded.
- WMT 2025 (2510.07453) [full text]: the fill cost for a missing keypoint is a tuned design choice; the best variants use fills of 10 and 1.
- MV-Sign 2611.07811 App. A [full text]: two estimators whose wrists disagree by more than 120 degrees flag a corrupt hand. Used to repair **data**, not to score.
- KeepSign 2612.17011 [full text]: errors binned by occlusion and blur, for reconstruction. It warns that its multi-view hand reference also comes from WiLoR and so is **not independent** of the method tested.
- PIDiffSign 2607.14836 [full text]: another 3-D lifting of the same PHOENIX videos correlates with the native one at r = 0.07 and raises the ceiling WER by 6.4 points. The closest thing to a reference noise effect, reported as a side remark.
- Fitter error against motion capture (SGNify). BLANC Table 6, MPVPE body / left / right: SMPLer-X 42.98 / 28.28 / 24.86 mm, NSA 46.42 / 16.17 / 15.23, SOKE 46.73 / 10.55 / 8.94. KeepSign under synthetic blur: 15.9 / 16.9 mm against 20.6 / 21.3 for a re-implemented SOKE pipeline (TR-V2V hands).
- M3T notes that each system is scored against its own pseudo-GT, so rows are not strictly comparable. 2612.41070 keeps each fitting in a separate block of its table.

Why it matters [inference]: hand-PA differs by only 3.8 mm between same and other sentence (SIGNTOK 5.32 against 9.14), while published fitter hand errors are 9 to 28 mm. The definitions differ (MPVPE without per-frame Procrustes against PA joints), so the two cannot be subtracted. They do show that the reference error must be measured *in the metric's own unit* before small hand differences are interpreted.

### Q4. Phonological parameters of generated signing?

Yes, partly, but I found no detector validated for all five parameters on generated signing.

| Work | Parameters | Generated signing? | Validation reported |
|---|---|---|---|
| BackTranslation2.0, 2606.28673 [full text] | Handshape classifier, location classifier (SMPL-X + depth, contact proximity), non-manuals from action units | **Yes**, BSL | 20 raters, deaf and hearing. Phonology score, Pearson / Spearman: .28/.50 known corruptions, .48/.26 synthetic, .87/.90 human. Detector accuracies are deferred to the supplement, not seen. No dedicated orientation, movement or two-hand tool in its tool table |
| Tornay 2020; Tarigopula ICASSP 2024 and thesis 2025 [abstract only; host did not answer] | Handshape and movement posteriors against a reference model | Yes, generated videos | Not verified. WMT 2025 re-tested the family (SKL movement, SKL movement + handshape): pooled Spearman **-.56 and -.53, the wrong direction**, though weakly positive inside each of the three systems (.22-.24 and .07-.29) |
| HumanoidCSL-20K, 2609.33354 Eq. 10-12 [full text] | Handshape, wrist location, palm orientation, inter-hand relation as geometric errors; tolerances 0.30 rad, 0.10 m, 0.50 rad, 0.10 m; no time warping | Robot execution against a known trajectory, not text-to-sign | Tolerances declared, no signer validation |
| 2606.28667 [full text] | Minimal pairs (259 ASL Citizen, 178 Sem-Lex) for handshape, location, movement | No, recognisers | Pairs verified by a Deaf author; pose latent against human similarity r about .49; orientation too sparse |
| M3T 2603.23617 [full text] | Non-manual probe, 58.3 % against 49.0 % on the confusable subset | Probe on real motion only | No |

BT2.0 deserves caution (Table 5, 180 pairs per corruption). Its location classifier fires on 93 pairs when the location is corrupted, but also on 78-88 when the handshape, word order, timing or image quality is. The handshape classifier fires on 138 against 121-137. Both react to corruption in general, not to their own parameter [inference].

Labels and detectors available

| Resource | Content | Accuracy or size | Limit |
|---|---|---|---|
| Koller et al., Deep Hand, CVPR 2016 [full text] | 3361 PHOENIX frames labelled with 45 of 60 handshapes | 62.8 % top-1 | Right corpus, small, image-based |
| ASL-LEX 2.0 / Sem-Lex, Kezar 2310.00195 Table 2 [full text] | 16 feature types from pose | Curriculum: handshape 76.9, flexion 83.2, major location 89.1, minor location 80.7, contact 91.1, path movement 79.6 | Isolated ASL; **palm orientation is not among the 16** |
| 2205.12072 [full text] | HamNoSys labels, Danish dictionary, RGB | Handshape 77, location 56, orientation 32-36 % | Orientation is the weak one |
| 2608.10588 [full text] | 160 HamNoSys handshapes, 144,000 images, 15 people | 82.2-87.4 % top-1 leaving one person out | Posed still hands, no signing |
| 3D-LEX 2409.01901 [full text] | Motion-captured ASL and NGT lexicons | Automatic handshape labels: recognition +5 % over none, +1 % over expert labels | Clusters, not named shapes; k = 50 |

### Q5. Which metrics have a measured correlation with human judgement?

| Study | Raters | Result (positive = agrees with raters; MaDiS gives absolute values) | Reading |
|---|---|---|---|
| WMT 2025, 2510.07453 Table 3 [full text] | Native deaf signers: 7 DSGS, 2 LSF, 4 LIS; 11,471 ratings; Fleiss kappa .36 between, .49 within | Segment Spearman, all systems pooled: DTWp **.76**, nDTWp .43, BT likelihood .42 (most stable, SD .12), chrF .42, BLEU-4 .21, SignCLIP pose-text .27, pose-pose -.10. **Wrong direction**: SKL -.56, nAPE -.41, untuned nDTW-MJE -.10. Between humans .77 | **Inside one system**: DTWp .11/.26/.04, nDTWp .10/.31/.17, likelihood .23/.49/.58, humans .43/.52/.22. DTWp mostly separates systems, not good clips from bad ones [inference]. MediaPipe poses, not SMPL-X |
| MaDiS 2601.19577 Fig. 7 [full text] | 5 professional CSL signers, deafness not stated, 15 clips per system | DTW .61, SiCLIP .77, SiBLEU .86 | Read from a figure; unit of analysis not stated; authors' own metric |
| BackTranslation2.0 Table 3 [full text] | 20, deaf and hearing | Understandability on synthetic signing (Pearson / Spearman): SignCLIP pose-pose BSL .85/.90, BT2 .42/.60, SiBLEU .03/.31, DTW -.14/-.03, BLEU-4 -.38/-.44 | Few groups: on known corruptions Spearman only takes 0, .5, 1. ICC of raters -.02 to .51 |
| SignBLEU 2406.06648 Fig. 5 [full text] | 4 native signers rank 147 items; 18 raters on 53 | Ranking, easy items up to .727, hard items best .366; fidelity best .494, naturalness .252 | Needs gloss tiers; scores annotations, not motion |
| 2609.03734, QA instead of BLEU for translation [abstract and parts] | Existing human rankings of text | QA closer to humans than BLEU-4, 6-7 times more paraphrase-invariant | About the text side of BT |

- **No correlation reported** for DTW-PA-JPE in the SOKE protocol with Deaf raters. SEEL, SignNMFlow, SignSparK, LaCRoS and M3T run preference studies without correlating any metric; 2612.41070, 2606.01643 and SiLVERScore state or show none.
- Results flip with the test set, even inside one paper. BackTranslation2.0 Table 3, understandability, Pearson: SiBLEU -.58 on known corruptions, .03 on synthetic, .96 on human signing (MaDiS: .86). SignCLIP pose-pose BSL: -.97, .85, .69 (WMT 2025, multilingual: -.10). DTW: .91, -.14, .04. **A correlation measured on one language, pose format and set of systems does not carry over.**
- The reference is not an upper bound of preference: raters preferred SignSparK's output to its own pseudo-GT in 72.63 % of trials [full text, 2603.10446].

### Q6. What happens to evaluators when the pose source changes?

- **They shift, even on perfect content.** Uni-Sign, trained on 2-D detections, gives 25.2 BLEU-4 on real detections (248 CSL clips) and on real signing from three fittings 21.7 / 14.9 / 17.1 with a naive joint mapping. An adapter calibrated once per source gives 22.5 / 19.5 / 22.0 [full text, 2612.41070 Table A7]. The remaining gap still depends on the source.
- **Retraining per source** makes numbers comparable within an evaluator only. KeepSign Table 3 trains four recognisers from scratch per source: Uni-Sign CSL test WER is 56.29 with KeepSign poses, 62.29 with SOKE poses, 95.39 with OSX. 2604.24609 Table 2: BLEU 9.4 to 11.7 on PHOENIX over eight estimators [full text].
- **Two evaluators can order rows differently.** SIGNTOK Table I: on PHOENIX, evaluator S scores generated signing 18.07, above the reference at 15.00; the authors call that corpus inconclusive. SignFML Table 4: its advantage over the reference (-4.26 WER) shrinks to -0.88 and +0.04 with two independently trained evaluators [full text, 2612.11238].
- **Some evaluators remember the training text.** LaCRoS: one BT model returns a training sentence for 56.5 % of CSL reference clips, Uni-Sign for 2.4 %. On the PHOENIX half closest to the training set the reference BLEU-4 is 33.5, on the other half 7.18 [full text].
- **Self-trained evaluators are unstable.** One trained on How2Sign reads the reference at 4.25 BLEU-4, gives a frozen body almost half of that, and moves by up to 0.8 when retrained (2612.41070 App. E).
- **How2Sign has almost no headroom.** Ceiling 6.85, SOKE 0.74, frozen pose 0.79-0.87, wrong sentence 0.68 (2612.41070 Table A6). Own evaluators reach 1.24 (2606.01643) and under 2 (MV-Sign).
- **Retrieval models**: SignCLIP fine-tuned on two ASL datasets fails on a third (SiLVERScore: R@5 0.0005 on ASL Citizen). SiCLIP is trained on reference poses of the same training sets (MaDiS). No test of SiCLIP on *another* fitter than its training source was found, although 2612.41070 gets 52.1 for the second signer on SignSparK fits.
- **Answer**: usable on another source only with an adapter calibrated on real data, and only when the reference ceiling, the frozen pose and the wrong sentence are re-measured on that source with the same evaluator.

---

## 2. What neighbouring fields teach

| Field | Evidence | Use here |
|---|---|---|
| Representational similarity, Nili et al. 2014 [definition read on the PMC page] | Noise ceiling as a *range*: upper bound = correlation with the group mean that includes the subject, lower bound = leave-one-subject-out. A low ceiling calls for better data, not a better model | Report the ceiling as an interval; leave one signer out |
| MT references, Freitag 2020, 2004.06063 [full text, parts] | The choice of reference changes the correlation; standard multi-reference BLEU does not help at high quality | More references do not replace better ones |
| Captioning, CIDEr 1411.5726 [full text, parts] | Up to 50 references per image; agreement rises with the number and saturates | Sign corpora have 1 to about 10 renditions: discriminate, do not average |
| Label noise, Northcutt 2021 [abstract only] | At least 3.3 % label errors on average over 10 test sets; on corrected ImageNet labels ResNet-18 beats ResNet-50 if mislabelled items rise by 6 % | Test whether the **ranking** survives a change of reference |
| Speech: MCD | TTSDS2 2506.19441 Table 3: Spearman of MCD with listeners -.13 to -.74 over 12 conditions, mean -.42 (my average). 1906.03402 Table B.1: MCD-DTW follows *similarity to a reference* well when text and speaker match | A DTW distance is a similarity measure, not a quality measure |
| Speech: anchoring | TTSDS 2407.12707: S = 100 W_noise / (W_real + W_noise). TTSDS2: mean .67 with listeners | Precedent for scores placed between a real and a degenerate set |
| Speech: length | V2C 2111.12890: MCD-DTW-SL = path mean x max(M,N)/min(M,N), because plain MCD-DTW can look good on partial matches (Eq. 10) | Precedent for a path mean with a length penalty |
| Gesture: FGD | Yoon 2020 Table 1: agrees with raters 59.6-70.5 %, raters among themselves 72-94 %, joint error 33-61 %. GENEA 2022 Table 5: Kendall about -.5, the only significant metric | Distribution distances see naturalness, not content |
| Gesture: rating bias | GENEA: natural motion paired with *unrelated* speech was rated second most appropriate in 2020 | Raters reward realism: ask for content by matching, not by a scale |
| Motion | Voas 2023 Table 1: joint error .12-.23 at model level and .21-.25 per sample; R-precision .82/.76 at model level, .04 per sample. MotionCritic Table 1: 85.1 %, joint error 62.7 %, and **MoBERT 49.4 %, chance, on data it was not built for** | A learned metric must be re-validated on each new domain |
| Fréchet distances | CMMD 2401.09603: FID is biased, the bias depends on the model, and it can contradict raters | Use an unbiased kernel distance or a fixed sample size |

---

## 3. [proposal] Six metrics for a pseudo-GT benchmark

None of this is validated. Common rules
- Report old DTW-JPE only as a legacy column, always beside the frozen pose and the length ratio.
- **One shared path** for body and both hands. Divide by path length and multiply by max(M,N)/min(M,N), as in MCD-DTW-SL. Print the length ratio as well.
- Every metric is printed with four rows: reference, second signer, frozen training mean, wrong sentence of equal length.
- Paired bootstrap, clustered by sentence and signer.
- `R` = set of (frame, part) where the reference is trusted: two fitters agree within a tolerance *and* the part is visible to an independent 2-D detector. Coverage |R| is always printed.

### M1. Sentence identification (content, no trained network)
`ID = mean over clips of P[ d(x, own ref) < d(x, distractor) ]`, with K distractors: other sentences, **same signer as the reference**, length within 10 %. `d` = per-frame shared-path distance on R. Chance = 50 %.
- *Catches*: wrong or content-free signing. An output that ignores the input is at chance on average, provided own and distractor clips are exchangeable [inference]. The frozen *training* mean must land there. The frozen mean of the reference clip will not: it carries posture from the answer.
- *Why same-signer distractors*: the nearest neighbour of a raw pose is the same signer in 95.5 % of cases, the same sentence in 2.3 % (SIGNTOK Table II).
- *Blind to*: low amplitude (a damped copy still identifies its source). M5 covers this.
- *Attack*: "a retrieval score in pose space, easy on short closed-domain corpora". Defence: report by K and by similarity of the sentences.

### M2. Human-anchored part error with the reference noise floor (form)
`E_p = mean over path and R of ||x - y||_p`, for p = arm, palm orientation (angle), fingers (wrist frame), wrist location (torso frame). Print `E_p` in mm or degrees beside `N_p` (two fitters, same video, **same frame, no warping**), `H_p` (second signer) and `W_p` (wrong sentence). A difference between systems that is smaller than the change caused by swapping the fitter is called a **tie**.
- *Catches*: wrong handshape, orientation, place; also over-reading of small gains.
- *Known failure*: the frozen pose can beat the second signer (Q1). Hence M2 never ranks alone, only among systems that pass M1 and M5.
- *Attack*: "fitters share WiLoR or SMPL-X, so N is too small". True: N is a **lower bound**. Use fitters with different hand networks, and motion capture (SGNify) where possible.

### M3. Phonological agreement on trusted frames (what is wrong, in linguistic terms)
For handshape, palm orientation, location or contact, movement direction, two-hand relation (offset between wrists and time lag): `A_q = share of trusted frames with error_q <= tau_q`. `tau_q` is fixed on *real* data as the equal-error point between same-sign and different-sign pairs, on a train split, then frozen.
- *Catches*: one wrong finger, flipped palm, missed contact, hands out of phase, all diluted in a joint mean.
- *Extra controls*: flip the palm by 90 degrees, swap the handshape, shift one hand by 0.3 s, move the hand 5 cm. **Only the matching component may drop** (specificity, the weak point of BT2.0's classifiers).
- *Attack*: "the detector is as noisy as the pose". Validate handshape on the 3361 PHOENIX frames, the others on ASL-LEX-labelled isolated signs. Orientation has no strong labelled set: declare it geometric only.

### M4. Content through frozen evaluators (meaning)
`C = (B(x) - B(floor)) / (B(ref) - B(floor))`, floor = the better of frozen pose and wrong sentence; B = BLEU-4 **and** likelihood of the correct text. Two evaluators of different families, one shared adapter per pose source, and the share of outputs equal to a training sentence.
- *Catches*: motion that looks right and says nothing (tokeniser round trip: 21 % of the ceiling).
- *Do not use alone on How2Sign*: too little headroom.
- *Attack*: "evaluator tuned to one pose source". Report the ceiling per source and the change of ranking between evaluators.

### M5. Movement realism (dynamics and duration)
Ratios to real signing, target 1: hand travel per second, amplitude (SD of wrist and fingertip position), speed, jerk above and below a cut-off, clip duration. Plus an unbiased kernel distance between short movement pieces of generated and real clips. The reference is **low-passed at the cut-off where the two fitters stop agreeing**, because reference jerk is partly noise (KeepSign: face jerk inside occlusions 29-34 times the clean level on CSL before filtering).
- *Catches*: freezing, damping, truncation, trembling, over-smoothing.
- *Blind to*: content; the wrong sentence passes by design.
- *Attack*: "smoothing the reference sets the answer". Print results for three cut-offs.

### M6. Certificate of the reference (scores the pseudo-GT, not the generator)
(a) `N_p / (W_p - H_p)`: share of the usable range eaten by reference noise. (b) Second-signer identification: M1 applied to **real** clips, the higher the better the pose source keeps content. (c) Rank stability: Kendall tau of the system ranking under reference A against reference B. (d) coverage |R|.
- *Catches*: a benchmark whose winner depends on the fitter.
- (b) needs neither motion capture, nor gloss, nor a network. It does need repeated sentences: CSL-Daily, a small set on PHOENIX.
- *Attack*: "over-smoothing the signer away could raise (b)". Pair it with 2-D reprojection error and M5.

### Controls and expected outcome

P = pass (scored as it should be), F = known or expected failure. *Italic* = published evidence exists for a close variant; the rest is predicted and must be run.

| Control | Should happen | Legacy DTW-PA | M1 | M2 | M3 | M4 | M5 |
|---|---|---|---|---|---|---|---|
| Frozen pose (training mean) | Near the worst | *F against SOKE on the body: 6.11 to 6.03, hardly worse* | P | *F* | P expected (movement), F possible (location) | *P* | P |
| Wrong sentence, equal length | Worst content | *P* | P | *P* | P | *P* | blind |
| Second signer | Near the best | *F* | P expected | *F against frozen* | to be tested | *P (CSL)* | P |
| Real motion, 25 % amplitude | Clearly bad | *F* | blind | *F* | P on location | *P* | P |
| Real motion, low-passed | Slightly worse, then worse | F expected | blind | weak | P on handshape change | to be tested | P |
| Real motion plus noise | Slightly worse | P | P | P | P | to be tested | P |
| First 70 % only | Clearly worse | *F* | P expected | F alone | P if missed frames count | P expected | P (duration) |
| One hand shifted in time | Worse | F (separate paths) | weak | P (shared path) | P (two-hand) | to be tested | blind |

No single metric passes every row. Acceptance rule: a metric enters the benchmark only for the rows it passes on real data, with thresholds written down **before** any model is scored.

### What a reviewer will attack first
1. **No Deaf validation.** Six metrics that pass synthetic controls are still not shown to follow signers. Minimum: Deaf signers of the language *choose which of four sentences was signed*, analysed per clip and **within system**. WMT 2025's kappa of .36 argues for several raters per clip.
2. **The human ceiling is a CSL-Daily ceiling.**
3. **Circularity.** The same fitter gives training data, reference and evaluator input. Fix one fitter for the reference and score every system also against the second.
4. **Too many numbers.** Suggested headline: M1 and M4 for content, M5 as a gate, M2 and M3 as diagnosis, M6 once per corpus.
5. **Trusted frames are the easy frames.** Masking removes fast and occluded hands, where systems fail. Always print the unmasked score and the coverage next to it.

---

## 4. Entries

- **2612.41070**, Auditing the Evaluation of SLP with Known-Content Controls (Pelykh, Sincan, Bowden, 24 Dec 2026) [full text]. Negative, graded and positive controls on three fittings of CSL-Daily, two of SOKE's metrics on How2Sign. States that no human evaluation was run. Asks authors to report frozen pose, 25 % amplitude, wrong sentence, second signer, length ratio, input swap, tokeniser round trip and a shared public BT with its ceiling. Input swap: SOKE falls from 3.0 to 0.1, SignSparK with keyframes stays 15.8 against 15.5, so its content comes from the keyframes.
- **2606.01643 v3**, Diagnosing Collapse in SLP (Hong, Kosecka) [full text]. Diversity and faithfulness ratios in a frozen motion autoencoder. How2Sign models .89-.98 against a human .849. Limits: no signer judgement; hands reconstructed worse than body; test clips used in checkpoint selection.
- **2510.07453 / 2025.wmt-1.4**, Meaningful Pose-Based Sign Language Evaluation (Jiang et al.) [full text]. Best human evidence available. Also sign retrieval (Table 2): Ham2Pose nDTW mAP 27 %, DTWp 53 %, nDTWp 55 %, SignCLIP 50 %, fine-tuned 91 %.
- **2606.28673**, BackTranslation2.0 (Cory et al., ECCV 2026) [full text, not the supplement]. Win rate of the clean clip over its corruption (Table 5): handshape score 79-88 %, location score 73-98 %.
- **2509.03791**, SiLVERScore [full text]. Video-text embedding, no reference video. Correct against random pairs AUC .99 on PHOENIX and CSL, BLEU-4 .72. Works on RGB, so generated poses must be rendered.
- **SiCLIP and R@1**: introduced in MaDiS 2601.19577 [full text], trained on reference sign-text pairs of the same training sets. SEEL 2611.33588 [full text] reports sign-to-text R@1 with MaDiS's released model, DTW-JPE without Procrustes, and a study with 6 professional signers (7.20 against 8.50 for reference motion). An earlier audit in this repository (`docs/slp-motion-research/03-do-luong.md`) found that the released MaDiS code ranks inside test batches, and that its SiBLEU counts unigram precision; not re-checked here.
- **2411.17799**, SOKE [full text and code]. PA body / hand: How2Sign 6.82/2.35, CSL 6.24/1.71, PHOENIX 4.77/1.38 with its dictionary.
- **2609.33339**, SignNMFlow [full text, metrics]. SOKE protocol; 5 professional signers, 81.11 % preference. No ceiling, no correlation.
- **2612.15280**, LaCRoS [full text]. Mean pose beats four published methods on every benchmark (Table 2). 10 participants, 74 % preference; hearing status not stated.
- **2611.23944**, SIGNTOK [full text]. Two evaluators, human floor and ceiling per aligned frame, seed noise 0.2-0.5 mm.
- **2508.06951**, SLRTP 2025 [full text]. Winner exceeds the reference in BLEU-1 (34.85 against 34.40); second team's output is 2.463 times too long.
- **2607.14836**, PIDiffSign [full text, evaluation]. BT with ceiling and static floor (CSL WER 47.80 ceiling; static about 100). Differences under 1 WER called noise. Path-normalised DTW.
- **2603.23617** M3T; **2610.24109** BLANC; **2603.10446** SignSparK [full text, parts]. M3T: fully controlled comparison would need a common pseudo-GT. BLANC: best DTW and best BT occur at different settings.
- **2611.06781** SRVQ; **2611.07811** MV-Sign; **2612.11238** SignFML; **2609.05742** SeRV; **2611.33818** SOT [searched for metric sections]. MV-Sign omits BT on purpose because evaluators are rarely released.
- **2211.13613**, Ham2Pose [full text]. nDTW-MJE validated by same-sign retrieval on AUTSL: mAP .58 against .29 for APE (Table 1). WMT 2025 gets 27 % for it on other data.
- **2612.17011**, KeepSign; **2604.24609**, pose estimators for translation [full text, parts].

Code already in this repository that covers part of the proposal: `src/slp/evaluation/metrics.py` has `soke_protocol_scores(path_normalized=...)`, `person_parts` / `part_errors` (shared path, parts), `nearness` (own / other distance, random distractors), `soke_kinematics`, `real_distance`, `length_ratio`, `articulatory_geometry_scores`, `cluster_bootstrap_ci`. Missing there: trusted-frame mask, fitter noise floor, same-signer length-matched distractors, rank stability. `methods/pseudo_gt/src/audit/` holds `two_fitters.py` and `second_signer.py`, whose names match M6 (a) and (b); I did not read or run them.

---

## 5. Search log

Web search, 27-28 Dec 2026. Search summaries were used only to find papers.
- Q2: "human ceiling second signer same sentence sign language production metric DTW inter-signer variability repeated sentences"; "sign language production evaluation human ceiling 'second signer' OR 'another signer' same sentence DTW back-translation reference ceiling PHOENIX How2Sign repeated sentences".
- Q3 (nothing direct): "sign language production evaluation 3D pose reference noise pseudo ground truth metric reliability"; "... confidence-weighted pose error metric unreliable keypoints pseudo ground-truth evaluation masking low-confidence hands"; "3D sign language pose fitting inter-method disagreement SMPL-X fits same video different estimators distance noise floor PHOENIX hands"; "two pose estimators agreement as uncertainty sign language ... disagreement masked metric"; "... reliability weighting confidence weighted DTW joint error unreliable reference frames hand visibility mask metric 2026".
- Q4: "sign language generation evaluation phonological parameters handshape location movement metric generated signing pose"; "handshape recognition model generated signing evaluation HamNoSys prediction from pose 3D-LEX"; "Koller Deep Hand ... PHOENIX"; "phonological feature recognition ... ASL-LEX 2.0 SLGCN ... Sem-Lex"; "Tarigopula posterior-based analysis ..."; "December 2026 ... new evaluation metric handshape location movement ... Deaf judgement correlation".
- Q5: "sign language production evaluation metric human signers validity 2026"; "SignBLEU ... correlation human evaluation"; "PIDiffSign ...".
- Q6: "SLT back-translation evaluator ... generalization across pose estimators cross-pose-source evaluation SMPL-X".
- Neighbouring fields: noise ceiling and RSA; annotation noise and OKS; Freitag 2020; FGD and GENEA; text-to-motion metrics; MCD against MOS (two queries); Northcutt 2021.

Not verified
- Tarigopula ICASSP 2024 and thesis, Tornay 2020: the publisher's site did not answer.
- BackTranslation2.0 supplement (detector accuracies); SignWriting-based scoring (no dedicated query); SignBank as a label source (no dedicated query).
- MaDiS correlations are read from a figure. I did not find how many sentence pairs SIGNTOK's human rows use; its pair-distance figure uses 373.
- For OKS, a published tolerance based on annotator variance exists in 2-D pose evaluation; seen in search summaries only, not used as evidence above.
