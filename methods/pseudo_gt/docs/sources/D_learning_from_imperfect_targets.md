# D. Generators that learn from imperfect targets, and what is still broken in sign language production

Literature note, 28 Dec 2026. Fitting side: `A_pose_pipelines.md`. Earlier notes on SLP systems, flows and latents: `/home/haipd/SLP/docs/slp_redesign/sources/`.

**Evidence tags**
- [full text]: read in the paper. [full text, parts]: only the relevant sections, tables or proofs were read.
- [abstract only], [code]: as named. [repo]: number taken from this repository's notes or validation measurements, not re-checked here.
- [inference]: my reasoning, not stated by a source.
- "Not found" means "not found with the queries in section 5". It is never a priority claim.

**Words.** Noise time t runs from 0 (clean) to 1 (pure noise); sigma is the noise-to-signal ratio, t = sigma/(1+sigma) on a linear path. "Gate" = use a target only above a noise level t_min. "Mask" = drop a target from the loss at every t. "Weight" = keep it at every t with a smaller factor. BT = back-translation BLEU-4. PA = Procrustes-aligned DTW error, body / hand.

---

## 1. Answers

### 1.1 Does any sign work train a diffusion or flow model with reliability-dependent noise levels or masks?

**Not found**, for sign language production or any other sign motion generation. The near misses, closest first:

| Work | What it does with reliability | What is missing |
|---|---|---|
| [HybridSign](https://arxiv.org/abs/2507.09105) v4, text to 2D sign | Adds beta x mean keypoint confidence of a frame to the attention logits (Eq. 17). Plain to confidence-aware attention: BT 5.83 -> 6.48, DTW 5.50 -> 3.89 on How2Sign (Table 5) [full text] | The loss is unweighted (Eq. 18-19). One value per frame, not per part. The model conditions on its own output at test time; I found no statement of where confidence comes from then |
| [SignMimic](https://arxiv.org/abs/2609.14122), sign video mimicking | Drops low-confidence joints; reconstruction loss only on "masked & high-confidence joints" (Table 1) [full text] | The loss belongs to a deterministic 2D pose autoencoder. The diffusion renderer is separate. No text input |
| [2612.11238](https://arxiv.org/abs/2612.11238), sign flow matching | Applies a translation loss only when t > 0.3 of its own time axis, i.e. when the one-step estimate is clean enough [full text, parts] | Gated by the state of the sampler, not by the quality of the target |
| [MV-Sign](https://arxiv.org/abs/2611.07811) | Detects unreliable hand frames and **fills them by interpolation** [full text]. Ships a per-hand valid mask that its own training does not use [code, from note A] | The filled values are trained on as if they were observed |
| [BLANC](https://arxiv.org/abs/2610.24109) | Confidence weights on its **duration** targets [full text] | Pose targets are unweighted |
| Spoken2Sign, KEEPSIGN, SeRV, Seeing Through Hands | Confidence or visibility inside the 3D **fit** [full text; the last abstract only] | Information is dropped before generation |

Closest outside sign: per-frame quality labels in motion diffusion (StableMotion, 3.8), visibility-masked flow matching on 3D bodies and scenes (GenLCA, Seen2Scene, 3.4), and noise-gated training on hand-tracking data for robots (X-Diffusion, 3.2). GenLCA does combine a per-token mask with text, but for static bodies. **For motion, none of these combines per-part reliability with a text condition** [inference].

On the ten named systems, plus SeRV, SignGPT, SOT and SIGNER, a text search for confidence, visibility and signer terms found:

| Question | Answer |
|---|---|
| Pose loss weighted by confidence? | Not found |
| Unreliable frames masked in the loss? | Not found (MV-Sign interpolates) |
| Signer identity as a condition? | Not found as a model input. SignSparK's released **retrieval** mode looks up the test clip's signer [code, repo]. "Motion is the Choreographer" (2508.04049) and SignMimic use identity only for rendering or retargeting [full text, parts] |
| Several valid renditions modelled? | Only in representation learning: SIGNTOK uses other signers' renditions as positives [full text, repo]. Generators sample from a distribution but train on one rendition per example |

Absence in a paper does not prove absence in its code. I did not read all ten code bases.

### 1.2 Which theorem justifies using a poor target only at high noise?

**Ambient Diffusion Omni, Theorem 4.2** ([2506.10038](https://arxiv.org/abs/2506.10038)) [full text]. For P, Q supported on a set of diameter D,

`TV(P * N(0, s^2 I), Q * N(0, s^2 I)) <= TV(P, Q) * D / (2 s)`

Noise makes the good and the bad distribution hard to tell apart. With Theorem 4.1 this gives a bias-variance trade: above some t_min the extra samples lower the variance term by more than they add bias.

**[Ambient Diffusion Policy](https://arxiv.org/abs/2606.12365), Theorem 1** is closer to motion [full text]. If two stationary Gaussian signals share their spectrum below a frequency f*, and the tail follows a power law, the distance falls as 1/s^2 whatever its starting value. Theorem 2 covers the opposite end: at very low noise the denoiser is local, so data that are globally wrong but locally right can be used there.

What these assume, and where signing may break it:

| Assumption | In signing |
|---|---|
| The error is high-frequency (Policy Thm 1; Omni Fig. 3 shows blur works, colour shift and masking need far more noise) | True for tracker jitter. **False** for a wrong handshape, palm angle, depth or hand position held over a whole sign [inference] |
| The target distribution is the same marginal one | We need p(motion given text). Two text-conditional distributions can differ although the marginals are close. X-Diffusion conditions its good/bad classifier on the state for this reason [inference] |
| A trusted clean subset exists and is labelled | We only have proxies (detector confidence, view agreement). Labels made by the tool that made the poses share its errors |
| Whole samples are good or bad | We need gates per part and per frame. Omni names patch-level annotation as future work. **No theorem read here covers it** |
| The comparison is between upper bounds | The authors state that a matching lower bound is missing. "Better than clean-only" is therefore shown by experiment, not proved |

**How strong the gate must be** [inference, own calculation]. For a fixed offset of norm d, TV <= 0.1 needs s of about 4d. Take 45 hand dimensions over 5 neighbouring frames, error 0.3 standard deviations per dimension, and the worst case of one correct answer per text:

| Error | s needed | t_min |
|---|---:|---:|
| White jitter (Pinsker bound) | 2.2 | 0.69 |
| The same size, coherent over the 5 frames | 17.9 | 0.95 |

So gating is useful against jitter and close to plain masking against a wrong handshape. **For absent hands, use a mask.** The large gains must come from correct reliability labels, not from the schedule.

### 1.3 When does weighting by confidence not help, or hurt?

| Evidence | Result |
|---|---|
| [eps4P](https://arxiv.org/abs/2609.26672) Fig. 5(a) [full text, parts] | Low-precision data at weights .25, .5, 1: **no nonzero weight beats leaving the data out** (48.3%). Gating the same data in noise time gives 73.3%; the opposite window gives 30.0% (Table IV) |
| Ambient Policy, Table 3 and Fig. 10 [full text] | Tuned co-training weights 22.7% against 93.3% with a noise window on block sorting. Weights are called critical and fragile |
| [Byrd & Lipton](https://arxiv.org/abs/1812.03372) [full text, parts] | The effect of importance weights fades over epochs once a deep classifier can fit the training data |
| [Zhai et al.](https://arxiv.org/abs/2201.12293) [abstract only] | Over-parameterised models under reweighting end close to the unweighted solution |
| [Seitzer et al.](https://arxiv.org/abs/2203.09168) [full text, parts] | Learned variances (weight 1/sigma^2) starve hard points: badly fitted regions get less and less gradient. **For signing the hard points are the fingers** [inference] |
| [Robust Flow Matching](https://arxiv.org/abs/2611.13324) Table 3-4 [full text] | 20% corrupted images: plain 73.17 FID, Huber 67.02, against 2.91 with residual-based weights. Under label noise L1 is worse than the plain loss (3.20 -> 6.02). The authors warn that rare valid modes are down-weighted |
| [ViMoGen](https://arxiv.org/abs/2510.26794) Table 5, SDXL Table 2, QA-MDT Fig. 1b [full text, parts] | Throwing low-quality data away often loses more than it gains |

Weights did work in some settings: HybridSign's attention bias, Robust FM's residual weights, and hard visibility masks (3.4). The pattern [inference]:
- A **hard mask on absent data** is well supported.
- A **soft weight on wrong data** is not: at 0.3 the model still learns the wrong answer, only more slowly.
- If confidence correlates with content (fast, contacting, crossing hands score low), weighting removes exactly the signs that are hard to read.

### 1.4 Three most promising generator ideas

All arms: same length rule, same parameter count, validation split, two or more seeds. **Score on high-reliability frames separately, and with a sign reader.** The ordinary DTW reference contains the same errors as the training target, so a better model can score worse on it.

**Idea A. Reliability-routed flow: a noise window per part and frame.**
- Each token (body, left hand, right hand, face, per frame) has a class. Absent: masked, input replaced by a learned placeholder. Jittery: used only for t >= t_min. Reliable: used everywhere.
- Bad tokens must also enter the network noised or as the placeholder, or the clean neighbours learn to rely on them [inference].
- *Simple rival:* mask absent hands in the loss and low-pass the rest. Given 1.2, this may capture nearly everything.
- *Falsify:* corrupt a clean subset with known errors (jitter; 1-3 frame drop-outs; a wrong handshape for a whole sign). Compare no action, soft weight, mask + filter, routing, and **routing with the reliability map shuffled across clips**. Drop the idea if routing does not beat mask + filter on finger accuracy and sign recall, or if the shuffled map does as well.

**Idea B. Reliability as a condition, with "reliable" requested at sampling.**
- Feed the reliability of each part and frame as an input, drop it at random, ask for "reliable" at test time, optionally with guidance. All data are used and no threshold is needed.
- Support: StableMotion, SDXL, QA-MDT, and noisy-transcript TTS (3.8). This is the only idea with a controlled analogue on **weak labels** and small data.
- *Simple rival:* pretrain on everything, then fine-tune on the most reliable clips. In Omni this had slightly better FID (10.27 against 10.61) but lower diversity.
- *Falsify:* (1) shuffle labels between clips of similar speed; (2) ask for "unreliable" and check that absent-hand flashes return; (3) check that "reliable" does not mean "slow and far from the face". Compare speed, contact rate and signing space with real motion. Drop the idea if (3) fails after matching for speed.

**Idea C. Separate signer from content, and learn from more than one valid rendition.**
- Signer code (bone lengths, rest pose, signing space, tempo) as an input; content target = the motion without it. Where a hand is missing, train on **one random draw** from a completion model, never on the mean (3.5). Where another signer performed the same sentence, use both.
- Support: in this repo knowing the signer lowers PHOENIX body error 4.80 -> 4.07 but hardly moves sign recall (50.9 -> 51.6%) [repo]. SIGNTOK: nearest neighbour is the same sentence by another signer for 2.3% of raw poses and 81.5% of its codes [full text, repo].
- *Expect better distance, not better content* [inference]. The repo numbers say so.
- *Simple rival:* retarget every clip to one skeleton, subtract the clip's mean pose, add a signer embedding. Report "text only" and "text + signer" as separate protocols.
- *Falsify:* swap signer codes between clips. Bone and rest pose must follow the code and a reader must return the same signs. Drop the idea if the simple rival matches it, or if a signer classifier still reads the signer from the content part.

**Order.** Start with the rivals of A and C (mask + filter, retarget + signer embedding); they cost little and may remove the need for the rest. B is the best first real method. Test on How2Sign first: that is where targets seem to hurt most (section 2).

---

## 2. Weaknesses of current SLP systems: targets or generator?

### 2.1 Where the content is lost

| Corpus | Evidence | Reading |
|---|---|---|
| CSL-Daily | SOKE's fits read at 22.4 BT; another signer's rendition 22.2; the reference passed through SOKE's **tokenizer** 4.8; SOKE itself 3.0 (re-implemented, no retrieval) ([2612.41070](https://arxiv.org/abs/2612.41070) Table 1) [full text] | **Targets carry the content. Most of the loss appears at the tokenizer**, a little more at the generator. The authors call the round trip a reference point, not a bound, and BLANC's translator sees a much smaller loss (2.2) |
| How2Sign | The fits read at 6.9 against about 15 for keypoints detected on the real video (App. F). SOKE .74, tokenizer .75 and wrong sentence .68 cannot be separated [full text] | **Targets probably lose about half**, though the adapter from body model to keypoints may take part of it. The generator cannot be judged with this reader |
| PHOENIX | No matching audit found. Left hand absent in 18.4% of frames, right in 5.9% [repo] | Mixed. Jitter and drop-outs are copied; content failure is mostly unexplained |
| CSL, judged by signers | Real video 9.20, fitted motion 8.50, SEEL 7.20, MaDiS 6.13, SignSparK 5.17 of 10 (SEEL; 6 signers, 25 clips) [full text, repo] | Fitting costs .7, the best generator a further 1.3 |

**Consequence:** on CSL better learning from imperfect targets cannot fix the main failure. It can fix hand flashes, jitter, contact and signer offsets.

Another warning from the same audit: on How2Sign a frozen mean pose scores 3.61 body PA against 6.93 for SOKE, and on CSL another real signer (5.32) is no better than a still pose (5.09). **Signer offset and timing dominate the distance.** [full text]

### 2.2 System by system

| System | From the targets | From the generator, tokenizer or protocol |
|---|---|---|
| SOKE | Same model on new poses: 7.92/3.07 -> 4.58/1.95 PA (MV-Sign Tables 1, 5). Upper limit only: the reference changed too and idle frames were cut. Facial targets have low variance (M3T) | Tokenizer round trip keeps 21% of CSL BT. BLANC's Table 10 reports 76-83%, so the size is disputed, the direction is not |
| MaDiS | Same poses as SOKE; copies them | Signs 36% shorter than real on How2Sign [repo]; rated below SEEL on the same targets |
| SEEL | Rated 1.3 below its own targets | Joining its two training signals lowers DTW 18-21% on **unchanged targets**, so much of the earlier error was not in the targets |
| SignNMFlow | Raw-space model reproduces reference jitter: 13.5/14.7 mm against 12.6/16.5 in the reference [repo] | Two-hand contact at the right time 51.2% against 74.2% for another real signer on CSL [repo] |
| SignSparK | Its fits read at 18.9 BT and another signer's at 18.7, so targets are fine | Text only: BT 0.2. With reference keyframes 15.8, and still 15.5 when the sentence is swapped. The keyframes carry the content |
| BLANC | Fits hands about as well as SOKE's pipeline on mocap: 9.17/9.83 against 10.55/8.94 mm (Table 6) | Loses to SOKE on CSL BT (2.13 against 2.66) |
| LaCRoS | Uses its own poses, so numbers are not comparable with SOKE rows | On SOKE poses its tokenizer keeps far more: 7.46 against 2.41 on CSL. A mean pose equals trained systems on PA-DTW |
| SIGNTOK | Raw poses are organised mostly by signer (2.3% retrieval). Other signer 47.6 mm, other sentence 69.0, generators 57-58 | Generators sit between "same sentence" and "other sentence" |
| SRVQ | No separate evidence found | Dropping half of the frames **improves** DTW (Table 6): a protocol weakness |
| MV-Sign | Strongest evidence for targets: 42% / 36% lower PA with poses changed and the model fixed | Its model change alone gives 1.95 -> 1.86 hand. No BT, so a gain in content is not shown |

All rows [full text, repo], except where a number is marked [repo] or comes from the audit.

### 2.3 Failure by failure

| Failure | Mainly from | Evidence |
|---|---|---|
| Hand flashes to a fixed pose | **Targets** | Fixed pose in the reference, runs of mostly 1-3 frames; 91% of the baseline's PHOENIX clips copy it [repo] |
| Jitter above 6 Hz | **Targets** | About 1.1 hand points on PHOENIX; removing it leaves readability at 69.1 -> 68.5% [repo] |
| Constant offset, bone lengths, signing space | **Signer variation**, not predictable from text | Shifting each clip to the true mean pose lowers body error 18/13/30% on PHOENIX/CSL/How2Sign. A text-to-signer classifier is below majority guess [repo] |
| Half-closed hands | **Generator** (averaging over uncertain content) | Clear fingers 40% real, 39.8% second real signer, 21.8-38% generated [repo] |
| Lost two-hand contact | Generator on CSL (another signer's fitted poses reach 74.2%). Unknown for PHOENIX and How2Sign | [repo] |
| Flat face | Both suspected | Low-variance facial targets (M3T); amplitude .13-.41 of real in the baseline [repo] |
| Low sign recall | **Generator and tokenizer** on CSL | Section 2.1 |
| Few signers per sign | **Data** | One, two, three, four signers per sign: accuracy .500/.629/.705/.758. Mocap instead of video fits: .704 -> .747 (MySign Tables 11, 6) |

---

## 3. Methods

Format: **problem -> mechanism -> evidence -> assumption that may fail for signing -> cheap test.** Tests need no large training run unless stated.

### 3.1 Ambient Diffusion Omni ([2506.10038](https://arxiv.org/abs/2506.10038)) [full text]
- Problem: many poor samples, few good ones.
- Mechanism: poor samples enter only for t >= t_min; t_min per sample from a noise-conditional good/bad classifier. The loss target accounts for the noise already added.
- Evidence: CIFAR blur, 10% clean: clean only 8.79 FID; all data 45.32 / 28.26 / 11.42 for three blur levels; Omni 6.16 / 6.00 / 5.34 (Table 2a). ImageNet gains are small (Table 1).
- May fail: errors in signing are often low-frequency; good/bad labels come from the tracker.
- Test: train a small good/bad classifier on noised 5-frame hand windows. The t at which it falls to chance is t_min. If it stays above chance up to t = .95, use a mask.

### 3.2 Noise gating for motion-like data: Ambient Policy, X-Diffusion, eps4P
- Problem: abundant actions with the wrong precision or the wrong body.
- Mechanism: low-precision data at high noise; precise but off-task data at low noise. [X-Diffusion](https://arxiv.org/abs/2511.04671) gates **3D hand tracking from video** with a classifier that also sees the state.
- Evidence: Policy Table 2, planar pushing: clean only 56.5, weighted mix 84.5, gate per dataset 87.0, **gate per sample 93.5**. X-Diffusion: +16% average success over baselines, 10 trials per task. eps4P Table III, hardest task: 48.3 with precise data only, 80.0 with both extra sources gated, 38.3 with the same sources mixed plainly. [full text; eps4P parts]
- Mixed: on the maze task plain mixing equals the gate (99.4 against 99.5, Policy Table 1).
- May fail: robot success forgives finger detail; sign meaning does not. Gains shrink when the clean set is small or the mix is already adequate.
- Test: Policy's per-sample gate against its per-dataset gate, using one clip-level reliability score before trying per-part gates.

### 3.3 Learning with known corruption: Ambient Diffusion, Tweedie + consistency, SURE, EM
- Problem: no clean data at all.
- Mechanism: [Ambient Diffusion](https://arxiv.org/abs/2305.19256) hides extra pixels and predicts them. [Consistency + Tweedie](https://arxiv.org/abs/2404.10177) is exact above the data's noise level, and a consistency loss covers the levels below it. [SURE-Score](https://arxiv.org/abs/2305.01166) uses Stein's unbiased risk [abstract only]. [DiffEM](https://arxiv.org/abs/2510.12691) and [SCSI](https://arxiv.org/abs/2512.10857) alternate between restoring data and training [full text, parts].
- Evidence: 90% noisy + 10% clean gives FID 2.81 on CIFAR, against 17.30 with the 10% alone and 60.73 with noisy data alone ([2411.02780](https://arxiv.org/abs/2411.02780), Table 1) [full text, parts]. **A small clean set is worth far more than its size.**
- May fail: needs a known, independent, zero-mean corruption with every coordinate visible sometimes. Pose errors are biased, depend on the motion and are not Gaussian.
- Test: on the few clips with a second view or mocap, regress the error on speed, contact and self-occlusion. If these explain it, the assumption is refuted.

### 3.4 Masked flow matching: GenLCA and Seen2Scene
- Problem: 3D targets reconstructed from views that do not show every part. **The closest match to absent hands.**
- Mechanism: invalid tokens are replaced by a learned placeholder and removed from the loss.
- Evidence: Seen2Scene Table 3: without masked training FPD 20.28, with it 14.56 ([2603.28548](https://arxiv.org/abs/2603.28548)) [full text, parts]. [GenLCA](https://arxiv.org/abs/2604.07273) (1.1M identities): without the mask the model copies the blur of unseen regions; a zero instead of a learned token gives wrong colours. Its ablation is **qualitative only** (Fig. 7) [full text, parts].
- May fail: a hand is unseen because of what it does (3.5). Always masking contact frames means contact is never learned.
- Test: mask absent-hand frames only. Count flashes and compare the resting-hand rate with real motion. This is the cheapest useful experiment in this note.

### 3.5 Flow matching with missing data ([2607.28698](https://arxiv.org/abs/2607.28698) v3) [full text, parts]
- Problem: some coordinates missing, by chance or by cause.
- Mechanism: fill the gap with a draw from its posterior and train as usual. One draw per example is enough (Cor. 5.2).
- Evidence: synthetic target, conditional spread relative to the truth: complete data .97, one fitted draw .97, **conditional mean .64** (Table 5).
- Meaning for signing [inference]: smoothing, interpolation and mean-hand filling teach the model too little variation. This may add to the soft-hand problem, but only on filled frames.
- May fail: the ordinary conditional is right only if missingness does not depend on the hidden value. Blur, contact and occlusion break this, and the paper shows a gap growing with the strength of the dependence.
- Test: hide visible hands artificially in the same contexts (fast, near the face), complete them by mean, interpolation and one draw, and compare finger spread and readability.

### 3.6 Known error covariance: NR-CFM ([2608.00064](https://arxiv.org/abs/2608.00064)) [full text, parts]
- Problem: observed endpoint = true sample + noise with its own covariance.
- Mechanism: corrects the flow target, in closed form for white noise and with a learned term for general covariance.
- Evidence: unconditional images; competitive with Ambient training, not always better.
- May fail: needs a calibrated covariance per sample and zero mean. No pose pipeline read here releases one.
- Test: check calibration before anything else: do 68% of two-view differences fall inside one predicted standard deviation?

### 3.7 A noise level per token: Diffusion Forcing and relatives
- Problem: one global noise level cannot express "this part is certain, that one is not".
- Mechanism: [Diffusion Forcing](https://arxiv.org/abs/2407.01392) draws an independent noise level per frame; noise acts as a soft mask. [Rolling Diffusion](https://arxiv.org/abs/2402.09470) raises noise into the future [abstract only]. [EgoForce](https://arxiv.org/abs/2605.13041) does this per frame for body motion with hand visibility flags [full text, parts]. [Spatial Reasoning Models](https://arxiv.org/abs/2502.21075) let the network choose the order.
- Evidence: camera observations corrupted at test time: success falls 4 points to 76% when they are marked as noisy, 48% for a next-frame baseline (Diffusion Forcing 4.4). Hard sudoku from near 0% to over 50% with predicted order (SRM Table 1) [full text, parts].
- **Known trap:** independent levels rarely produce "all clean" or "all noisy" inputs, the states used in sampling. SRM Table 4 shows that the mean level must be drawn uniformly.
- May fail: here the noise level marks an uncertain **input**. Setting it by the quality of the **target** is a different use, and none of these papers test it.
- Test: same network, shared t with a mask against per-part t, both scored by ordinary synchronous sampling.

### 3.8 Quality as a condition
- Problem: mixed-quality data; filtering loses coverage.
- Mechanism: give the quality as an input and ask for the best value at sampling.

| System | Label | Result |
|---|---|---|
| [StableMotion](https://arxiv.org/abs/2505.03154), Table 1 | Clean/broken per **frame**, generated together with the motion | Foot skate 3.76 -> 2.14, pops 1.91 -> .13% against no label. Trained on filtered data: 2.96, .23% [full text, parts] |
| [SDXL](https://arxiv.org/abs/2307.01952), Table 2 | Image size | FID: small images removed 43.84, kept 39.76, kept + label 36.53 [full text, parts] |
| [QA-MDT](https://arxiv.org/abs/2405.15863) | Audio quality | FAD 5.757 -> 5.602, quality score 3.796 -> 4.039. A U-Net ignored the label, a transformer used it [full text, parts] |
| Feng et al. 2026, TTS | Transcript quality per utterance and character | Word error: clean 5.2, noisy 15.9, + utterance label 10.4, + character label 9.6, both 8.4 (Table 4) [repo, note E] |

- StableMotion also starts inpainting **each frame at a noise level set by its estimated damage**, but only when repairing existing motion.
- May fail: "reliable" correlates with slow, frontal, non-contact signing. In StableMotion and Feng et al. one tool makes the labels and helps to score.
- Test: Idea B, checks (1)-(3).

### 3.9 Robust and residual-weighted flow: TRS ([2611.13324](https://arxiv.org/abs/2611.13324)) [full text]
- Problem: a minority of corrupted targets without labels.
- Mechanism: weight each sample by its own residual, measured late in time where corruption shows most.
- Evidence: Table 3: clean 2.67, plain 73.17, TRS 2.91; salt-and-pepper 3.61.
- May fail: absent left hands on CSL are 31.5% of frames, a mode of its own. Rare signs also have large residuals. **Use it as a detector for inspection, not as a training weight.**
- Test: rank training frames by residual. How many of the top 1% are tracker errors, and how many are rare handshapes?

### 3.10 Noisy sources and repeated restoration: Ambient Dataloops ([2601.15417](https://arxiv.org/abs/2601.15417)) [full text, parts]
- Mechanism: restore the data slightly with the model, retrain, repeat.
- Evidence: CIFAR blur 5.69 -> 4.95. Several posterior samples per item: 4.85 / 4.70 / 4.52 for 1 / 2 / 4 (Table 10). Too many loops collapse.
- May fail: the model rewrites rare handshapes into frequent ones, and errors gain confidence each round.
- Test: restore held-out clean clips that were corrupted on purpose. Count handshapes that changed class.

### 3.11 Motion generators trained on video-estimated motion

| Work | How poor motion is handled | Result |
|---|---|---|
| [GENMO](https://arxiv.org/abs/2505.01425) | No 3D pseudo-label trusted: supervises by **2D reprojection** of the generated motion | Motion-X R@3 .401 -> .472, FID .515 -> .207 with 2D data (Table 5); in-betweening 68.3 -> 58.8 mm (Table 6) [full text, parts] |
| [HY-Motion](https://arxiv.org/abs/2512.23464) | 3,000 h mixed, then fine-tuning on 400 h of high quality | Instruction score 3.05 -> 3.20; quality no better than 400 h alone. The jitter reduction is described, not tabulated [full text, repo] |
| [ViMoGen](https://arxiv.org/abs/2510.26794) | Keeps about 1% of web video motion; source-specific branches; simulated tracker noise on the condition | Adding video mocap: generalisation .48 -> .50, foot sliding .0033 -> .0042 (Table 5): coverage up, quality down [full text, parts] |
| [MotionMillion](https://arxiv.org/abs/2507.07095) | Confidence and jerk filters, **hands excluded** | No filtering ablation found in the parts read [full text, parts] |
| [Motion-X++](https://arxiv.org/abs/2501.05098) | Smoothing window widened where 2D confidence is low | A pre-processing step, used before training [full text, parts] |
| [HandX](https://arxiv.org/abs/2603.28766) | Filters implausible and inactive clips, adds mocap | Two-hand contact data; no confidence in the loss found [full text, repo] |

- **GENMO matters most here:** it uses the 2D evidence in the loss, so a hidden finger gives no gradient instead of a wrong one.
- May fail: reprojection cannot see depth or palm twist, and those carry meaning. It also needs cameras.
- Test: on clips with a side view, fit from the front only. Is the reprojection error related to the side-view error of the hand?

### 3.12 Semantic latents: representation autoencoders
- Problem: noisy raw coordinates; the latent might filter noise and expose content.
- Mechanism: flow in the features of a frozen encoder, with a decoder trained on noisy latents ([RAE](https://arxiv.org/abs/2510.11690)).
- Evidence: a standard transformer fails (23.08 FID) until the noise schedule is shifted (4.81) and the decoder sees noise (4.28). On motion, MoRAE's features do **not** improve text matching. In this repo a JEPA latent equals a plain autoencoder on PHOENIX hands [repo, note D].
- May fail: a latent can discard content together with noise, as SOKE's tokenizer does (21% of BT left).
- Test: **round trip through a sign reader before training any generator.** Reject a latent below about 80% of the reference [threshold is my choice].

### 3.13 Separating who from what
- Problem: signer offset dominates the distance and leaks into tokens.
- Speech evidence: [NaturalSpeech 3](https://arxiv.org/abs/2403.03100) splits content, prosody, timbre and detail with gradient reversal. Without the split, word error rises 1.81 -> 2.49 and speaker similarity falls .67 -> .55 (Table 3) [full text, parts]. CosyVoice removes the speaker vector from the **content** model: WER 2.96 -> 2.56 (zh) [repo, note C].
- Motion evidence: [IAM](https://arxiv.org/abs/2604.25164) generates body shape with motion: FID 13.21 -> 7.40, but R@1 .701 -> .659 (Table 1) [full text, parts]. **Better distribution, worse text match.** [SICAGE](https://arxiv.org/abs/2606.30001) seeks speaker-independent gestures [abstract only].
- May fail: speech has thousands of speakers; PHOENIX has 9 signers and CSL-Daily 10, so a signer code can memorise people. Gradient reversal can also delete dialect variants that are real content.
- Test: a linear probe for the signer on the content part, and a sign probe on the signer part, with one signer held out.

---

## 4. Design consequences

1. **Separate four cases in the reliability field**: absent, jittery, wrong but steady, and reliable. One scalar cannot say which treatment applies.
2. **Never store an interpolated hand without a flag.** Conditional means shrink spread (3.5).
3. **Calibrate reliability first**, against a second view or mocap. Without this, shuffled labels may work equally well.
4. **Keep a hidden-by-contact label.** Low confidence during contact must not become "contact is unreliable, so leave it out".
5. **Report both** the usual DTW and scores on reliable frames only, plus a reader with positive and negative controls (reference, another signer, still pose, wrong sentence).
6. **Do not promise a content gain on CSL** from better handling of targets. The evidence in 2.1 points to tokenizer and generator.

---

## 5. Search log and limits

**arXiv API** (abstract fields, to 27 Dec 2026; number of hits)
- "sign language", 1 Sep - 31 Dec 2026 (77); sign production or generation, May - Aug 2026 (35)
- sign production + confidence, noisy, occlusion or missing, 2024-26 (21); sign language + signer identity or style (12)
- "sign language" + diffusion or flow + mask, per-part, asynchronous or noise level (3: none uses reliability)
- "Ambient Diffusion", corrupted data + diffusion; corrupted + flow matching (24); low-quality or suboptimal data + flow + motion or robot (7)
- per-token or asynchronous noise, diffusion forcing + motion, pose or gesture (31); noise level + joint or body part + human motion (2)
- confidence, reliability or visibility + motion generation (11, none relevant); noisy or low-quality motion + diffusion (about 46); imperfect or noisy mocap + generative (9)
- video-estimated + motion generation (14); quality label or guidance + text-to-motion (3); hand motion + confidence weighting or visibility mask (3)
- heteroscedastic + diffusion or flow (26); missing data + flow, score or diffusion, 2025-26 (40); posterior samples or multiple imputation + motion diffusion (7, none on human motion)
- speaker or style-content separation + gesture or human motion (11)

**Web search:** pose confidence weighted loss in sign diffusion or flow; Ambient Omni theorem; December 2026 3D sign production.

**Local texts:** 53 sign papers under `/home/haipd/SLP/outputs/literature/A`, searched for confidence, unreliable, visible, missing and signer terms.

**Sign papers from Sept - Dec 2026 missing in the earlier notes**

| Paper | Use here |
|---|---|
| 2612.41070, audit of SLP evaluation | Section 2.1; the most useful new paper |
| 2606.01643 v3 (24 Dec) | How2Sign regression output has .34 of the real spread, a diffusion model 1.79; changing the paired reference moves the distance by under 5% [full text, parts] |
| 2609.14122 SignMimic | Section 1.1 |
| 2611.18189 SemRAG | Sentence-level retrieval in 2D; no confidence or signer input found [full text, parts] |
| 2609.12885 | Noise-robust losses help isolated recognition (36.2 -> 46.2% at 20% label noise), nearly vanish in the full continuous system (Table 3). Recognition, not production [full text, parts] |
| 2612.29860 | Face under hand occlusion; reconstruction only [abstract only] |
| 2611.39377, 2609.08496, 2610.24926 | Video generation or rendering; not analysed [abstract only] |
| 2612.41394 | Sign spotting in news; possible source of repeated signs [abstract only] |

**Limits**
- Section 1.2's t_min values are worst-case calculations, not measurements on pose data.
- The audit's BT depends on one reader and an adapter; it is a preprint of 24 December 2026.
- The robot papers use few trials (often 10 per task). Image results use synthetic corruption.
- Rows marked [repo] were not re-measured. Tables for SOKE, SEEL, LaCRoS, BLANC, SIGNTOK, SRVQ and MySign come from earlier full-text reading in this repository.
- Not read: code of HybridSign, StableMotion, GenLCA or Ambient Omni; music and image work on quality tags beyond the two cited; non-arXiv sign venues.
