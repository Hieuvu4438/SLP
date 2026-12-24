# E. Getting the signed content right: planning, pseudo-gloss, alignment, retrieval, rewards

Literature notes for the choice of a text -> 3D sign motion architecture (SMPL-X; PHOENIX-2014T, CSL-Daily, How2Sign). Written 2026-12-23.

**Reading conventions**
- "Read" means the paper's own text (PDF extracted with PyMuPDF). "Abstract only" and "snippet only" are marked. Numbers carry their table or section.
- B1/B4 = BLEU-1/BLEU-4, R = ROUGE-L, WER = word (gloss) error rate, BT = back-translation (a sign-to-text or sign-to-gloss model scores the generated motion).
- **Every paper trains its own BT model. BT numbers are comparable only inside one table.** Where a table contains a ground-truth (GT) row I give it, because the distance to GT is the only portable quantity.
- G2P = gloss to pose (GT gloss given), T2P = text to pose, T2G2P = text to predicted gloss to pose.
- Local copies: `/home/haipd/SLP/outputs/literature/E/<paper_id>/paper.{pdf,txt}` (git-ignored).

---

## 1. Evidence, one entry per paper

### 1A. Text-to-gloss translation (T2G)

**Zhu et al., ACL 2023, "Neural Machine Translation Methods for Translating Text to Sign Language Glosses"** — https://aclanthology.org/2023.acl-long.700 — read in full.
- Table 1, PHOENIX-2014T test (BLEU / chrF / TER): small Transformer 20.14 / 52.04 / 56.12; + back-translated monolingual data 21.04; copied monolingual data 24.15; fine-tuned OPUS-MT 24.67; warm-start 24.89; multilingual training 24.30-24.97; **multilingual + back-translation 26.32 / 56.70 / 51.15 (dev 28.41)**. This is the best published PHOENIX *test* BLEU I found.
- Tricks that matter: lemmatised and normalised source text, gloss target lower-cased, transfer from spoken-language MT, large monolingual text. SacreBLEU without internal tokenisation.
- Low-resource corpora: DGS Corpus 3.13 -> 5.78; NCSLGR (ASL, about 1.5k training pairs) 10.50 -> 12.35. So with ~1.5k ASL pairs supervised T2G stays poor.
- Table 3, one signer, 0-6 scale: PHOENIX 3.85 -> 4.44 with the better system.
- Table 4 collects prior PHOENIX test B4: 10.42, 13.13, 15.26, 16.43, 18.89, 19.10, 20.08, 20.57, 23.19. WER is not reported.
- Code: https://github.com/DFKI-SignLanguage/text-to-gloss-sign-language-translation

**Spoken2Sign (Zuo et al., ECCV 2024)** — https://arxiv.org/abs/2401.04730 (v2) — read in full; T2G part here, production part in 1C.
- §3.3: fine-tuned mBART, **B4 29.27 (PHOENIX) and 31.88 (CSL-Daily), both on dev**. No test score and no WER. Appendix A: 80 epochs, lr 1e-5, dropout 0.3, label smoothing 0.2. Code, models and sign dictionaries released (https://github.com/FangyunWei/SLRT).
- This checkpoint is the T2G used by SIGNER. A second released mBART pair, with test WER, is in the SignSparK-Retrieval entry below.

**Li et al., AAAI 2022, "Transcribing Natural Languages for the Deaf via Neural Editing Programs"** — https://arxiv.org/abs/2112.09600 — read in full.
- Table 2 (PER / R / B3 / B4). PHOENIX: Transformer 56.51 / 47.07 / 22.44 / 16.01; edit programs 55.24 / 49.66 / 24.93 / 18.07; + peer-critic RL 55.56 / 49.91 / 25.51 / 18.89.
- **CSL-Daily: baseline 48.29 / 50.31 / 25.91 / 17.97; edit programs 47.16 / 52.31 / 28.82 / 20.56; + RL 48.30 / 52.78 / 29.70 / 21.30.** Position-independent error rate, not WER; the only CSL-Daily T2G *WER* I found is in the SignSparK-Retrieval repository (below).
- RL on BLEU raises BLEU but makes PER worse, i.e. the reward buys n-gram order, not gloss content.

**Kermani et al., WSLP 2025** — https://aclanthology.org/2025.wslp-main.11 — read in full.
- Table 3, PHOENIX (B1 / B4 / R / WER): from scratch 33.47 / 6.98 / 36.72 / 82.46; T5 60.30 / 8.49 / 49.18 / 66.90; Flan-T5 47.50 / 10.00 / 45.20 / 69.30; mBART-50 50.10 / 12.10 / 44.32 / 64.10; **Llama-3-8B 58.43 / 16.81 / 51.25 / WER 61.45**. Below Zhu et al. in BLEU, but one of the few papers printing WER.

**Walsh et al., SLTAT 2022, "Changing the Representation"** — https://arxiv.org/abs/2210.06312 — read in full.
- Table 4 PHOENIX T2G: dev B4 25.09 / B1 60.04 / R 58.82; **test 23.19 / 58.74 / 56.55** (baseline 20.95). BPE on the gloss side gives the largest gain. mDGS T2G B4 10.4.
- Predicting HamNoSys (phonetic notation) instead of gloss: adding handshape supervision gives +0.85.

**S3LG, "Semi-Supervised Spoken Language Glossification", ACL 2024** — https://arxiv.org/abs/2406.08173 — experiments read in full. *Best CSL-Daily test score in a paper; the released mBART below is higher.*
- Self-training: monolingual sentences (567k German, 212k Chinese) get pseudo-gloss from the current model *and* from a rule-based copy, both tagged; consistency regularisation under dropout; pre-train on synthetic + gold, fine-tune on gold; 4 iterations. One RTX 3090, about 40 h.
- Table 1, PHOENIX dev / test: B4 28.24 / **25.70**, B1 62.36 / 60.67, R 61.60 / 59.62 (baseline test 20.22 / 57.36 / 55.28).
- **Table 2, CSL-Daily dev / test: B4 27.95 / 27.74, B1 65.88 / 65.88, R 61.52 / 61.75** (baseline test 13.92 / 53.23 / 50.75; Li et al. 21.30). Monolingual data doubles BLEU-4 on CSL-Daily; the corpus has only 6,598 unique training sentences.
- Table 3 (PHOENIX dev B4): baseline 22.29, + self-training 22.97, + consistency 25.25, + rule-based synthetic 27.12, + tags and augmentation 28.24. Table 9: BERT encoder alone 23.62, with S3LG 28.48. Table 7: with 1% / 5% / 25% of the gold pairs B4 is 4.69 / 12.03 / 22.33.
- **Table 10, accuracy on rare glosses (seen at most 3 / 6 / 8 / 10 / 15 times): baseline 2.4 / 1.8 / 1.4 / 2.2 / 8.5%; best 2.4 / 3.5 / 4.3 / 6.7 / 15.4%.** T2G does not solve rare signs; copying or retrieval must.
- WER is not reported.

**SignBT, CVPR 2021 (the CSL-Daily paper)** — https://arxiv.org/abs/2105.12397 — T2G parts read. Table 11: its T2G networks for back-translation reach B4 3.05 / 7.02 / 11.63 (low / medium / high) on CSL-Daily. Table 2: 18,401 training clips but only 6,598 unique sentences; 2,000 glosses, no gloss of dev/test is unseen in training.

**Zhang et al., CHI 2025, "Towards AI-driven Sign Language Generation with Non-manual Markers"** — https://arxiv.org/abs/2502.05661 — read (method, evaluation, appendix B). *Best evidence for English -> ASL gloss with an LLM, and a Deaf user study of a planned + stitched system.*
- Data: ASLLRP, about 1,840 human-glossed ASL sentences. Table 1, GPT-4o few-shot (B1 / B4 / R / TER): raw data, 600 examples .358 / .158 / .591 / .644; cleaned gloss inventory, 1,474 examples .513 / .243 / .645 / .548; **+ output restricted to the sign dictionary .556 / .276 / .664 / .526**. Grammar rules in the prompt do not help. Appendix Table 7: 50 retrieved examples reach the same .279. Table 5: fine-tuned GPT-3.5 .161.
- So about 1.5k human pairs + LLM gives roughly 55% unigram precision on *ASLLRP's short, simple sentences*. How2Sign sentences are longer and open-domain; expect less.
- **Study with 30 DHH signers.** "Easy or very easy to understand": real motion re-rendered by the same video model 60.0%; stitched dictionary signs from *human* gloss 21.1%. *The loss is in motion, not in the plan.* Meaning rated at least acceptable in 53.8% of the videos with LLM gloss; **LLM gloss was rated significantly better in meaning than the human gloss annotation** (z = 2.73 on ratings, z = 3.20 on participants' own translations); raw video is better than all. Adding eyebrow non-manuals raised acceptance but not significantly (z = 0.907, p = .364).

**Other T2G numbers** (each read in the paper named)
- Progressive Transformers, ECCV 2020 (https://arxiv.org/abs/2004.14874) Table 1: test B4 19.10 / B1 55.18 / R 54.55.
- FS-Net, CVPR 2022, Table 1: PHOENIX dev 21.93 / test 20.08 (R 56.63); mDGS 3.08.
- Select and Reorder, LREC-COLING 2024 (https://arxiv.org/abs/2404.11532) Table 6: PHOENIX test B1 60.13 / B4 15.60 / R 53.78; selection alone already gives B1 60.13 / B4 14.49. Table 3: **the exact GT gloss set put in spoken-language order scores only B4 37.43 dev / 34.07 test**, so B4 of 26-29 is far closer to the practical ceiling than it looks, and a bag of glosses is not a complete plan. Text-gloss lexical overlap 33% on PHOENIX.
- Sign Stitching, BMVC 2024 (https://arxiv.org/abs/2405.07663) Table 1: PHOENIX test B1 55.48 / B4 18.11 / R 53.83; mDGS B4 2.36; BSLCPT 1.67.
- Bangla T2G (https://arxiv.org/abs/2504.02293 v4): GPT-5.4 few-shot BLEU 39.26 but 68% human acceptance; Qwen-3 8B 30.82 but 72%; mBART 34.81, 65% (159 sentences). BLEU and human ranking disagree. Synthetic data about +1.4 BLEU.

**PGG-SLT (Guo, Li, Cohn)** — see 1E: LLM few-shot T2G on PHOENIX, WER 60.9-67.1, B4 10.5-17.2, B1 43-56 with 0-700 example pairs.

**SignSparK-Retrieval repository** (released 1 Oct 2026) — https://github.com/JianHe0628/SignSparK_Retrieval — README and configs read. *The only released T2G models with WER on both corpora.*
- mBART-large-cc25 with trimmed vocabulary, fine-tuned 80 epochs, label smoothing 0.2, beam 4. Gloss sacreBLEU-4 / WER: **PHOENIX dev 24.53 / 55.02, test 21.01 / 58.92; CSL-Daily dev 30.05 / 49.18, test 29.48 / 49.49**. 29.48 is the highest CSL-Daily test B4 I found.
- Unknown gloss: normalise, then fuzzy string match, then nearest neighbour by a text-embedding model, then drop. Code Apache-2.0; models, annotations and predictions non-commercial research only.

**Our own check of the ceiling (not from a paper; training and dev annotations only, CPU, 23 Dec 2026).** How well do two *human* glossings of the same sentence agree?
- **PHOENIX-2014T, sentences that occur more than once: human vs human WER 55% (95% interval 44-68), unigram recall 66% (58-73), B1 64, B4 31** (47 texts, train + dev). For the 19 texts of at least 8 words: WER 49% (35-64), recall 70%, B4 39. Few texts, mostly greetings and date announcements, so this is an indication, not a measurement of the whole corpus.
- So the released model (dev WER 55.0, B4 24.5) is already about as close to the reference as a second interpreter. **On PHOENIX, WER far below 50% should not be expected from any T2G model, and a lower WER would mean imitating one interpreter, not better content.** Our linear text -> gloss-set model (68.8% recall) is also at that level.
- **CSL-Daily is different: the same sentence has the same gloss string in 99.8% of cases** (6,533 repeated sentences), because the gloss was assigned to the sentence. There is no annotation ceiling there; WER 49.5% is a real model error and can improve.

**Our own check: what the released T2G model gets right and wrong** (its published dev outputs, `predictions/<corpus>/dev_pres.txt` on https://huggingface.co/LionelLow/SignSparK_Retrieval, scored by us against the dev gloss; hyphens and `IX` normalised on PHOENIX)

| dev | CSL-Daily (1,077) | PHOENIX-2014T (519) | two human glossings, PHOENIX (47 texts) |
|---|---|---|---|
| WER (PHOENIX without normalising the notation: 52.2; the retrained released model: 49.2 / 55.0) | 49.4 | 50.8 | 55.2 |
| error rate when order is forgiven (PER) | 36.0 | 41.9 | - |
| unigram recall / precision | 70.0 / 72.4 | 65.3 / 68.0 | 65.6 |
| recall, glosses seen < 20 / 20-99 / >= 100 times in training | 55.0 / 71.6 / 70.9 | 27.7 / 48.7 / 70.2 | - |
| missed glosses that stand in the sentence | **34.1%** | 18.7% | - |
| recall if the sentence's own gloss-vocabulary words are added | **78.3** (1.41x as many tokens) | 71.0 (1.64x) | - |

- *PHOENIX: the model agrees with the reference as well as a second human does. CSL-Daily: about a quarter of the WER is order, the rest is wrong or missing signs, and a third of the missing ones could simply be copied from the sentence.*
- Typical CSL-Daily confusions are pronouns and near-synonyms (this / he, I / we, student / classmate, see / know, what / time); most missed are the function-like signs this, he, I, good, you, is. PHOENIX: pointing signs, "region", rain / shower, wind / blow, snow / to snow.
- The recall of our linear text -> gloss-set model (69.5 / 68.8, true count given) is at the same level. **mBART adds order and a usable string, not more content.**

**Our own check: how much of the true gloss is already written in the sentence?** (validation annotations only, 23 Dec 2026)

| | CSL-Daily (797 sentences) | PHOENIX-2014T (519) |
|---|---|---|
| true glosses that literally occur in the sentence (German: same stem) | 69.2% | 49.9%, and 11.9% more as part of a compound |
| word pairs in a different order, among those | 11.8% | 7.3% |
| validation glosses never seen in training | 0% | not counted |

- So the words of the sentence already carry 60-70% of the gloss content, about what our linear model recovers. *A T2G model adds mainly the right sign vocabulary (a key for the dictionary), the choice among synonyms, and the order; it does not add much content.*

**MSLG-SPA 2026 shared task, paper 16** — https://ceur-ws.org/Vol-4273/MSLG-SPA2026_paper16.pdf — read in full. *The only T2G paper found that tries reranking.* Spanish -> Mexican Sign Language gloss, small corpus. mBART + LoRA is best among the pretrained models (chrF 40.6; NLLB and mT5 with adapters collapse to ~1); reranking 6 beam candidates by hand-made rules "improved some cases" and "occasionally introduced instability", with no before/after number; back-translated data gave little and sometimes hurt. **No evidence that voting or reranking raises T2G.**

**Numbers that look like records but are not comparable**
- AuralLLM (https://arxiv.org/abs/2501.00765) "BLEU-4 50.41": dev set of its own CNText2Sign data, not CSL-Daily or PHOENIX (Table 2).
- Stable Signer (https://arxiv.org/abs/2512.04048) "T2G B4 30.74": measured on its "prompts", and its Table 4 puts an ASLLRP result beside PHOENIX results.
- Kazakh-Russian pilot (LREC 2026, http://www.lrec-conf.org/proceedings/lrec2026/pdf/2026.lrec2026-1.781.pdf): four zero-shot LLMs, WER .54-1.71 over three small sentence sets (250 sentences in all).

### 1B. Systems that generate motion from gloss, and what the gloss costs

**SIGNER / GLOS** — https://arxiv.org/abs/2506.07460 (v2, 26 Jun 2026) + supplement https://taeryunglee.github.io/projects/signer/asset/SIGNER_ECCV2026_suppl.pdf — both read in full. *The most decision-relevant paper of this branch.*
- Text -> mBART T2G (the Spoken2Sign checkpoint) -> gloss embedding + MLP duration -> repeat to frame rate -> discrete diffusion with a local temporal condition (AdaLN + Conv1D, kernel 3). SMPL-X. The paper does not explain how the duration labels are obtained.
- **Table 1, same gloss content, only the conditioning changes (CSL-Daily; WER / B4):** gloss through cross-attention 84.90 / 5.81; time-aligned AdaLN + FC 72.52 / 7.85; time-aligned local fusion 55.05 / 15.60. DTW-JPE all .832 -> .807 -> .788. *Aligning the plan to time is worth 30 WER points; merely having gloss is worth little.*
- **Table 3a, choice of T2G (CSL; WER / B4):** GT gloss 54.70 / 15.69; Spoken2Sign mBART 55.05 / 15.60; mT5 58.70 / 14.87; M2M 67.63 / 14.79; mBART 70.48 / 14.78. A weak T2G costs up to 15.8 WER points while B4 moves by less than 1 (but see the correction below on what this WER means).
- **Table 3b, duration (CSL; hand DTW / WER / B4):** predicted 1.189 / 55.05 / 15.60; GT duration .448 / 57.76 / 14.44; +4 frames 56.60 / 15.18; -4 frames 59.25 / 14.47; random +-4 60.74 / 14.06. GT duration cuts hand DTW by 62% and does not improve recognisability.
- Table 4, CSL (DTW all / WER / B4): SOKE .849 / 85.69 / 4.09; G2P-DDM .825 / 74.28 / 6.44; NAT-EA 1.147 / 67.80 / 7.87; **SIGNER .788 / 55.05 / 15.60**. PHOENIX: SOKE .733 / 87.74 / 5.52; NAT-EA 1.043 / 75.65 / 8.79; **SIGNER .729 / 67.16 / 11.46**. NAT-EA has the second-best WER and one of the worst DTWs: the two metrics do not rank alike.
- Code: the project page says "Code (Soon)" with a placeholder link (23 Dec 2026).
- Supplement Table S1, GT WER / B4 with the same evaluator: CSL 37.86 / 22.44; PHOENIX 39.32 / 20.73. With a skeleton evaluator GT is 43.65 / 17.08 and 54.55 / 10.69, SIGNER 60.17 / 11.78 and 72.54 / 8.76, SOKE 80.94 / 4.17 and 82.86 / 6.81: same ranking under a second evaluator.
- Supplement Table S2, 23 participants (signing background not stated), semantic / naturalness on 0-5: MoMask 2.55 / 2.99; NAT-EA 3.39 / 3.57; Spoken2Sign (retrieval) 3.66 / 2.80; SIGNER 4.69 / 4.77.
- **Correction (23 Dec 2026), Table 3a does not measure what an earlier version of these notes said ("predicting the gloss costs only 0.35 WER points").** The paper and supplement never state which gloss the WER is counted against, nor the accuracy of the T2G models. A comparable T2G has 49% WER on CSL-Daily (1A). If motion made from such a gloss were scored against the *true* gloss, a WER near 76% would be expected at this renderer quality (our simulation on the dev glosses: 51% with true gloss in, 76% with predicted gloss in, 52% if scored against the gloss that was fed in). The reported 55.05 therefore looks like a score against the fed-in gloss. **So SIGNER's WER is mainly a renderer score, and its WER lead over text-only SOKE may be inflated.**
- What remains safe: rows that share the same gloss (Table 1: time alignment 84.90 -> 55.05) and BLEU-4, whose reference is the spoken sentence. *In B4 on CSL:* GT motion 22.44; true gloss in 15.69; predicted gloss in 15.60 / 14.87 / 14.79 / 14.78 depending on the T2G; text-only SOKE 4.09. **The T2G costs 0.1-0.9 B4, gloss-to-motion costs 6.8.**

**GARD** — https://arxiv.org/abs/2606.21234 (v1, 19 Jun 2026) — read in full.
- Gloss-by-gloss autoregressive diffusion on SMPL-X from a gloss sequence; TwoStream CSLR provides the segmentation; per-gloss length predictor. T2G is neither described nor evaluated.
- Table 1, PHOENIX B4 / R 13.16 / 37.47 vs retrained SOKE (text input) 11.84; DTW-PA body/hand 5.03 / 1.21 vs 4.72 / 1.39. CSL 12.73 / 36.76 vs 11.21; DTW-PA 6.98 / 1.56 vs 6.32 / 1.83. *Gloss-wise generation is better on hands and worse on body DTW.*
- Table 2 (WER / B4): current gloss only 76.24 / 8.83; + previous motion 75.49 / 9.34; + previous gloss 73.88 / 9.87; both 72.71 / 10.63. Table 3: + full-sequence harmoniser 65.38 / 13.11. Context across signs is worth 11 WER points.
- No GT row for BT, no human study.

**G2P-DDM** — https://arxiv.org/abs/2208.09141 (AAAI 2024) — read in full.
- Table 1, PHOENIX test, GT gloss input (WER / B1 / B4 / DTW-MJE): PT 94.65 / 11.45 / 4.04 / .191; NAT-AT 88.15 / 14.26 / 5.53 / .177; NAT-EA (explicit aligner) 82.01 / 15.12 / 6.66 / .146; G2P-AR 85.27 / 14.26 / 5.94 / .172; G2P-DDM 77.26 / 16.11 / 7.50 / .116; GT 55.93 / 24.12 / 10.58 / 0. NAT-AT -> NAT-EA isolates explicit alignment: -6.1 WER.

**Progressive Transformers** — https://arxiv.org/abs/2004.14874 — read in full. Table 3, PHOENIX test: **T2P B4 10.51 / B1 31.36 vs T2G2P 9.68 / 29.74** (dev 11.82 vs 11.43). A hard predicted gloss string was slightly worse than direct text with a weak generator and a weak T2G.

**Mixed SIGNals (MoMP), ICCV 2021** — https://arxiv.org/abs/2107.11317 — read in full.
- Table 3, *soft plan*: a joint gloss-translation loss on the encoder states of a text-to-pose model, test B4 / R as its weight grows: 0 -> 12.16 / 35.53; 1 -> 13.18 / 36.84; **2 -> 13.30 / 36.77**; 5 -> 13.12; 10 -> 12.83. So +1.1 B4 for auxiliary gloss supervision.
- Table 4 vs 5: GT gloss as the input gives 12.67, text with the joint loss gives 13.30. *The soft plan from text is at least as good as the perfect gloss string.*
- 24 raters (13% signers): 49% vs 33% preferred over the mixture-density baseline.

**Focal-General Diffusion Model with Semantic Consistent Guidance, CVPR 2026** and **GEN-OBT, ACM MM 2022** — gloss-conditioned with a recogniser loss; see 1G.

**Orlando** — https://arxiv.org/abs/2612.31740 (18 Dec 2026) — main text and Appendix A read.
- Video diffusion transformer conditioned on a *timed gloss sequence* written into the caption ("Between frames 30 and 60 ... performs the gloss 'book'"); BSL + ASL, 1,000 gloss groups per language covering 3,148 BSL and 2,702 ASL dictionary glosses.
- Training labels are automatic dictionary spottings (SignMatch, BMVC 2026) on BOBSL, YouTube-SL and YouTube-ASL: 486k sign annotations of which 168k ASL. The authors say they will release these annotations. **This is the closest existing recipe for a corpus without gloss.**
- Table 1, English BLEU-4 from *predicted* timed gloss sequences: BOBSL GT 5.40, SignSparK 0.51, Orlando 2.42; **How2Sign GT 3.52, SignSparK with real keyframes from the dictionary/spottings 1.18, Orlando 1.81**.
- Table 2, isolated sign top-1 (chance 0.1%): BSL SignSparK (first/middle/last pose of a real instance) 32.9, Orlando 65.4; ASL 41.3 vs 57.8 by SignMatch; by the independent pose model SignCLIP only 25.9 / 34.6 (BSL) and 14.5 / 20.0 (ASL). SignMatch also chose the training labels, so its absolute numbers flatter Orlando.
- Table A1, text-to-gloss on 4,258 human-annotated BSL pairs: gloss-group F1 29.1% for English content words, 32.6% for a LoRA-tuned Gemma 4, 32.8% for Gemma 4 with 20 retrieved examples; meaning judged by another LLM 4.06 / 3.82 / 4.18 vs 3.36 for the human gloss. *Copying the content words of the sentence is within 4 F1 points of the best LLM.* BLEU-4 is about 2 for every system.
- Appendix A.3: 77.6% of planned gloss words map to a vocabulary group, 12.1% are shown through a real clip, 10.3% are dropped (about half are names).
- **Appendix A.4: the median duration of each gloss predicts a sign's slot barely better than one constant (MAE 0.253 s vs 0.258 s).**
- Appendix A.5: for ASL no human text-gloss pairs exist, so the plan is zero-shot.

### 1C. Real sign segments: stitching, retrieval, sparse keyframes

**Spoken2Sign** — https://arxiv.org/abs/2401.04730 — read in full.
- Dictionary cut from the training set by CTC forced alignment of TwoStream-SLR; the instance is chosen by an isolated-sign recogniser's confidence; an MLP predicts co-articulation length (Table 5 L1 1.04 frames vs 1.83 for a constant).
- Table 1, PHOENIX test B4 / R: 25.46 / 49.68 vs SignDiff 22.15, FS-Net 21.10, PT 10.51. Table 6: random instance 23.81; no connector 20.82; 2D connector 22.03. CSL-Daily 21.44 / 49.80.
- *Caveat:* 24.16 and 25.46 also appear as the score of the SMPL-X fitting itself (Tables 2 and 8), and the BT model is trained on re-projected keypoints. I could not establish that 25.46 is a clean text-to-sign score.
- User study: 4 Deaf Chinese signers, naturalness 3.58 / 3.78, smoothness 4.04 / 4.14, similarity 3.94 / 3.78, compared only with SMPLify-X fits.

**Sign Stitching** — https://arxiv.org/abs/2405.07663 — read in full.
- Table 4, PHOENIX test (DTW-MJE / B1 / B4 / R): GT 0 / 32.41 / 11.32 / 32.96; gloss-input baselines PT .197 / 6.27 / 1.59; NAT-EA .146 / 15.12 / 6.66; PoseVQ-DDM .116 / 16.11 / 7.50; **stitched continuous signs with GT gloss .587 / 23.58 / 5.95 / 24.84; with predicted gloss .572 / 25.14 / 6.67 / 26.49**; stitched isolated dictionary signs .594 / 22.78 / 3.12 (predicted gloss) and .593 / 21.47 / 2.49 (GT gloss).
- Tables 2-3: BSLCPT stitching DTW .575 / B1 16.99 vs PT .267 / 4.96 (GT B1 17.3); mDGS .637 / 18.64 vs .2245 / 7.18 (GT 20.87). *Stitching: near-GT unigram content, 3-5 times worse DTW.*
- 87.5% of raters prefer it to PT (17% native Deaf, 34% L2 signers).

**SignRR** — https://arxiv.org/abs/2608.28568 (v3, 26 Oct 2026; input is GT gloss) — read in full.
- Dictionary cut by CorrNet+ constrained by the GT gloss: 9,311 segments on PHOENIX, 32,500 on CSL-Daily; 22 unseen gloss types in the PHOENIX test set, 0 in CSL. Retrieve, concatenate, then repair with a deterministic residual autoencoder per body part (not a diffusion model; corrected 23 Dec 2026).
- Table 2, PHOENIX test (WER / B1 / B4 / R / MPJPE): GT 63.61 / 31.30 / 13.43 / 31.03; Sign-IDD 85.98 / 25.34 / 9.81 / 24.91 / 50.19; G2P-DDM 83.92 / 27.04 / 10.78 / 27.56 / 54.28; **SignRR 80.98 / 28.78 / 10.96 / 28.15 / 53.70**.
- Table 5: retrieval alone 81.50 / 23.94 / 9.13 / MPJPE 69.99 (random instance); + refinement 81.11 / 28.23 / 10.76 / 53.74. Refinement repairs MPJPE and B1; WER is already there after retrieval.
- **Table 6: replacing the real retrieved signs by synthetic ones with gloss cross-attention 90.02 / 25.06 / 8.72 / MPJPE 49.96; synthetic without gloss 99.04 / 10.39 / 1.01.** Real exemplars are worth 9 WER points over generating from gloss, and lose 3.7 MPJPE.
- Table 4: GT length improves MPJPE 53.70 -> 47.61 and lowers B4 10.96 -> 10.28. Appendix Table 1: boundary jitter of 4 / 8 / 16 frames costs 0.0-0.4 B4; *uniform segmentation with no recogniser at all still gives 81.40 / 27.26 / 10.58* against 80.98 / 28.78 / 10.96.
- Table 3, CSL (B1 / B4 / MPJPE): GT 23.12 / 5.06; SignRR 15.45 / 1.57 / 115.40; Sign-IDD 11.98 / 0 / 147.51; Miao et al. 11.53 / .20 / 99.70. Even with GT gloss and real signs, CSL reaches only 31% of the GT BLEU-4.
- No human study.

**SignSparK** — https://arxiv.org/abs/2603.10446 (v4, ECCV 2026) — read in full.
- Conditional flow matching between sparse keyframes; keyframes come from a segmenter during training and from a sign dictionary at inference.
- Table 3 (DTW: PA-body / PA-hand / JPE-body / JPE-hand), without keyframes -> with 3 keyframes per *retrieved* sign from predicted gloss at a fixed 8-frame spacing: **CSL 7.26 / 2.00 / 6.27 / 10.63 -> 4.87 / 1.37 / 4.89 / 6.56; PHOENIX 5.24 / 1.52 / 4.40 / 7.10 -> 3.68 / 1.18 / 3.51 / 4.82**. How2Sign without keyframes 7.26 / 2.72 / 6.30 / 11.43 and *no retrieval row, because there is no gloss*. SOKE without -> with its dictionary: PHOENIX 6.16 / 1.85 -> 4.77 / 1.38; CSL 7.58 / 2.17 -> 6.24 / 1.71; How2Sign 7.91 / 3.10 -> 6.82 / 2.35.
- *A plan with real exemplars used as a constraint lowers DTW; concatenation (Sign Stitching) raises it.*
- Table 4, keyframes taken from the GT test clip, BT vs GT: How2Sign 2.99 / 3.37, CSL 5.85 / 6.83, PHOENIX 11.70 / 14.77. No BT is reported for text-to-pose, and T2G is not evaluated. Orlando (above) later measured retrieved keyframes on How2Sign: 1.18 against GT 3.52.
- Table 1, segmentation: see 1D.

**FS-Net (Saunders et al., "Signing at Scale", CVPR 2022)** — https://openaccess.thecvf.com/content/CVPR2022/html/Saunders_Signing_at_Scale_Learning_to_Co-Articulate_Signs_for_Large-Scale_Photo-Realistic_CVPR_2022_paper.html — read in full.
- Table 2, G2P test B4 / R: PT 10.43; adversarial 12.16; MoMP 12.67; **linear interpolation of dictionary signs 16.27 / 36.95; FS-Net (learned frame selection on dictionary signs) 18.78 / 40.60**. Table 3, T2P: dev 16.92 / test 21.10.
- *Caveat:* the BT model is trained on FS-Net outputs and there is no GT row.
- Human study (10 fluent signers, 20% deaf): 95% found FS-Net more comprehensible than MoMP; 4.8 of 5 signs recognised from a list of 10.

**SLRTP2025 challenge** — https://arxiv.org/abs/2508.06951 — read in full.
- 33 participants, 231 submissions. Winner (USTC-MoE): XLM-R T2G + dictionary segmented by TwoStream CSLR + concatenation. T2G accuracy is not reported.
- Table 2, PHOENIX test (B1 / B4 / R / WER against text / DTW / total-distance ratio): GT 34.40 / 12.78 / 35.20 / 85.77 / 0 / 1.0; **USTC 34.85 / 12.06 / 36.59 / 93.49 / .0448 / 1.631**; Hacettepe (gloss-free) 30.44 / 9.59 / 30.64 / 88.88 / .0423 / .798; hfut (diffusion) 16.96 / 2.05 / 19.77 / 147.85 / .0403 / 2.512; PT 22.17 / 5.43 / 21.98 / 101.45 / .0418 / .257.
- Table 3, hidden test of 500 newer sentences: GT 37.94 / 5.90; USTC 31.40 / 5.86 / DTW .0574; hfut 30.54 / 5.66 / .0492; Hacettepe 27.51 / 2.91 / .0531; PT 18.33 / .78 / .0467.
- §7: DTW-MJE favours less articulated or longer sequences. *The winning retrieval system has a worse DTW than the weakest baseline.*

**SignSparK-Retrieval repository, motion side** — README, issues #5 and #7 of https://github.com/JianHe0628/SignSparK read.
- With the *released* weights (DTW: PA-body / PA-hand / JPE-body / JPE-hand): CSL retrieval from the training split 6.77 / 1.22 / 6.09 / 6.24; upper bound that takes signs from the test clip itself 4.39 / .84 / 3.76 / 4.34. PHOENIX 5.52 / 1.08 / 4.87 / 5.14 and 3.37 / .72 / 2.94 / 3.38 (that checkpoint was not trained on PHOENIX). Three keyframes per sign or the whole sign: same result.
- **These differ from the paper (CSL body 4.87).** Without keyframes the released model gives CSL PA body 9.07 / hand 1.86, so retrieval lowers body 9.07 -> 6.77 and hand 1.86 -> 1.22. The author states that the text-only mode "predicts near-average poses" and that DTW is an accumulated, unnormalised cost.
- The `train` mode picks the clip of the *test sentence's own signer* when one exists: it uses test-side signer identity. A fair comparison must give every system the signer or none.

**SOKE** — https://arxiv.org/abs/2411.17799 — retrieval section, tables and user study read.
- Matches lemmatised *text words* (no gloss) to a word-level dictionary; the motion tokens of the signs are added to the prompt. Table 2, DTW-PA averaged over parts, without -> with: **How2Sign 4.17 -> 3.34 (-19.9%), CSL 3.37 -> 2.72, PHOENIX 2.80 -> 2.13**. No BT for this ablation. Five ASL and four CSL professional signers rated SOKE above S-MotionGPT and below GT (figure only).

**SignaVox** — https://arxiv.org/abs/2605.14705 — dataset, stitching and gloss parts read.
- SIGNAVOX-W: isolated ASL signs from four web dictionaries + MS-ASL + WLASL as SMPL-X/MANO/FLAME, 42K gloss labels, 79 h, core span of each sign marked. The authors "will release" the 3D annotation under CC BY-NC-SA; not verified.
- Text -> ASL gloss by an LLM with retrieved examples (Table 5): B4 10.79 / sacreBLEU 17.06 against 9.37 / 15.58 for plain few-shot.
- Their diffusion stitcher against hard stitching with the same durations: DTW-MPJPE .0738 vs .0745; without a sentence-level duration model .0863 and length ratio .47 (Table 4). *Total length matters; the learned transition hardly shows in DTW.*

**LLM-guided stitching for translation** — https://arxiv.org/abs/2606.11925 — abstract, Tables 5-7 and discussion read. New PHOENIX sentences are assembled from CTC-aligned real gloss clips and used to train a gloss-free translator: B4 21.38 -> 24.30 (3 seeds). Choosing clips for smooth transitions is worse than random choice (-0.93 to -1.06). Stitched real clips carry usable content.

### 1D. Segmentation, alignment and spotting

**Moryossef et al., Findings EMNLP 2023** — https://arxiv.org/abs/2310.13960 — read in full. Table 1, Public DGS Corpus test, sign level F1 / IoU / predicted-to-true count: in-out tagger - / .46 / 1.09; BIO .63 / .69 / 1.11; BIO + optical flow + hand normalisation .59 / .63 / 1.13. Table 2, zero-shot on French Sign Language, ROC-AUC .71-.76 vs .87 when trained.

**SignSparK's segmenter FAST** — https://arxiv.org/abs/2603.10446 — Table 1, Meine DGS (F1 / IoU): FAST .860 / .772; Hands-On .857 / .760; Moryossef BIO .630 / .690.

**SignRR appendix** (1C): exact boundaries hardly matter for retrieval and refinement.

**PIDiffSign** — https://arxiv.org/abs/2607.14836 (v2, 4 Nov 2026) — results sections read. GT gloss -> 3D pose, PHOENIX and CSL-Daily.
- Table 2 gathers gloss-to-pose systems scored by *one* released evaluator on the same poses (test WER / B4): GT 71.94 / 11.93; LVMCN 75.43 / 9.36; Sign-IDD 76.66 / 9.08 as published; GEN-OBT 81.78 / 8.01; GCDM 81.94 / 7.91; PT-GN 96.50 / 4.31; static mean pose 100 / 0.
- **Re-running Sign-IDD five times gives 81.87 +- 2.39 WER, 5 points worse than published.** Differences below about 3 WER points between single-run papers are not evidence.
- An exact forward-kinematics head lowers WER 93.8 -> 88.0-88.7 on a small backbone and does nothing inside Sign-IDD (81.94 vs 81.87). Bone-length penalties do nothing.
- Interventions: amplifying generated motion up to 2.25x its energy changes WER by < 0.2; damping real motion to generated energy costs 2.3 WER; **real fingers on generated wrists 86.49 -> 84.27, real arms and head under generated fingers -> 85.85; together less than a fifth of the gap.** The generator is wrong at the level of which movement happens when, not in amplitude.

**Low et al., "Sign Spotting Disambiguation using LLMs"** — https://arxiv.org/abs/2507.03703 (v4) — read in full. Internal continuous BSL data, 1,000-sign dictionary. Table 5 WER: fixed-vocabulary BOBSL I3D spotter .909; dictionary matching .512; + hand features .472. Table 6: + LLM beam search .444-.447; oracle over top 5 .348. Table 1 top-1 about .545, top-5 about .83. Annotating 90 s of How2Sign took one hour.

**CTC forced alignment, judged by a signer** — Zuo et al., EMNLP 2024, "Towards Online Continuous Sign Language Recognition and Translation", https://arxiv.org/abs/2401.05336 — sign-segmentor study read. An expert signer judged isolated signs cut from PHOENIX for 100 random glosses: **CTC forced alignment with TwoStream-SLR 93.4% correct; equal partition of the clip 14.4%** (Table 6). So sign instances for PHOENIX and CSL-Daily can be cut reliably with the gloss known. (Equal partition is still enough to *train* a retrieve-and-refine generator, see SignRR.)

**Hands-On, FG 2025** — https://arxiv.org/abs/2504.08593, code https://github.com/JianHe0628/Hands-On — read. DGS Corpus sign-level F1 / IoU .86 / .76 vs .63 / .69 for Moryossef et al. (Table II); BSL Corpus mF1B 76.2, mF1S 50.2 (Table III). HaMeR hand features carry most of it (Table I).

**Zhao et al., sign-lang@LREC 2026** — https://www.sign-lang.uni-hamburg.de/lrec/pub/26014.pdf — results read. The ASL reference point: on ASLLRP sentences 57.4% of true signs get a matching predicted segment (Table 2) and 80-83% of those are recognised (Table 3). *Derived: about 46% of signs found and named, on clean laboratory ASL.*

**CSLR2** — https://arxiv.org/abs/2405.10266 — Tables 2 and 4 read. Open-domain BSL with 8K-sign dense labels: best WER 65.5, F1@0.5 37.1; spotting that uses the subtitles 85.5-93.8 WER. Dense automatic glossing of real interpreted signing is still poor even with video.

**Momeni et al., ECCV 2022** — https://arxiv.org/abs/2208.02802 — Table 4 read. 5.47M automatic sign annotations for BOBSL (BSL). Spotting recovers 45.6% of the subtitle's content words and covers 23.4% of signing time.

**SPOT-ALIGN, Duarte et al., CVPR 2022** — https://arxiv.org/abs/2201.02495 — read. *Sign spotting on How2Sign itself.* Mouthing: 37K training annotations over 5K words; dictionary (WLASL + MSASL) spotting: 59K then 160K annotations over 1,887 signs; a test set of 2,212 manually verified sign clips. Cannot find signs outside the dictionaries. I found no download link for the annotations on its project page (https://imatge-upc.github.io/sl_retrieval/, 23 Dec 2026).

**SignMatch, BMVC 2026** — https://arxiv.org/abs/2609.01886 (v2, 2 Dec 2026), code and RGB weights https://github.com/ryanwongsa/signmatch (non-commercial) — read (main text). *The spotter behind Orlando, and the most useful released tool for timing signs in How2Sign.*
- Compares an isolated dictionary clip with windows of continuous video by visual similarity; new signs need only a dictionary clip. Trained on BSL and, by self-labelling, 957K YouTube-ASL segments.
- ASL Citizen retrieval *without training on it*: R@1 67.1, R@5 91.8 (I3D trained on it: 58.0 / 84.5; Table 5).
- **Automatic labelling of continuous BSL (BOBSL, Table 7): WER 79.6-82.5, F1@0.5 21.7-26.3**, better than all earlier spotting (85.5-93.8). Restricting candidates to subtitle words does not help (80.9 vs 81.1, RGB). *A timed plan made this way is wrong or missing for most signs; use only confident spottings.*
- Not tested on How2Sign in the paper; Orlando reports that use. Needs the RGB video at 25 fps.

**A timed gloss for PHOENIX is already on our disk** (own check, 23 Dec 2026; `data/raw/soke/Phoenix_2014T/phoenix14t.{train,dev}`, field `alignments`; I found no code in `src/slp/data` or `methods/` that uses it)
- `pami0` gives one label per video frame, three states per gloss, the same length as the clip in 100% of 7,092 training and 519 validation clips. **97.9% of the annotated glosses have a matching time span** (1.7% differ, 0.4% have none); there are 17% extra spans, mostly four special labels and repeated signs such as REGEN REGEN. Median span 11 frames.
- `pami2` (51 labels, 80% of frames) behaves like a handshape label: one label covers 97% of the labelled frames inside a sign, and the same gloss gets the same label in 81% of its spans. `pami1` (39 labels, 76% of frames) is probably mouth shape. *The names suggest the multi-stream HMM alignments of the PHOENIX authors; I did not verify the origin or the label names.*
- *Worth using twice:* as spans for the plan, and as a handshape target, since handshape and palm are where our recognition is lost.
- CSL-Daily files have no such field; use the released `csl_iso` spans.

### 1E. Pseudo-gloss for corpora without gloss

**PGG-SLT** — https://arxiv.org/abs/2505.15438 — read in full.
- Table 6a, pseudo-gloss against true gloss on PHOENIX test (WER / B1 / B4): part-of-speech heuristic 96.5 / 28.2 / 2.0; LLM zero-shot 67.1 / 43.2 / 10.5; 30 example pairs 62.1 / 53.6 / 13.8; 700 pairs 60.9 / 55.7 / 17.2 (Gemini 1.5 Pro). Table 6c: Gemma2-27B 65.2 / 49.2 / 12.2.
- Table 6d: reordering by a video-trained weakly supervised model, train WER 62.8 -> 60.1 and B4 14.3 -> 17.4; downstream SLT on How2Sign 12.6 -> 13.1. Table 6e: with the *correct gloss set in unknown order* the video model recovers WER 36.1 / B4 43.1.
- Table 6b, SLT test B4 by source of gloss: heuristic 20.8; zero-shot 25.6; 30 pairs 26.2; **true gloss 28.2**. An LLM pseudo-gloss with 30 examples recovers most of the benefit of real gloss *for recognition*.
- Table 7: without -> with pseudo-gloss pretraining, PHOENIX 8.2 -> 26.9, **How2Sign 2.3 -> 13.1**. How2Sign prompts use 20 pairs from `facebook/2M-Flores-ASL`; pseudo-gloss vocabulary 9,796.
- **No accuracy of the How2Sign pseudo-gloss is reported.**

**Apple, "Bootstrapping Sign Language Annotations with Sign Language Models"** — https://arxiv.org/abs/2604.07606 (8 Apr 2026) — read in full.
- An LLM writes 10 candidate glossings, then fingerspelling forced alignment and an isolated-sign recogniser (2,731 ASL Citizen signs) place and rank them on the video.
- §5.1: 78.5% of in-vocabulary annotated glosses and 82% of fingerspelled words occur in at least one of the 10 candidates; 11.25 predicted vs 13.1 true signs per sentence; fingerspelling 13% vs 21.9% of signs and classifiers 0.1% vs 5.4%; only 45% of generated (53% of annotated) glosses are in the ASL Citizen vocabulary. Table 3: ASL Citizen Recall@1 .74. §5.2 fingerspelling detection P .892 / R .790.
- §5.4: the true gloss is ranked first in 97% of cases against LLM candidates. No end-to-end pseudo-gloss accuracy.
- **§4.1 explicitly avoids How2Sign** as too ambiguous for fluent signers. Releases about 500 human-glossed ASL STEM Wiki videos and more than 300 h of pseudo-annotations.

**MV-Sign** — https://arxiv.org/abs/2611.07811 (5 Nov 2026) — read (main text, Appendix C).
- Pseudo-gloss for all 35,263 How2Sign sentences: GPT-5.2, 20 ASL examples, ASL Citizen vocabulary in the prompt. Table 9: 11.9 tokens per sentence; **59.55% of tokens match the ASL Citizen dictionary**; 98.03% of sentences have at least one match. The authors say pseudo-glosses, prompt and vocabulary will be released (https://github.com/ronggong000/MV-Sign).
- **Table 5, How2Sign (DTW-PA body / left hand / right hand):** SOKE retrained on the cleaner motion 4.58 / 1.92 / 1.98; + pseudo-gloss adapter 4.49 / 1.93 / 1.99; + retrieval 4.52 / 1.91 / 1.97; + new tokenizer 4.58 / 1.81 / 1.91. *Pseudo-gloss and retrieval move DTW by 1-2%; the 33% gain is the change of motion data.* The reference motion also changes between the first two rows of that table, so the "32.8% better than SOKE" claim is not a model comparison.
- No BT and no recogniser score: the authors decline to report them. So whether the plan improved content is unknown.
- Tables 7-8: few-shot LLMs reach BLEU-4 .58-.81 on ASLG-PC12, but that corpus is rule-generated synthetic gloss; it says nothing about real ASL.

**Sign2GPT, ICLR 2024** — https://arxiv.org/abs/2405.04164 — read. Pseudo-gloss = content words by part of speech. Table 8, how well a video model can detect them, P / R / F1: PHOENIX .52 / .39 / .44, CSL .38 / .34 / .36. Tables 2-3: pretraining on them raises SLT B4 19.42 -> 22.52 (PHOENIX) and 12.96 -> 15.40 (CSL).

**SIGNTOK** — https://arxiv.org/abs/2611.23944 — read (method, results, ablation). *A lexical alignment that needs no gloss and was tested on all three of our corpora.*
- A frame-wise pose autoencoder with three training-only heads. The word-level head contrasts 8-frame latent windows with the *non-contextual* mBART input embeddings of the content words of the sentence, plus a learnable null for transitions (max-over-windows InfoNCE, multi-positive for repeated sentences). The generator is unchanged flow matching.
- Table 1, same clips, poses and scorers for every row; BT B4 under two scorers (SignSparK's / Uni-Sign), pose space -> SIGNTOK latent: **CSL 4.60 / 4.73 -> 5.99 / 8.14 (GT 6.89 / 23.29); How2Sign 1.68 / 1.36 -> 2.87 / 2.93 (GT 3.53 / 11.75)**; PHOENIX 15.07 / 7.12 -> 18.07 / 6.79 (GT 15.00 / 8.61, so the first scorer is unreliable there). Joint error unchanged (CSL PA body 8.74 -> 8.85, hand 1.61 -> 1.58).
- Table 3: word-level > sentence-level > none in BT on every corpus. Contextual word embeddings as targets fail (4.93 on CSL): they carry sentence identity.
- Released SignSparK in text-only mode scores B4 0.00 / 0.13 on CSL and 0.56 / 0.72 on How2Sign under the two scorers. **Without its retrieved keyframes it conveys nothing.**
- Single runs; no signer study. The hard gap on CSL (8.14 vs 23.29) remains.

**Conditional Collapse** — https://arxiv.org/abs/2606.01643 (v2, 3 Nov 2026) — read (main text, Appendices A-D).
- 14 How2Sign checkpoints (diffusion, regression; sentence or LLM keywords) never beat a random pairing: faithfulness ratio .95-1.00 vs .849 between two human renditions; the *same* models reach the human reference on PHOENIX (.81-.85 vs .874) and approach it on CSL (.75-.80 vs .673).
- Table 3, replacing the sentence by LLM keywords or by native gloss: PHOENIX .839 / .809 / .852; CSL .798 / .787 / .788, sentence + gloss .750; How2Sign .98 -> .96. **Handing the generator a gloss *string* does not repair content.** Limit: all conditions enter as one pooled CLIP token, the weakest possible conditioning, so this says nothing about time-aligned plans.
- Retrieval test: the motion of the nearest of 26k How2Sign training sentences is no closer to the target than a random one (.98 at every pool size). Sentence-level retrieval cannot work on How2Sign; sign-level retrieval is not tested.
- How2Sign has about 15k English word types over 31k pairs, PHOENIX 1,066 glosses over 7k.

**TEAM-Sign** — https://arxiv.org/abs/2507.10972 — read. GPT-4o writes keywords, their signed order and relative durations, given as extra text to a fine-tuned LLM that emits VQ pose tokens. BT B4 without -> with this plan: PHOENIX LLaMA3 2.64 -> 3.15, Qwen2 2.81 -> 3.11 (GT 12.30); **How2Sign 1.058 -> 1.116 and 1.097 -> 1.140** (GT 1.23). A zero-shot LLM plan as a *text hint* is worth almost nothing on How2Sign, and the evaluator there is at its floor.

**SignBind-LLM** (Surrey, v. 2026) — https://arxiv.org/abs/2509.00030 — pseudo-gloss section, tables and ablations read. Recognition, not production. GPT-4o pseudo-gloss (about 2M sentences over How2Sign, YouTube-ASL, BOBSL) is the CTC target of the sign stream. **The paper gives no error rate of that stream against the pseudo-gloss**, only the B4 of its output as a sentence (7.3 alone, Table 8). Without the lip-reading stream How2Sign translation falls from 23.1 to 14.6 (Table 5): *much of the How2Sign content is on the lips, which our SMPL-X motion hardly carries.* Release "on publication"; no public copy found.

**SignAgent** — https://arxiv.org/abs/2603.19059 — Table 1 and its section read. Ordering a *correct-vocabulary* pseudo-gloss by evidence from the video (BSL Corpus; longest common subsequence as % of the reference): content-word heuristic 54.9, learned ranker 56.0, LLM agent with visual tools 59.4; free LLM glossing with published prompts 23.0. Getting order from the video helps little; free LLM glossing of conversational BSL is poor.

**How2Sign-pose-CSLR model card** (one person's project) — https://huggingface.co/manohonsy/how2sign-pose-cslr — card read. A small pose Transformer trained with CTC on LLM pseudo-gloss of How2Sign reaches **95.24% WER on held-out pseudo-gloss**. Weak evidence (3.5M parameters, 8 fps, no report), but the only published attempt I found to *recognise* How2Sign pseudo-gloss from motion: text-only pseudo-gloss is not something motion agrees with out of the box.

**Tanzer et al.** — https://arxiv.org/abs/2406.11049 — results read. How2Sign clips shown alone to fluent Deaf signers: for **33.3%** of the instances a key part could not be understood without the preceding context (classifiers without referent 47% of those cases, missing tense/subject 38%, fast fingerspelling 26%). A sentence-level How2Sign plan cannot be complete, and part of its "error" is in the data.

#### What can actually be downloaded for a How2Sign plan (links opened 23 Dec 2026)

| Resource | Content | Status, licence |
|---|---|---|
| How2Sign-PseudoGloss (MV-Sign), https://huggingface.co/datasets/mage0001/How2Sign-PseudoGloss | GPT-5.2 pseudo-gloss for 35,263 How2Sign sentences (31,165 / 1,741 / 2,357), 20 examples in the prompt, ASL Citizen vocabulary, **no timing, not validated by people** | **online**, CC BY-NC 4.0 |
| ASLCitizen-3D (MV-Sign), https://huggingface.co/datasets/mage0001/ASLCitizen-3D | **83,325 isolated ASL signs as SMPL-X**, single-view AiOS + WiLoR; card says a wrist-position bug was fixed later and corrected files will follow | **online** (18 GB); ASL Citizen terms, no licence tag |
| How2Sign-MV3D (MV-Sign), https://huggingface.co/datasets/mage0001/How2Sign-MV3D | 34,939 How2Sign clips re-fitted from two views, non-sign frames cut out (frame index differs from the video) | online, CC BY-NC 4.0 |
| MV-Sign code, https://github.com/ronggong000/MV-Sign | extraction and curation only; **no generator code or weights** | online, no licence file at the root |
| SignMatch, https://github.com/ryanwongsa/signmatch | sign spotter: code + RGB weights (timed gloss can be *made* for How2Sign with the ASL Citizen clips) | **online**, non-commercial licence |
| SignSparK data, https://huggingface.co/datasets/LionelLow/SignSparK_data | SMPL-X features for all three corpora with **per-frame sign / transition labels from the FAST segmenter**, and a gloss field | **online**, non-commercial research |
| SignSparK sign spans, https://huggingface.co/LionelLow/SignSparK_Retrieval | isolated-sign spans for CSL-Daily and PHOENIX, both T2G models and their dev/test outputs | **online**, non-commercial research |
| BOBSL dense annotations (Momeni et al.), https://www.robots.ox.ac.uk/~vgg/research/bsldensify/ | 5M automatic BSL sign spottings | download link on the page; BSL, not ASL |
| Orlando, https://alexbubu.com/orlando | timed gloss for BOBSL and How2Sign | page says "Code and weights (23 December)"; no link yet when opened |
| SPOT-ALIGN (How2Sign spottings) | 160K spottings + 2,212 verified test clips | no download found |
| SIGNAVOX-W, LaCRoS, SeRV (OpenASL poses), SignBind-LLM (pseudo-gloss) | promised in the papers | no public copy found on Hugging Face |

**What the released How2Sign pseudo-gloss contains** (our own count on its train and validation rows, 23 Dec 2026; spelled words merged, English and gloss compared by word stem; vocabulary = the 4,597 ASL Citizen labels without variant number)

| | train (31,165) | validation (1,741) |
|---|---|---|
| gloss words that are simply a word of the English sentence | 86.8% | 86.5% |
| content words of the sentence that are kept | 84.2% | 83.5% |
| word pairs whose order differs from English | **4.3%** | 4.3% |
| sentences with no change of order at all | 55.0% | 54.7% |
| signs that have an ASL Citizen clip (exact / by stem) | 64.1 / 66.3% | 64.1 / 66.2% |

- 16,741 token types, 65.8% of them seen at most 3 times in training.
- *It is mostly the English content words, in English order.* It gives the generator a shorter, cleaner word list and a key into a dictionary, but almost no new information about what was signed or when. This explains the small gains reported with it (MV-Sign, 1-2% DTW) and why word-level alignment on the English words does the same job.

**Do the released sign segments agree with the glosses?** (our count on the validation files of SignSparK data already held in `data/pretrained/signspark_bt/reference/dev`, 23 Dec 2026)

| | CSL-Daily (1,064 clips, true gloss) | How2Sign (1,650 clips, MV-Sign pseudo-gloss) |
|---|---|---|
| gloss field in the SignSparK file | filled | **empty in every clip** (their translator uses spaCy lemmas instead) |
| FAST segments per clip / glosses per clip | 7.16, ratio 0.95 | 10.17 / 11.15, ratio 0.91 |
| correlation of the two counts | .80 | .83 (clip length alone already gives .75-.89) |
| clips where the counts differ by at most 1 | 66.5% | 31.9% |
| share of frames inside a sign; median sign length | 51%; 7 frames | 53%; 7 frames |

- *Sign boundaries for How2Sign exist and look as good as on CSL-Daily. Which gloss belongs to which segment does not follow from counting: only a third of the clips match within one sign, so any assignment needs a monotonic alignment that may skip on both sides, or confident SignMatch spottings as anchors.*

### 1F. Duration and length

**T2S-GPT, ACL 2024** — https://arxiv.org/abs/2406.07119 — read in full. Table 2, PHOENIX test B4 / R: GT 14.34 / 39.17; PT 4.38; T2M-GPT 8.01; MDM 7.55; **T2S-GPT 11.87 / 34.65**. Table 3: fixed-rate VQ 8.39; duration transformer replaced by a linear layer 9.39.

SIGNER Table 3b, SignRR Table 4 and Orlando Appendix A.4 (above) carry the most useful duration evidence.

**BLANC** — https://arxiv.org/abs/2610.24109 — Tables 1-5 read (gloss-free, variable-length blocks). Table 4, block durations taken from motion energy vs uniform vs *shuffled*: PHOENIX B4 9.85 / 8.98 / 8.54, CSL 2.13 / 1.06 / 1.91; boundary F1 against a recogniser 42.4 / 37.9 / 37.3. Learned timing helps by about 1 B4, near the noise of single runs.

**Speech, where the question is settled** (each read in the paper; WER measured by an external recogniser)
- ZipVoice (https://arxiv.org/abs/2506.13053) Table IV, flow matching, 123M parameters, 555 h: spreading the text tokens *uniformly* over the target length gives WER 1.69; padding the text and letting attention find the alignment gives **20.19** (15.49 with a convolutional text encoder). *With a small model and little data, a crude time-aligned condition is what makes speech intelligible.*
- F5-TTS (https://arxiv.org/abs/2410.06885) Table 4: small models without explicit alignment WER 4.17 (F5) and 9.63 (E2); **GT total duration changes little, 3.87 and 9.48**. An MM-DiT "learned fast and collapsed fast".
- MegaTTS 3 (https://arxiv.org/abs/2502.18924) Table 7: no alignment WER 2.14 / CMOS -0.12; hard forced alignment 1.80 / -0.17; **sparse alignment (one anchor per phoneme inside its span) 1.82 / 0.00**. Anchors keep the intelligibility of hard alignment and the naturalness of soft alignment.
- MaskGCT (https://arxiv.org/abs/2409.00750) §4.2.3: only total length is predicted; WER is flat for 0.9-1.1 times the true length.


### 1G. Recogniser, back-translation and reward objectives

**SignFML** — https://arxiv.org/abs/2612.11238 (7 Dec 2026, BMVC 2026) — read in full; gloss-free.
- "SLT perceptual loss": MSE between features of a frozen SLT encoder for the predicted clean pose and for the real pose (weight 3.0, only for t > 0.3). **The same checkpoint is the evaluator.**
- Table 1, PHOENIX test: B1 34.72 / B4 12.58 / R 36.65 / WER 81.51 / DTW .0434 / distance ratio .886; GT 34.40 / 12.78 / 35.20 / 85.77. Table 2, without that loss B4 6.89 / WER 94.81 / DTW .0461.
- Table 4, same outputs under three evaluators (training one / independent Transformer / BiLSTM): SignFML B4 12.58 / 12.96 / 12.42 and WER 81.51 / 80.64 / 82.85; GT B4 12.78 / 13.88 / 14.45 and WER 85.77 / 81.52 / 82.81. *The apparent "better than GT" WER (-4.26) shrinks to -0.88 and +0.04, and the B4 gap to GT grows 0.20 -> 0.92 -> 2.03.* A real gain with an inflated headline. The sentence that the ablation transfers to independent evaluators has no numbers. No signer study.

**GEN-OBT, ACM MM 2022** — https://tangshengeng.github.io/publications/ACMMM2022GEN/paper.pdf — read in full; GT gloss input.
- Online pose-to-gloss CTC decoder trained jointly with the generator; a separate translation model evaluates. Table 1 test: without it B1 18.71 / B4 6.20 / DTW-P 10.71; with it 23.08 / 8.01 / 10.07. Table 3 WER 81.78 vs GT 71.94.

**Focal-General Diffusion Model + Semantic Consistent Guidance, CVPR 2026** — CVF open access — pages 1-8 read; GT gloss input.
- CTC guidance through a training-only decoder on hidden pose features, weighted by noise level. Table 3 test (B1 / B4 / WER): baseline 22.41 / 7.77 / 79.76; + focal graph convolution 26.29 / 9.25 / 73.91; + guidance alone 24.26 / 9.17 / 78.12; both 26.51 / 9.67 / **70.70**. GT 29.76 / 11.93 / **71.94**: generated WER is *below* GT WER, a classic sign of motion closer to the recogniser's training distribution than real signing. No human study, no DTW.

**SignEcho** — https://arxiv.org/abs/2612.20616 (v2, 16 Dec 2026) — read in full, with appendix; isolated signs, gloss -> SMPL-X.
- Table 2, Recall@1 by an *independent* recogniser on NationalCSL-DP / ASL Citizen: real motion 87.19 / 77.30; SOKE generator 34.88 / 9.01; T2M-GPT 61.11 / 15.38; MMM 84.79 / 49.76; MoMask++ 86.61 / 45.51; SignEcho, one sample 93.83 / 61.52; **best of 10 chosen by its own recogniser 96.24 / 75.61** (random one of 10: 93.77 / 62.34; oracle 99.05 / 90.66). FID also improves (59.69 -> 53.20 on ASL Citizen).
- *Selecting among samples transfers to an independent judge (+14 points on ASL Citizen).* Compare with our own latent-optimisation test, where the gradient-optimised score rose by 68 points and an independent judge by 4.8.
- Table 3: discrete tokens 61.52 vs continuous 40.35 on ASL Citizen (Table 10: 93.83 vs 71.69 on NationalCSL-DP). Table 4: re-parameterising motion into palm orientation, wrist-relative handshape and hand path +6.6 points on ASL Citizen, +0.7 on CSL. Table 15, reconstruction Recall@1: SOKE's tokenizer 61.77 / 36.98, theirs 86.38 / 62.76 (real 87.19 / 77.30).
- **From one gloss to one isolated sign is close to solved for CSL and good for ASL; the unsolved part is continuous signing.**

**No reward-trained sign *generator* found.** Several searches for GRPO, DPO or preference training in sign production returned only the opposite direction (sign -> text: RVLF, https://arxiv.org/abs/2512.07273). SignLLM (https://arxiv.org/abs/2405.10718) calls its loss "RL", but the reward is the negative pose error (its §4.4), not a recogniser.

**Speech: recogniser rewards, judged by another recogniser and by people**
- F5R-TTS (https://arxiv.org/abs/2504.02407) Table 1: GRPO on a flow-matching model, reward from SenseVoice, evaluation by Paraformer: WER 2.10 -> 1.48, hard sentences 11.30 -> 10.63. No listening test.
- **DMOSpeech 2 (https://arxiv.org/abs/2507.14988) Table 1: GRPO applied *only to the length predictor*, reward from its own CTC recogniser + speaker similarity, evaluation by Whisper / Paraformer and by listeners: WER 3.75 -> 1.75, CER 2.00 -> 1.53, listeners prefer the tuned version (CMOS .43 and .26, significant).** The clearest case of a recogniser reward that people confirm; the thing optimised is one number per utterance, so there is little to game.
- CosyVoice 3 (https://arxiv.org/abs/2505.17589) Tables 5-7 and discussion: differentiable reward on discrete tokens, 20-50% lower WER, slightly lower speaker similarity, which the authors call the "hacking" problem.
**General motion**
- MotionRFT (https://arxiv.org/abs/2603.27185) Tables 5, 12: reward fine-tuning lifts R-precision from .504 to .577 while *real motion scores .511*: better than real, i.e. the evaluator is being fitted. Five raters on 100 prompts still preferred it to the base model.
- HY-Motion 1.0 (https://arxiv.org/abs/2512.23464): DPO on 9,228 human pairs, then Flow-GRPO with a retrieval model and physical penalties. The report contains *no ablation* of either step.

### 1H. What metrics and human judgement say

**BackTranslation2.0** — https://arxiv.org/abs/2606.28673 (ECCV 2026; BSL; 20 deaf and hearing raters; six synthetic systems) — main text read, supplement not available.
- Table 3, correlation (Pearson / Spearman) with human understandability *on synthetic systems*: DTW-MPJPE -.14 / -.03; back-translation BLEU-4 -.38 / -.44; SignCLIP pose-to-pose .85 / .90; their metric .42 / .60. On artificially corrupted real signing DTW reaches .91.
- Rater agreement is low (handshape flag alpha .26, non-manuals .29, word order .01). Few systems, so treat signs and orders of magnitude only.

**Jiang et al., "Meaningful Pose-Based Sign Language Evaluation", WMT 2025** — https://arxiv.org/abs/2510.07453 — read in full.
- 13 native deaf raters, 11,471 ratings, three Swiss sign languages. **Table 5, human score 0-100: reference 76.55; rule-based gloss + dictionary stitching 30.12 (22.00 when out-of-vocabulary words are fingerspelled); end-to-end regression 5.05.** Their BLEU-4: reference 15.05, stitching with unknown words omitted 6.89, with unknown words fingerspelled 3.46, regression 3.44. BLEU cannot tell the last two apart although humans score them 22 and 5.
- Table 3, Spearman with humans: common nDTW-MJE -.10; hands-only trimmed DTW .76; BT BLEU-4 .21; BT chrF .42; BT likelihood .42 (up to .88 within one language); human-human .77.
- Toolkit: https://github.com/sign-language-processing/pose-evaluation

**Which errors hurt people** (I found no study that ranks handshape, movement, location, orientation and non-manuals by loss of comprehension in generated signing)
- Esselink et al. 2024, Dutch Sign Language, avatar from phonetic notation vs human video (https://doi.org/10.1007/s10209-023-01042-6; results read): **single signs understood 86.9% vs 92.3%, sentences 74.6% vs 97.4%** (Table 3). Failures: signs that differ only in mouthing ("sometimes" read as "maybe" 54.5% of the time), fast co-articulated runs, one badly rendered sign. *Good single signs do not add up to good sentences; mouthing, prosody and transitions carry the rest.*
- Morford & Carlson 2011, ASL gating, 36 signers (https://pmc.ncbi.nlm.nih.gov/articles/PMC3114635; read through a page reader): before a sign is recognised, wrong guesses share its handshape in 63%, location in 45%, movement in 20% of cases. Movement is the last thing known and the one that settles the sign.
- Spruijt et al. 2026 (conference abstract, German Sign Language, 42 native signers, EEG; https://www.uni-trier.de/fileadmin/fb2/DGF/AGs/AG01/DGfS2026_AG1_06_SpruijtBSchumacherPerniss.pdf): small location errors disturb less than handshape errors.
- Poizner, Bellugi & Lutes-Driscoll 1981 (abstract only): in point-light displays only the fingertips are necessary for identifying signs.
- Consistent with our own oracle: correcting palm orientation and handshape alone took recognition from about 25% to 56%.

**Human scores of recent text-driven systems, on their own scales**
- SignFLIP, Findings of EMNLP 2026 (https://arxiv.org/abs/2609.35225; two professional signers, 15 samples, 1-5): generated 1.69 (How2Sign) and 1.94 (CSL); real poses 3.48 and 3.44.
- SignGPT (https://arxiv.org/abs/2609.21709; 12 Deaf ASL signers, How2Sign question -> signed reply): appropriateness 3.67 / 5 vs 2.71 for MotionGPT. No real-motion row.
- Zhang et al. (1A): stitched signs easy to understand in 21% of cases vs 60% for real motion through the same renderer.

**Phonological attributes as an input** — https://arxiv.org/abs/2603.17388 — Tables 1-2 read. Isolated ASL signs: adding ASL-LEX handshape / location / movement labels to the gloss changes recogniser accuracy .838 -> .794 (CLIP) or .496 -> .546 (T5). No reliable gain when the gloss is already given.

### 1I. Soft plans: semantic tokens and word-level alignment, mostly without gloss

**Uni-SLTP, ACM MM 2026** — https://arxiv.org/abs/2608.09045 — method and SLP tables read. *A gloss-supervised semantic token stream, i.e. the soft plan in token form.*
- Residual VQ in which only the first codebook is trained with gloss CTC + sentence contrast and receives no reconstruction gradient; later codebooks carry motion detail; mBART predicts the tokens from text.
- Table 2, test (R / B4 / DTW-PA body / hand), all rows trained by the authors: PHOENIX SOKE 31.23 / 10.43 / 6.16 / 1.85, T2M-GPT 28.97 / 8.41 / 8.76 / 2.60, gloss pipeline Sign-IDD 27.11 / 8.46 / 9.00 / 3.05, **Uni-SLTP 34.27 / 11.94 / 5.80 / 1.72**; CSL SOKE 28.29 / 10.31 / 7.58 / 2.17, **Uni-SLTP 30.02 / 11.41 / 6.32 / 1.71**. Better content *and* lower DTW than SOKE. No GT row in that table.
- Table 4, tokenizer (recognition WER from the tokens / PA-MPJPE body): semantic VQ alone 27.65 / 44.52; one codebook with all losses 44.61 / 16.73; **residual VQ with a semantic first level 28.63 / 13.68**; reconstruction only - / 13.02. Separate levels are needed to have both.
- **Table 5: motion generated without the semantic level ({Q2,Q3}) has DTW 5.99 / 1.76 against 5.80 / 1.72 with all levels, while translation from {Q2,Q3} gives B4 3.98 against 26.76 from Q1. DTW does not see whether the signs are right.**
- Table 8, generation B4 with 1 / 2 / 3 / 4 levels: 8.64 / 10.67 / 11.94 / 11.69. Table 6, language model: mBART 11.94, mT5 11.97, Llama-3.2-1B 11.58, Gemma 11.32 (all within noise).

**LaCRoS** (Surrey, 9 Dec 2026) — https://arxiv.org/abs/2612.15280 — read in full (main text). *The broadest controlled comparison across our three corpora: every method retrained on the same poses and the same Llama-1B and scored by the same translators.*
- Residual tokens per 5-frame segment; only the coarse code is written by the language model and only that code is aligned, by a late-interaction contrastive loss, with the *content words* of the sentence (non-contextual Llama input embeddings, unordered). No gloss.
- **Table 1, Uni-Sign BT B4, How2Sign / CSL / PHOENIX:** GT 12.5 / 22.7 / 19.0; mean pose 0.10 / 0.04 / 0.00; released SignSparK, text only 0.78 / 0.24 / 0.35; released MaDiS 1.00 / 4.82 / 5.80; SOKE on Llama-1B 1.51 / 2.48 / 6.08; SeRV on Llama-1B 1.62 / 2.82 / 9.20; **LaCRoS-1B 2.36 / 7.00 / 11.0; 3B with pre-training on 1.55M clips 4.71 / 11.9 / 13.5** (greedy decoding 5.10 / 13.5 / 15.2, Table 5).
- **Table 5, extra data (BOBSL, CSL-News, YouTube-SL-25, Public DGS Corpus; 1.55M captioned clips), 3B model without -> with: How2Sign 2.86 -> 4.71, CSL 8.93 -> 11.9, PHOENIX 14.4 -> 13.5.** It is the largest measured gain on How2Sign and gives nothing on PHOENIX. 8B is no better than 3B.
- Table 4: removing the word alignment costs 0.57 / 1.01 / 0.60 B4 at equal reconstruction. More refining levels reconstruct better and generate worse (8 levels: 1.95 / 5.53 / 9.63).
- §3.2: segments cut at *sign boundaries* or learned cuts give a mean B4 over the three corpora of 6.50 and 6.01, against 6.65 and 7.08 for fixed segments. Exact sign boundaries in the tokenizer buy nothing.
- §4.2: the SignSparK-released SLT scorer is saturated and returns a training sentence for 56.5% of GT CSL test clips; Uni-Sign does so for 2.4%. PHOENIX: 5% of test sentences occur verbatim in training, and GT scores 33.5 on the half closest to training against 7.18 on the other half.
- **A constant mean pose has body DTW-PA 7.68 / 7.92 / 5.57, about as good as most published systems.**
- User study: 10 participants (signing background not stated), 74% of comparisons judged closer to the reference than SOKE / M3T / SeRV. "Code, models and 3D pose data will be released": not verified.

**SRVQ** (Trento, Nov 2026) — https://arxiv.org/abs/2611.06781 — read (main text, Supplement A-B). *Same idea with gloss used only in training.*
- First level of a residual VQ trained with sentence contrast + contrast on *time-aligned gloss segments* (Spoken2Sign spans); masked transformers write level 0 from words, then the rest. No gloss at inference.
- Table 2, retrieval R@1 in the authors' own text-motion space, CSL / PHOENIX: no semantic loss 72.96 / 52.96; sentence loss only 75.60 / 58.88; **+ gloss segments 82.31 / 70.25** (real motion 87.0 / 71.0, so the metric saturates).
- Table 4: sentence embedding only 75.34 / 41.28 -> + word tokens 82.31 / 70.25. *Word-level cross-attention is worth 29 points on PHOENIX.*
- Tables 7-8, back-translation B4 under two other models, SOKE -> SRVQ: PHOENIX 7.05 -> 13.47 and 7.90 -> 16.39; CSL 4.33 -> 5.97 and 5.50 -> 7.42 (no GT row).
- Table 11: shifting gloss spans by +-4 frames costs 1.7 points on CSL and nothing on PHOENIX; dropping 20% of glosses costs 4.8 and 0.5.
- **Table 6: deleting the second half of every generated clip *improves* DTW (CSL body 6.787 -> 6.534, PHOENIX 5.330 -> 4.852) while R@1 falls 82.3 -> 43.5 and 70.3 -> 16.4.**
- Decoding the semantic level alone has better DTW and lower R@1 (CSL 6.296 vs 6.787; 77.8 vs 82.3): the average form of a sign is what DTW rewards.

**SeRV** (v2, 13 Oct 2026) — https://arxiv.org/abs/2609.05742 — tables and ablations read. ASL only, no gloss, no dictionary.
- Table 1, How2Sign (DTW-JPE body / hands / BT B4): SOKE with its dictionary 7.75 / 10.08 / 2.70; MaDiS 6.59 / 9.45 / 3.04; SeRV 6.44 / 9.16 / 3.67 (GT 8.2, Table 12). Table 4: B4 2.89 without semantic losses, + sentence loss 3.15, + word-level loss 3.37, both 3.67.
- *SOKE's dictionary did not give it better content than dictionary-free models.* LaCRoS's re-implementation ranks SeRV lower (1.62), so treat the size as uncertain.

### 1J. Living with a wrong or uncertain plan

I found no sign paper that feeds n-best glosses, a lattice or a confidence score to the motion model. The sign evidence is indirect (SIGNER Table 3a, SRVQ Table 11 with 20% of glosses dropped, Sign Stitching with predicted gloss); the direct evidence below is from speech and machine translation.

**End-to-end training for token-based TTS** (Tencent, June 2026) — https://arxiv.org/abs/2606.09234 — read in full.
- Language model writes speech tokens, flow matching renders them. In stage 3 the renderer is trained on the *tokens the language model predicts* instead of the ground-truth tokens, together with a recogniser loss through the tokens. Table 1, before -> after: CER 0.86 -> 0.78 (zh), WER 1.72 -> 1.56 (en), hard sentences 7.21 -> 6.61, speaker similarity .775 -> .781.
- Separately trained parts (usual cascade): 0.87 / 1.89 / 7.35. *Adapting the renderer to the predicted plan gives a consistent gain of 8-9%.* The recogniser loss and the adaptation are not separated, so the share of each is unknown. No listening test.

**Transcription-quality labels** — Feng, Yasuda & Toda, APSIPA Trans. 2026, 15(1):532-555 — https://www.emerald.com/atsip/article/15/1/532/1394972/CTC-score-based-transcription-quality-annotation — experiments read through a page reader (discussion section not read). *The closest controlled analogue of training on weak pseudo-gloss.*
- Diffusion TTS trained on LJSpeech with automatic transcripts containing 35.8% word errors. **WER of the synthesised speech: clean transcripts 5.2; noisy transcripts 15.9; noisy + a quality label per utterance 10.4, per character 9.6, both 8.4** (Table 4). The label is the average CTC score of the aligned recogniser frames; it is an extra input and is set to 0.99 at synthesis.
- Listening test (30 raters): 3.55 -> 3.66, not significant; clean 3.90 (Table 5).
- Limits: the recogniser that made the transcripts also did the scoring (the authors say so); one speaker; simulated noise.
- *A condition with a third of its words wrong still teaches the mapping, and telling the model which words are doubtful removes about 70% of the damage.*

**Self-Purifying Flow Matching** — https://arxiv.org/abs/2509.19091, code https://github.com/supertone-inc/self-purifying-flow-matching — read in full.
- During training, compare the flow loss with and without the condition at t = 0.5; if the condition makes the loss *worse*, train that sample without it. No extra model.
- TTS on in-the-wild data, WER by Whisper: 6.68 -> 5.96 and 7.60 -> 6.86 (Tables 1, 2). The 2-3% of samples it rejects have WER 24.6-26.4 against 11.2-11.5 for the rest (Table 3). Separating right from wrong text by this loss difference: F1 .847 (§6.4).
- *Two uses for us: a filter for pseudo-gloss, and a test of whether a pseudo-gloss carries any information about the motion before building on it.* Limit: it only rejects a condition that is worse than none; a gloss string that is half right will pass.

**Tight integration of a cascade** — Bahar et al. 2021 — https://arxiv.org/abs/2011.12167 — read in full. *Speech -> transcript -> translation: the same shape as text -> gloss -> motion, with a controlled comparison of hard, soft and hidden-state hand-over.* BLEU, IWSLT test2015 (Table 3; recogniser WER 10.6%):

| hand-over | BLEU |
|---|---|
| perfect transcript (upper bound) | 31.7 |
| **word posteriors passed on, second model fine-tuned on them, first model frozen (Table 6)** | **28.4** |
| same, both models trained | 28.1 |
| hard 1-best cascade | 27.3 |
| direct, no transcript, pretrained | 21.6 |
| hidden states passed on (two earlier methods, re-implemented) | 19.6, 20.1 |

- MuST-C (Table 4): 25.0 -> 26.8 and 25.9 -> 26.5 (German), 37.6 -> 38.0 and 30.2 -> 30.6 (Spanish). With little data (LibriSpeech, 47k) no gain: 21.4 -> 21.4 (Table 5).
- Passing posteriors to a second model that was trained on hard tokens gives nothing (Table 2: equal to 1-best only when sharpened). *The second model must be trained on the soft input.*
- *Reading for us:* posteriors over the gloss vocabulary recover between a tenth and a quarter of the loss caused by plan errors (69% on one test set) **and nothing when the corpus is small, which is our case**; keep the planner frozen; do not hand over only hidden states.

---

## 2. Answers to the seven questions

"Own check" = computed by us on 23 Dec 2026 from released files (training and validation data only). "Derived" = my arithmetic on published or in-house numbers.

### Q1. Best text-to-gloss today

| | best BLEU-4, test | best WER | what produced it |
|---|---|---|---|
| PHOENIX-2014T | 26.32 (Zhu et al. T1); 25.70 with B1 60.7 (S3LG T1) | 58.9 test, 55.0 dev (released mBART); 50.8 dev for its original outputs with notation normalised (own check) | multilingual pre-training + back-translation; self-training on 567k German sentences |
| CSL-Daily | 29.48 (released mBART); 27.74 with B1 65.9 (S3LG T2) | 49.5 test, 49.2 dev (released mBART) | pretrained mBART with trimmed vocabulary; self-training on 212k Chinese sentences |

- **Which tricks pay** (S3LG T1-T3): extra monolingual text lifts B4 from 20.2 to 25.7 on PHOENIX and 13.9 to 27.7 on CSL; inside that, consistency under dropout +2.3 and rule-based copying of sentence words +1.9 matter more than plain self-training +0.7. Large language models are *not* better: fine-tuned Llama-3-8B WER 61.5 (Kermani T3), Gemini with 700 examples 60.9 (PGG-SLT T6a). For voting or reranking I found no positive number. I found no paper that combines S3LG's training with a pretrained mBART.
- **PHOENIX is probably at its ceiling.** Two human glossings of the same sentence differ by WER 55% and share 66% of their glosses (own check, 47 texts, interval 44-68); the model has WER 51% and recall 65%. More T2G work there is unlikely to pay.
- **CSL-Daily is not:** its gloss is fixed per sentence (99.8% identical), so all of the 49% is model error: 13 points order, 36 points wrong or missing signs; a third of the missing signs stand in the sentence (own check).
- **Errors:** rare glosses (seen < 20 times: recall 55% CSL, 28% PHOENIX), pronouns and pointing, near-synonyms, order.

### Q2. True gloss, predicted gloss, or text directly

Same evaluator inside each row; BLEU-4 of the back-translation.

| | real motion | from true gloss | from predicted gloss | from text |
|---|---|---|---|---|
| CSL, SIGNER T3a, T4, S1 | 22.4 | 15.7 | 15.6 (weaker T2G 14.8-14.9) | SOKE 4.1 |
| PHOENIX, SIGNER | 20.7 | - | 11.5 | SOKE 5.5 |
| PHOENIX, Sign Stitching T4 | 11.3 | 6.0 | 6.7 | - |
| PHOENIX, Progressive Transformers T3 | - | - | 9.7 | 10.5 |
| PHOENIX, MoMP T3-T5 | - | 12.7 | - | 12.2; with an auxiliary gloss loss 13.3 |
| LaCRoS, no gloss, word-aligned (How2Sign / CSL / PHOENIX) | 12.5 / 22.7 / 19.0 | - | - | 4.7 / 11.9 / 13.5 |

- **In sentence meaning, predicting the gloss costs 0.1-0.9 B4; turning gloss into motion costs 6.8 (CSL).** In ASL, 30 Deaf and hard-of-hearing raters even preferred LLM gloss to human gloss (Zhang et al.).
- **In gloss recall against the reference the T2G cost is large, and on PHOENIX probably unavoidable.** Derived, assuming independent errors: a perfect renderer fed by today's T2G (dev recall) would score about .70 x 71.5 = **50% on CSL and .65 x 67.8 = 44% on PHOENIX** on our gloss reader, not 70%. Our present 22.7 / 25.9 should be judged against 50 / 44.
- *Limits:* SIGNER's WER cannot be used for this question (see the correction in 1B). No paper compares a timed-gloss system with the best gloss-free system under one evaluator.

### Q3. A plan for How2Sign

| Route | Measured effect on *generation* | Accuracy of the plan |
|---|---|---|
| Align the latent or tokens with the English content words, no gloss | SIGNTOK 1.36 -> 2.93 (GT 11.8); SeRV 2.89 -> 3.67 (GT 8.2); LaCRoS +0.57 (GT 12.5) | not needed |
| More signing data | LaCRoS 2.86 -> 4.71 | - |
| Word dictionary as motion prompt | SOKE: DTW -20%; no BT for the ablation | - |
| LLM pseudo-gloss, no timing | MV-Sign: DTW 1-2%; TEAM-Sign: B4 +0.04-0.06 | never measured on How2Sign; on PHOENIX the same recipe has WER 61-67 |
| Timed gloss from sign spotting | Orlando (video): 1.81 vs 1.18 for retrieved keyframes (GT 3.52) | SignMatch on BSL: WER 80%, F1 .22-.26 |

- **The downloadable pseudo-gloss is mostly the English sentence again** (own check): 87% of its words are copied from the sentence, only 4.3% of word pairs change order, 64% of signs have an ASL Citizen clip.
- *Released and useful* (licences: non-commercial): ASLCitizen-3D (83k isolated signs in SMPL-X), SignMatch code and weights, SignSparK's sign / transition labels, MV-Sign pseudo-gloss. Links and licences in 1E.
- *Limit of the data:* a third of the clips cannot be fully understood alone even by fluent signers (Tanzer et al.).

### Q4. Real sign segments against generation

- **Content:** real exemplars beat generating from the same gloss by 9 WER points (SignRR T6: 80.98 vs 90.02). Stitching keeps B1 at 73% of real motion against 19% for a regression baseline that also gets the gloss (Progressive Transformer, Sign Stitching T4).
- **DTW:** plain concatenation is 3-5 times worse (Sign Stitching T2-T4); the same exemplars used as sparse keyframes or prompts *lower* DTW (SignSparK T3 paper -33% body on CSL, released weights -25%; SOKE T2 -20%).
- **Naturalness and people:** native deaf raters gave stitching 22-30 of 100, end-to-end regression 5, real motion 77 (Jiang et al. T5). Stitched signs were easy to understand in 21% of cases, real motion through the same renderer 60% (Zhang et al.). Good single signs do not make a good sentence: 87% of avatar signs but 75% of avatar sentences understood (Esselink et al.).
- *So:* use exemplars as a hint inside a generator, never as the output.

### Q5. Hard plan or soft plan

- **Timing beats form.** Same gloss through cross-attention WER 84.9, spread over time 55.1 (SIGNER T1). In small-data flow-matching speech, uniform spreading gives 1.7 against 20.2 (ZipVoice T IV).
- **The timing may be rough.** +-4 frames costs 1.5-6 WER points (SIGNER T3b) or 0-1.7 R@1 (SRVQ T11); uniform cuts instead of a recogniser cost 0.4 WER and 0.4 B4 (SignRR App. T A1); tokens cut at sign boundaries are no better than fixed ones (LaCRoS 3.2); per-gloss duration predicts barely better than one constant (Orlando A.4).
- **Soft supervision from gloss:** auxiliary gloss loss +1.1 B4 (MoMP); time-aligned gloss contrast on the first token level R@1 +6.7 CSL, +11.4 PHOENIX (SRVQ T2).
- **Posteriors instead of the best string:** no sign evidence. In speech translation +0.4 to +1.8 BLEU over the hard cascade, zero gain with 47k training sentences, hidden states far worse (Bahar et al.).
- **Error propagation:** a pooled gloss string repairs nothing (Conditional Collapse T3). Dropping 20% of glosses costs 0.5-4.8 R@1 (SRVQ T11). With a third of the words wrong, a per-word quality label removes 70% of the damage in speech synthesis (Feng et al. T4). Training the renderer on predicted plans gives 8-9% lower error (2606.09234 T1).

### Q6. Rewards: real gain or gaming

| | verdict | evidence |
|---|---|---|
| Choose the best of N samples by a recogniser | **real** | SignEcho: independent recogniser +14.1 (ASL), +2.4 (CSL) |
| Recogniser reward on total length only | **real, confirmed by listeners** | DMOSpeech 2: WER 3.75 -> 1.75, CMOS .43 |
| GRPO on flow matching with another recogniser as judge | real, no listeners | F5R-TTS: 2.10 -> 1.48 |
| Frozen translator's features as a loss (SignFML) | real but inflated | "better than real" WER shrinks from -4.3 to 0 under other evaluators |
| CTC guidance (Focal-General) | suspicious | WER 70.7, below real motion 71.9 |
| Reward tuning for general motion (MotionRFT) | mixed | R-precision .577 above real .511, but raters prefer it |
| Gradient on our own latents | **gamed** | own reader +68 points, independent reader +4.8 |

No reward for sign generation has been checked with Deaf signers.

### Q7. Recommended content module: section 3.

---

## 3. Recommended recipe per corpus

**Common core**
1. A frame-level plan channel next to the usual text cross-attention: each plan item's embedding is repeated over its predicted span (local fusion as in SIGNER); if no span is trusted, spread the items uniformly over the predicted length.
2. A confidence value per plan item and per sentence, fed as input (Feng et al.); at inference use the planner's own probability.
3. Train on plans that look like test-time plans. Use *out-of-fold* T2G predictions (the T2G has memorised its training sentences) or inject its real confusions, with low confidence; drop the whole plan in 10-20% of the batches.
4. Word-level alignment loss on the latent or first token level.
5. One real exemplar per sign as a keyframe or prompt, also with dropout and confidence.
6. Generate about 10 samples; choose with a recogniser that is *not* the evaluator. No gradient reward.

| | Plan | Timing | What not to do |
|---|---|---|---|
| **PHOENIX-2014T** | released mBART gloss (or our linear set model + order); no more T2G work | **the frame labels already in our PHOENIX files** (98% of glosses have a span, 1D); its handshape-like stream as an extra target | extra-corpus pre-training (no gain in LaCRoS T5); chasing T2G WER |
| **CSL-Daily** | released mBART gloss, plus sentence words that are in the gloss vocabulary as low-confidence items (recall 70 -> 78%); then S3LG-style self-training on top of mBART, the one T2G step with real headroom | released `csl_iso` sign spans (check that frames match our poses) | order repair first: it is only 13 of 49 points |
| **How2Sign** | English content words as plan items through the word-alignment loss; ASLCitizen-3D clips as prompts for the ~64% of signs that have one; pre-training on more signing data is the largest expected gain | uniform; confident SignMatch spottings as optional anchors | building on LLM pseudo-gloss as if it were gloss; reporting DTW as evidence of content |

**Three tests to run before building everything**
1. *Upper bound:* true gloss with known spans, PHOENIX first because everything needed is on disk, then CSL. If our reader does not rise clearly above the present 23 / 26% (real motion 72 / 68), the plan is not the bottleneck and the renderer must be fixed first.
2. *Predicted plan:* same model, predicted gloss. Expect at most about 50 / 44%.
3. *How2Sign:* does pseudo-gloss lower the conditional flow loss below the text-only loss on validation clips (Self-Purifying Flow Matching test)? If not, drop it.

---

## 4. Evidence against this recipe

1. **A gloss-free system is as close to real motion.** Share of the real-motion B4: LaCRoS 71% PHOENIX, 52% CSL; SIGNER 55% and 70%. Different evaluators and training data, so this is no ranking, but on PHOENIX nothing proves that a gloss plan is needed.
2. **Text did as well as gloss before.** Progressive Transformers: text 10.5, text -> gloss -> pose 9.7. MoMP: text with an auxiliary loss 13.3, true gloss 12.7.
3. **The strongest support is one paper** whose code is not released and whose WER reference is not stated. The 30-point effect of time alignment is an internal comparison and should hold, but I found no reproduction.
4. **DTW will hardly reward the plan.** Dropping half of every clip improves DTW (SRVQ T6); a constant mean pose has PA body DTW 7.68 / 7.92 / 5.57, like published systems (LaCRoS); our own +19 points of correct signs moved DTW by +.10 / +.08. Only exemplars lower it, partly through signer identity (SignSparK-Retrieval picks the test signer's own clips).
5. **Speech evidence may not transfer.** ZipVoice used 555 h; PHOENIX and CSL-Daily have far fewer, and phonemes are far fewer than glosses. The posterior trick already failed at 47k sentences.
6. **Noise.** Five runs of one published method spread by +-2.4 WER and averaged 5 points worse than published (PIDiffSign). Many ablations above are smaller than that.
7. **People.** No component of section 3 has been shown to help Deaf signers understand continuous signing; the one that was tested, stitched signs, was hard to understand. Mouthing carries much of the content (SignBind-LLM: 23.1 -> 14.6 without lips; Esselink et al.) and is not in this plan.

---

## 5. Search log (web search, arXiv, ACL Anthology, CVF, GitHub, Hugging Face; last run 23 Dec 2026)

- *Text-to-gloss:* LLM fine-tuning on PHOENIX / CSL-Daily; WER / BLEU with RL; mBART on CSL-Daily; in-context planners; synthetic and monolingual data 2026; reranking, minimum Bayes risk, multiple candidates; "spoken language glossification" 2026. Newest usable result: the released mBART (Oct 2026). Nothing better from September-December 2026.
- *How2Sign plan:* pseudo-gloss 2026; gloss or spotting release; SignMatch (three searches failed, found through the GitHub API); SignBind-LLM; ASL dictionaries in SMPL-X; Hugging Face datasets and models for How2Sign, gloss, OpenASL, ASL Citizen, Sem-Lex, BOBSL. I found no public human gloss for How2Sign.
- *Segmentation and alignment:* segmentation 2026; Hands-On; CTC alignment.
- *Generation, rewards:* gloss-based vs gloss-free 3D generation Nov-Dec 2026; GRPO / DPO / reward for sign production (four searches, only the recognition direction); reward hacking in text-to-motion; SLRTP 2026 challenge (none found; SignEval 2026 covers recognition).
- *Uncertain plan:* predicted vs true gloss, gloss dropout, n-best in sign production (none); speech synthesis with noisy transcripts; training the second stage on predicted tokens; posterior hand-over in speech translation.
- *Human judgement:* error types and comprehension; phonological parameters; avatar comprehension; learner errors; Deaf evaluation of generated signing 2026.

## 6. Not read, or not verifiable

- **Abstract, introduction or snippet only:** Reverse Sign Dictionary (2609.03788), M3T (2603.23617), SEEL (2611.33588), MATE (ICLR 2026), KeepSign (2612.17011), ASL-LEX 2.0, Orfanidou et al. 2009, Poizner et al. 1981. *Read only through a page reader:* Feng et al. (discussion missing), Morford & Carlson 2011. A2V-SLP is covered by branches A and D.
- **Blocked or not openly available:** SRPro (doi 10.1145/3767308.3835314), AHA-JEPA (doi 10.1109/ACCESS.2026.3716809), OpenReview PDFs, supplement of BackTranslation2.0.
- **Not established:** the reference gloss behind SIGNER's WER; whether Spoken2Sign's 25.46 is a clean text-to-sign score; the accuracy of any How2Sign pseudo-gloss; whether Orlando's code and weights went online today as its page announces; the promised releases of LaCRoS, SeRV's OpenASL poses, SIGNAVOX-W and SignBind-LLM; the quality of ASLCitizen-3D (its card reports a wrist bug that corrected files should fix).
- **Small or indirect:** the human agreement on PHOENIX rests on 47 repeated, mostly formulaic sentences.

