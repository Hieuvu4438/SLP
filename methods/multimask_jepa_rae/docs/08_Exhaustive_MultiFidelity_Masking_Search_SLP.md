# 08 — Exhaustive Low-Fidelity Screening & Progressive Multi-Fidelity Masking Search for 3D SLP

**Protocol v4 · 09/12/2026 · Research/implementation plan, chưa chạy thực nghiệm.**

Tài liệu thay thế **phần lựa chọn candidate và budget** của file 07, không thay thế kiến trúc, định nghĩa mask hay giao thức SOKE ở file 03/05/06/07. Mục tiêu chính là Multi-Mask JEPA + Compact RAE (Method C). Method A (MAE), B (JEPA teacher + pose FM), SSL_SLP R1/R2 là điều kiện thực nghiệm riêng. Tất cả hyperparameters, ngưỡng và số GPU-hours mới bên dưới là đề xuất/ước lượng, không phải kết quả thực nghiệm.

## 0. Quyết định chính

Vấn đề của v3 không phải thiếu công thức tính tất cả tổ hợp: v3 có 30 subsets từ 5 families, nhưng chỉ train một số pairs/triples/quadruple được chọn. Một tổ hợp bất ngờ có thể bị bỏ sót, nhất là khi pairwise affinity không mô tả higher-order effects. V4 **không loại một core subset hợp lệ chỉ từ intuition, gradient, hoặc probe**.

Phân biệt ba mức coverage:

| Level | Coverage | Ý nghĩa |
|---|---|---|
| L0 — signal | 100% subsets, cả những policy legacy/extension đã đăng ký và hợp lệ | Mọi nhóm được đo GCS/GCR/norm/TAG/downstream proxy; không phải performance sau train |
| L1 — independent pilot | 100% core: 31 nonempty subsets từ 5 families + R-only = 32 configurations | Mọi nhóm có encoder huấn luyện độc lập + codec + text-to-motion pilot và cùng dev evaluator |
| L2 — full/multi-seed | Subsets có triển vọng, anchors, selected low/mid audit, parents/constituents cần cho claim | Xác nhận downstream transfer ở budget lớn; các nhóm dừng sớm không có nhãn full-budget negative |

Không giới hạn số masks ở đúng 4: có thêm REF5 để kiểm tra cả 5. Không dùng full-group performance hoặc positive affinity làm điều kiện bắt buộc để thử một pair/triple. Không loại branch chỉ vì một constituent single kém. Không coi search liên tục mọi tỷ lệ sampling, mask spans, submodes và mọi possible geometry là không gian hữu hạn đã exhaust. V4 xác định phạm vi rõ ràng, có optional extended coverage ở §3.3.

**Recommended first action:** sửa data/eval và xác nhận downstream recipe trên PHOENIX; build registry, chạy REF5 để lấy affinity, sau đó *mọi* core config independent short-budget. Halving chỉ bắt đầu sau actual generation pilot cho tất cả. Nếu muốn kết luận cho tất cả datasets hoặc methods, phải có evidence tương ứng, không chuyển ranking bằng giả định.

## 1. Literature verification — cơ sở và giới hạn

Đã đối chiếu source chính thức/public proceedings của các công trình bên dưới trong lượt lập v4. Riêng TAG đọc full-text §4.1–4.3 (trang 4–5 của PDF), gồm công thức Eq.1; ETAP đọc proceedings abstract (full-text arXiv HTML không truy cập được, OpenReview PDF gặp browser challenge). Không coi abstract là xác minh mọi chi tiết thuật toán/ablation. Những nguồn sau cung cấp rationale, không có paper nào xác lập budget/threshold tối ưu cho SLP của chúng ta.

| Nguồn | Kết quả/ý tưởng có thể sử dụng | Quyết định cho V4 |
|---|---|---|
| [Fifty et al., TAG, NeurIPS 2021](https://papers.neurips.cc/paper_files/paper/2021/hash/e77910ebb93b511588557806310f78f1-Abstract.html), [full paper](https://proceedings.neurips.cc/paper/2021/file/e77910ebb93b511588557806310f78f1-Paper.pdf) | Đo relative loss change khi update shared params theo task khác; trung bình theo training; xấp xỉ group affinity bằng directed pairwise mean. §4.3 thảo luận counterexamples và điều kiện convex. | Dùng common trajectory và virtual update, thêm direct subset updates. Mục đích gốc là grouping serving-time tasks, khác single downstream SLP. Không áp dụng bảo đảm convex cho JEPA. |
| [Standley et al., ICML 2020](https://proceedings.mlr.press/v119/standley20a.html) | Học và so sánh task groups để đo cooperation/competition dưới budget. | Ground truth là trained performance của subsets. Dùng matched constituent/parent contrasts; không đánh đồng pretext-task gain với SLP gain. |
| [Ayman et al., ETAP, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b595b039d8f3e04649e45879f487e707-Abstract-Conference.html) | Kết hợp estimator từ gradient và correction nonlinear fit bằng observed MTL gains từ một số groups. | Nếu có đủ observed pairs/groups, thử residual predictor nhỏ, cross-validation theo group. Không yêu cầu ETAP neural implementation, không tin proxy chưa calibrated. |
| [Efficient and Effective Multi-task Grouping via Meta Learning on Task Combinations, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/f50f282a3093d36471008b045bd478af-Abstract.html) | MTG-Net học dự đoán gain theo task combinations, active sampling meta-training. | Hữu ích khi mở rộng lên hàng trăm nhóm; với 32 config, independent low-budget pilot trực tiếp đáng tin hơn. |
| [Jamieson & Talwalkar, AISTATS 2016](https://proceedings.mlr.press/v51/jamieson16.html) | Successive Halving phân bổ nhiều resource cho arms triển vọng. | Rungs chung, pause/resume, promotion theo actual dev generation, thêm uncertainty và protected comparisons. Modified SH, không tuyên bố theory đảm bảo optimal SLP. |
| [Li et al., Hyperband, JMLR 18(185), 2018](https://jmlr.org/papers/v18/16-558.html) | Early stopping, resource allocation qua các brackets. | Dùng ý tưởng hedge fidelity: một bracket coverage rộng và audit/rescue cho slow starters. Không cần random-search outer loop vì pool hữu hạn đã enumerate. |
| [Li et al., ASHA, MLSys 2020](https://proceedings.mlsys.org/paper_files/paper/2020/hash/a06f20b349c6cf09a6b171c71b88bbfc-Abstract.html) | Asynchronous SH giảm chờ giữa workers. | Một GPU dùng synchronous queue; nếu nhiều GPU mới dùng ASHA. ASHA không tự giảm FLOPs so với cùng allocation. |
| [Swersky et al., Freeze-Thaw BO, 2014](https://arxiv.org/abs/1406.3896); [Rakotoarison et al., In-Context Freeze-Thaw BO, ICML 2024](https://proceedings.mlr.press/v235/rakotoarison24a.html) | Dùng partial learning curves để chọn pause/resume. | Optional khi có nhiều rung scores. JEPA target drift và codec/flow refit làm curve không trơn; không extrapolate raw JEPA loss, không dùng pretrained PFN như oracle. |
| [Domhan et al., IJCAI 2015](https://ijcai.org/proceedings/2015/487) | Learning-curve extrapolation để dừng sớm. | Chỉ dùng score cùng định nghĩa qua rungs, kiểm tra rank inversion. |
| [Yu et al., Evaluating the Search Phase of NAS, ICLR 2020](https://arxiv.org/abs/1902.08142); [How to Train Your Super-Net, 2020](https://arxiv.org/abs/2003.04276) | Weight-sharing rankings có thể sai lệch so với independent evaluation. | Cảnh báo gián tiếp cho checkpoint forking; không phải nghiên cứu masking. Shared reference chỉ là diagnostic/warm-start condition, không thay independent pilots. |

Các công thức GCS/GCR, virtual update và proxies đã được trình bày ở file07 §4. V4 giữ nguyên định nghĩa khoa học, mở rộng coverage. PCGrad và Auto-Lambda chỉ là ablation riêng để phân tích interference/weighting sau khi quan sát negative transfer, không tự động chỉnh gradient trong search. CKA là diagnostic optional, không cần chạy mọi pair representation comparison để sàng lọc.

## 2. Lock Method C và protocol data/eval

### 2.1 Data contract

- SOKE SMPL-X PGT, PHOENIX-2014T 25 FPS **native** từ raw fit, không upsample bản 20 rồi gọi native. Audit 7,092 train/519 dev/642 test theo historical run; verify lại IDs, 4 train clip chênh original. CSL-Daily theo loader/cadence thực; How2Sign source >24 FPS theo rule SOKE. Chỉ pretrain train splits, no face stream.
- Input 40 manual rotation joints (10 body, 15 LH, 15 RH), 6D physical rotation → train normalization. `[B,T,40,6]`, patch 2 → `[B,K,40,192]`. Head/neck rotation thuộc manual adapter; jaw/expression bỏ. Không dùng velocity/FK làm input core. Mask raw source trước patch embedding, all 6 channels; padding/invalid excluded. Thời lượng mask theo seconds, round patch. Không lẫn `R` mask và rotation notation.
- Khóa cùng data order, seed17, crop schedule native 64/96/128/192 frames (hoặc 80/120/160/240 nếu chọn physical-duration match; không trộn), valid frame exposure, microbatch, effective batch32, AdamW, warmup, LR/EMA schedule. Bắt buộc gradient/padding/hidden mutation unit tests. No family ID or head-specific params nếu không có trong locked backbone. Mỗi sample một mask family; không union nhiều masks trong cùng view.
- Mask valid `A`, artificial hidden `M`; context `O=A & ~M`, target `S=A & M`; minimum visible fraction 20%, no empty target. Dense encoder, cùng predictor target indices. Mỗi family loss mean per target channel/slot then mean per sample. Fallback log requested/effective type, use same rule per family/candidate. Do not drop samples conditional on winning mask.
- PHOENIX-only để search nhanh, sau đó union confirmation 3 corpora với cùng sampling policy trong mỗi configuration. Nếu claim shared multilingual ranking, repeat all core candidates at union pilot fidelity; PHOENIX result một mình không đủ. Test never used for selection.

### 2.2 Architecture/recipe freeze

| Stage | Contract Method C |
|---|---|
| JEPA | Articulator stems, width192, 2 local+4 global factorized spatio-temporal blocks, 6 heads; predictor width128 3 blocks 4 heads; EMA teacher same architecture. Keep resolved target norm, graph bias and all implementation details. |
| Codec | Freeze selected EMA E; H[K,40,192] → 3×64D per patch; same compressor and decoder w192 2 local+2 global, rotation/FK losses from resolved recipe. No skip. Train fresh per encoder snapshot. |
| C3 | Default OFF throughout search; only enable for all compared finalists if seed17 diagnostics show value with generated Z. |
| Flow | Same w384/8 blocks/8 heads, frozen mBART-large-cc25; fixed conditional dropout, duration interface, noise and train-only stats. Flow refit for each codec, no sharing across incompatible coordinates. |
| Duration | Native benchmark frames, frozen text head shared per dataset/recipe, predicted main and oracle diagnostic. Train once. |

C1 full cap80k, codec cap50k, flow cap40k from file03/07 (subject to repair lock). Warmup 2k, base LR2e-4, global EMA and LR schedule parameterized by common max80k, not restarted/decayed to zero at rung6k. Same optimizer, RNG, data iterator, scheduler, EMA and scaler on resume. Prefix checkpoint must be equivalent to standalone training at same step. No dynamic LR/EMA tweak per candidate. Fixed effective update counts; additionally report valid frames, actual GPU hours, FLOPs if available. Early-stop full training rule identical and validated on dev; for screening use fixed rung endpoints, do not select best raw EMA loss across different teacher trajectories.

Before launching 32 configs, perform existing D0–D5 in file03/07 (codec oracle, 4k vs late teacher probe, caption shuffle, duration, C3, C4). Seed17 CSV: C1 raw loss best 4k but same-position variance/real-vs-shuffled gap increase until 80k; target drift prevents direct checkpoint ranking. C4 clear train/dev MSE divergence after 26k. Historical results not proof masks failed. Fix major shared bottleneck once then lock. If recipe changes mid-search, old candidate ranks tagged invalid for new recipe; rerun common comparison, not mix.

### 2.3 SOKE evaluation contract

Read uploaded `SOKE_EVALUATION_PROTOCOL.md` §1–5 and file03 §1.2. Preserve native PHOENIX 25fps. For official-reference length, follow pinned upstream loader min40/max400 via integer linspace and otherwise center crop multiple4. This rule is not physical resampling; use physical timestamps for dynamics separately. Prediction no reference crop or GT duration except tagged oracle. Export 133D: manual 120 axis-angle + raw zero jaw3/expression10 (then apply released normalization). Reference retains original expressions; neutral-neutral diagnostic separately. SMPL-X neutral fixed SOKE beta, correct hand_mean; 12 body/21 each hand. JPE pelvis/wrist translation, PA per frame pair similarity, independent region DTW **summed path cost** averaged clips, hands averaged. Both full-skeleton and upper-body-only PA reported, parity tests on train/dev fixtures, not use test to tune. `PA_body_ua` operational comparator until Table1 convention verified. Official SOKE BLEU scorer unverified: null, internal scorer separate fixed train-only and GT ceiling. No semantics claim from DTW alone. Keep exact same sampler, noise keyed by clip ID not text, predicted length, face protocol, eval IDs across candidates. Cheap Euler5/Heun10 sampler only after rank calibration vs Heun25; if unclear use Heun25 everywhere (historical full test eval ~392 seconds, often cheaper than retraining). Cache reference FK once. Final SOKE report on full dev/locked test, no choosing winners based on test. Dataset-specific semantic scorer if available.

## 3. Candidate coverage: explicitly enumerate, not hand-pick

### 3.1 Core registry: 32 configurations

From file07: J = whole-joint trajectory (8–12 of 40 stratified); H = HAM (Hs70% partial-span finger chains + F30% full trajectory, fixed internal mixture); C = `C_h` hand-only CAM (15 finger joints, .20–.50 crop, wrist/body remains); W = WAM (wrist / elbow+wrist / shoulder+elbow+wrist, .20–.50 crop); T = TBM (all 40, .2–.4/.5–.8/.9–1.5s, clamped, context both ends). R = random joint-patch matched global count/part distributions per audited convention. For core R-only use a fixed global histogram defined by REF5 draws, not changed per comparator. Pairwise placement comparisons get separate matched R if needed. Old CAM includes W, so not identical to C here. Freeze definitions including short crop fallback; report actual masks not just names. No background R5 in core. Equal sampling conditional on family: each of K active gets 1/K. Sampling probability not mask ratio.

| Cardinality | N | Config IDs (C denotes C_h) |
|---:|---:|---|
| 1 | 5 | J, H, C, W, T |
| 2 | 10 | JH, JC, JW, JT, HC, HW, HT, CW, CT, WT |
| 3 | 10 | JHC, JHW, JHT, JCW, JCT, JWT, HCW, HCT, HWT, CWT |
| 4 | 5 | JHCW, JHCT, JHWT, JCWT, HCWT |
| 5 | 1 | JHCWT (= REF5) |
| Control | 1 | R-only |
| Total | 32 | Every config gets independent 6k SSL + cheap codec + cheap generation. |

REF5 serves dual roles: common trajectory for affinity and legitimate independent 5-family candidate. Its first6k checkpoint evaluated on exactly same rung as others. If continue to12k early for measurement, count budget and don't use12k performance for ranking against6k. R is comparator not automatically in mixtures. A separate random frozen encoder/codec and raw-pose FM are diagnostic/reference runs, not among 32.

Generate registry programmatically, no manual typo or lost subset:

```python
from itertools import combinations
F = ('J','H','C','W','T')
core = [dict(id='CORE-'+'-'.join(s), families=s,
             probs={i:1/len(s) for i in s})
        for k in range(1,len(F)+1) for s in combinations(F,k)]
core.append(dict(id='R-only',families=('R',),probs={'R':1.0}))
assert len(core)==32 and len({c['id'] for c in core})==32
```

Persist actual resolved family configs and hash (policy, data, backbone, objective, RNG protocol, budgets). Group order irrelevant for per-sample mixture but RNG implementation fixed. Enumerating all subsets covers *equal mixtures*, not weight optimization. Only after finalists evaluate small mixture weight sensitivity (e.g. two-mask 25/75,50/50,75/25; triples increase one family to .5 others .25). Those are different arms, matched controls; no blanket optimal weights claim.

### 3.2 All previously named candidates must remain in registry

No loss of earlier work. Import exact v2 policies, not aliases to equal mixtures. C0–C8 from file03 §2.2 (C means old mixed CAM here):

| ID | Weights (%) | Required controls |
|---|---|---|
| C0 | H30 C25 S25 B15 R5 | C1/C2/C3; sign-aware only if verified boundaries |
| C1 | H30 C25 S0 25 B0 15 R5 | C0 |
| C2 | H30 C25 S25 B0 15 R5 | C1 |
| C3 | H30 C25 S0 25 B15 R5 | C1 |
| C4 | H30 C25 T40 R5 | equal HCT is different policy |
| C5 | Hs30 F25 T40 R5 | Hs,F single variants; Hs+F compound |
| C6 | J55 T40 R5 | J95/T95; equal JT different |
| C7 | H30 W25 T40 R5 | equal HWT different |
| C8 | H30 C25 E(T)40 R5 | C4 (same TBM geometry, energy placement) |

File06 exact extension registry: X01-U/M, X02-U/K, X03-A/B/UA/UB, X04-C/C0/L, X05-G0/G, X06-F0/F, X07-Gap/Gap0, X08-00/10/01/11, X09/X09-R5 optional original variants; use exact table §7.1/7.2 including J-based replacements, label alternative rows rather than silently overwrite. Hs, F, C legacy, Cs, Cl, Cs0, Uj, Mj, KA, KB, K0A/K0B, G0/Gnear, FA/FI/FG and matched controls, S/S0/B/B0, E(T) are concrete primitive distributions or aliases. Register each requested/effective policy and control. C0/C1/etc need original ratio and fallback; no pretend identical to native historical run. Import J95/T95 as matched legacy controls and Hs/F/C legacy singles if claiming their subset effects.

For ALL these registered, eligible arms: L0 signal coverage, exact virtual group measure when possible, fixed no-train mask audit. At least one actual short fork per eligible named legacy/extension in broad mode (§5.3) to avoid excluding on intuition. If desired independent 6k pilot for every named policy as well, use same L1 procedure and add count to budget. **Do not conflate L0/fork with standalone downstream validation.** Invalid/redundant arms may be skipped only with explicit reason (e.g. no FAST alignment; identical mask law and target by construction). Similar but nonidentical distributions aren't proof of redundancy. For FAST conditional arms: if cannot validate segmentation alignment/licensing/overlap, tag BLOCKED; do not silently replace with KIN then claim tested FAST. C0–C3 event variant only with label. Gnear vs G0 must change true mask law and source dependency. No GRM-E, face, scalar rot6 masking; excluded by representation/scope/leakage, not empirically bad. Fallback eligibility can be measured separately from actual requested distribution.

### 3.3 Optional expanded search: 8 families, exhaustive signals and fork coverage

If scope should cover new strategies in file06 simultaneously, predefine **Extended8 = J,H,C,W,T,Mj,KA,KB**. Mj is motion-aware joint-patch selection, KA masks kinematic anchors, KB masks in-between with anchors visible. They are distinct **policies**; not guaranteed independent geometries. Uj/K0A/K0B are matched controls, not additional primitive axes unless separate research question. Candidate group A+B uses alternating policies, never union. Same native fps and mask validity. Max group size4 matches original 2–4 mask question. Enumerate all 162 nonempty 1–4 subsets (8+28+56+70). 30 are already in core. There are 132 additional groups; R and REF5 outside this count. Full 8-group reference REF8 (separate) is necessary for shared trajectory of extra families; may reuse REF5 as supplemental checkpoint but not same trajectory. If choose Gnear as ninth after no-train audit, 9+36+84+126=255; 93 additional vs 162. FAST-specific group search separate if eligible; mixing KIN and FAST metadata may confound coverage and supervision. All nonempty subsets unrestricted for 8 families would be 255 (not same as max4 with 9); don't call max4 exhaustive of size5–8.

For every 162 group calculate signals (Gram + selected/full exact group virtuals depending budget; count coverage). In broad mode also one short fork per group, then train independent L1 pilot for promising, discordant, random audit, and matched controls. If user requires **standalone generated-motion scores for all 162**, use independent 6k+codec+flow per group, not fork substitute: cost roughly five times 32-core initial sweep; report clearly and choose budget. All possible grouping search grows combinatorially; no free exhaustive full confirmation. Matched controls for Mj/KA/KB in promoted groups: replace each targeted slot with Uj/K0A/K0B, same p/geometry/eligibility/part counts, plus parent with slot omitted/renormalized. If studying all A/B awareness interactions, four-cell factorial at fixed background. Group chosen with Mj could be beneficial due geometry rather than motion-aware placement; these controls matter. To avoid expanding on redundant GRM, test Gnear only if truly different mask law, then G0. Keep file06 candidate IDs and exact weights separate from Extended8 equal-mixture IDs.

## 4. L0 — Full signal measurement, without training every group to convergence

### 4.1 Common checkpoints and actual measurement

First run REF5 from same random init, 80k schedule, save 2k/4k/6k; if budget, 12k (included as one protected rung2 arm or charge extra). Use same underlying B, independently drawn masks, fixed RNG and valid examples; 16 measurement batches per checkpoint, 2 mask draws if feasible. Add independent train-heldout/dev_screen batch B' for held-out direction. If eligibility differs, measure on common intersection and report n, plus intention-to-treat fallback on real training distribution. On reference trajectory compute each family gradient once per B, separately compute eval gradients and downstream proxy grads on B'. Use FP32 accumulation (AMP unscale); fixed ordered shared online encoder params, no teacher/predictor parameter updates. Also optionally compute shared encoder+predictor diagnostic as separate parameter subset; not mix. Cache teacher clean targets once per B and B'. No stochastic changes during virtual updates; `eval()` but autograd enabled. Keep teacher, buffers and optimizer unchanged. Save full online/EMA, predictor state and RNG checksums before/after. Measure reference checkpoints at same steps for all families; repeat on independent candidate trajectories for promoted/discordant ones, not conflate reference with actual training.

Per snapshot/batch:

- `g_i=grad_theta L_i(B)`; `h_j=grad_theta L_j(B')` using same target conventions. GCS = dot(g_i,g_j)/(norms); GCR = fraction negative cosine; near-zero norms NA, store denominator and counts. Mean/worst per group, layer-wise optional. Norm weighted by p_i; dot and magnitude imbalance. Do not sum highly correlated diagnostics into score.
- `K_ij=g_i^T g_j`, `Kval_ji=h_j^T g_i`. For every p: `g_S=sum_i p_i*g_i`, `norm²=p^T K p`; predicted own/incoming update `Kval @ p`. For cross-only update on target i, use renormalized p excluding i. Single has no incoming affinity, NA not 0. Scale by positive loss and eta for first-order relative improvement: `a_ji=eta*Kval_ji/L_j`. Compute per batch then average, not ratio of averages. TAG original same B; held-out B' variant clearly labeled. For data-dependent placement, compare mask-only/shuffle input to test shortcut, do not provide saliency scores or raw pose target to encoder.
- Exact finite update `theta'=theta-eta*g_S`, evaluate loss_j on identical B' mask/target before and after; `A(S→j)=1-L_j(theta')/L_j(theta)`. Use one positive common eta (lock based on reference scale) and optionally equal-update-norm control (separate). For SGD virtual update not same as AdamW training, optional cloned optimizer step with state on few diagnostics. Measure all j including outside S to detect specialization, and all S\i→i for incoming; do not interpret self-inclusion as transfer.

**Direct subset coverage:** 5 families → 31 nonempty group updates; with one common fixed bank, computing A(S→j) for all S and all 5 j needs 155 post-update SSL forwards (plus baseline), not 31 training runs. Each leave-one-out direction can reuse the already computed row for subset S\i; no duplicate virtual SGD. At 3 checkpoints × 4 smaller fixed B/B' batches = 1,860 post-update SSL eval forwards, plus initial gradients/heads. Run all groups at this smaller bank, pairwise and Gram on larger 16-batch bank. Choose fixed smaller microbatch (e.g. 4–8) after memory test; report high variance. R adds one update row and optional R eval column; no need to multiply total by 32 training passes. Extension with 162 groups and 8 target families = 1,296 forwards **per measurement batch**; first-order all, exact can be scheduled across groups/checkpoints with a fixed bank, not necessarily run full 16 draws all groups; default exact all groups on 2 snapshots ×2 batches if affordable, otherwise log exact coverage and never label first-order as exact. Stream one parameter copy at a time; never materialize all virtual models simultaneously. Time first measurement bank and cap overhead (e.g. target ≤15% initial SSL+pilot budget, proposed; adjust batches globally if needed).

### 4.2 Downstream proxies: all groups, but not actual generation gradient

JEPA+RAE freezes encoder at stage2 and uses detached/cached latents for C4. True C4 velocity MSE has no normal path back to encoder, and moving latent targets changes the task/coordinates. Do **not** use zero gradient as evidence of no SLP benefit or force autograd through cached target and call it real end-to-end alignment.

Fit fixed lightweight proxy heads on clean **online encoder** representations from train, with separate held-out validation; same head capacity/fit budget at each common checkpoint. Geometric head predicts local rotations/handshape/wrist location/orientation/bimanual and velocity, differentiable FK if used. Text-motion retrieval proxy uses frozen text features, fixed pooling, language-aware contrastive objective, no dev labels for fitting. For DGA on online gradient, the head must be trained on online features, not teacher features; to assess deployable frozen EMA quality separately fit same architecture on teacher. Head frozen during measurement; probe input gradients allowed; no update to encoder outside virtual step. Use same B' captions/noise across all groups, positive loss denominators. Compute `g_D` for geo/text and all groups `cos(g_S,g_D)`, dot, exact loss change via same virtual theta' for every core S. Mark unavailable if no reliable text proxy. Caption shuffling and untrained head baseline to confirm head usefulness. Report proxy metrics separately; proxy alignment cannot guarantee generation. In reference checkpoint measurement use same heads across groups; on independent checkpoints retrain heads identically rather than compare different head quality. No proxy head is used in pure JEPA SSL training. Selection task-aware because text labels used at downstream validation, not annotation-free overall.

### 4.3 Rank and calibration of signals

Store all raw signal matrices, per checkpoint, per dataset, layer optionally. For every group record group mean/worst GCS and GCR, weighted norms, incoming TAG mean/worst, exact whole-group and cross-only affinity, geo/text alignment and virtual improvement. Use first-order score as diagnostic, not gate. Rank within cardinality (singles NA on incoming) and log comparison to full-group. No universal threshold (GCS>0, GCR<.5 etc) for success. Use file07 scheduling rank if needed, but only order queue: priority high predicted downstream, then low/discordant, then mid; interleave sizes to avoid chronological bias. All 32 eventually reach L1. Evaluate rank validity after actual pilot via Spearman/Kendall, top-k recall, observed regret, sign accuracy (only resolved positive/negative cases), uncertainty. Correlation on measured pool not independent observations: groups share parents and masks. Small n means no claim general predictor. Do not train ETAP/MTG-Net on same 32 then report in-sample accuracy as validation.

## 5. L1 — Every core candidate gets real independent training

### 5.1 Calibration before expensive sweep

Use REF5 and 3–5 independent anchors (e.g. J, H, T, HCW or another stratified mixed group; these are **not** privileged winners). All anchors count toward 32, do not add duplicate runs. Include low/mid/high predicted affinity when selecting pilot calibration mixed candidates. At 2k/4k/6k, compare health, frozen teacher probes, full-H oracle, compact codec reconstruction; run cheap flow at6k. If teacher near-constant across many clips or codec/flow has not started learning, do not rank by noise. Increase minimum rung to8k/12k for all, or first fix shared pipeline. Do not set a cutoff that discards a single valid candidate because its pretext loss is higher. Pilot capacity identical to main wherever possible. Changing backbone width/latent dim or dataset fraction can alter rank; primary fidelity axis should be number of updates, not architecture, masking geometry, input FPS, or language. Use full PHOENIX train distribution at all rungs; only crop lengths fixed for SSL, full paired clips for downstream. Fixed common dev_screen 128 stratified by length/source/signer where possible; dev_confirm remainder ~391, locked. Small evaluation subset for speed only; full dev after locks, no iterative tuning on test. Use same dev clip IDs for all candidates. Train probes on fixed train subset stratified by same rule. A comparison at low fidelity is an actual low-fidelity experiment, not an extrapolated full-budget result.

### 5.2 Independent training steps (Method C)

For each of 32, initialize the online encoder, EMA teacher, predictor, optimizer from same seed17 initialization recipe (not from REF5 weights). Mask sampling differs, nothing else. Train6k steps, save2k/4k/6k, fixed full schedule. At6k freeze teacher and proceed:

1. **Health + frozen probes**: clean H; same-position across-clips variance, effective rank (not a universal cutoff), context shuffle vs constant predictor, probe train-only fits and held-out errors. Ridge probes rotation/FK handshape, wrist location/orientation, relative hand distance and velocity; compare to random frozen encoder. Fit on same samples, λ selection same procedure, no use dev for fit. Save results at2/4/6k (cheap when cached); health failure triggered only by actual NaN, leakage, numerical invalidity or persistently near-constant representation + failed probe, not raw JEPA loss. Diagnose and rerun failed config under common repaired pipeline; do not silently exclude. Use full-H decoder diagnostic for anchors/all if storage affordable, else whenever compact reconstruction poor. Frozen linear probe is not definitive information-loss test.
2. **Compact codec**: fresh identical compressor/decoder, 4k updates on full train distribution; frozen E, same geometric losses, no C3. Evaluate oracle decode from actual clean H→Z with reference-compatible length; use framewise rotation/FK, exact summed SOKE DTW and native dynamics separately. Inspect reconstruction and latent covariance/std floor. Choose fixed rung checkpoint, not best based on test. If teacher changes, this codec invalid; train new one. If keeping same teacher and codec, resume identical codec schedule. Fixed decoder normalization/stats; no GT skip.
3. **Cheap flow**: encode train/validation clean clips with chosen frozen E/C, cache normalized posterior/latents in FP32 or validated precision; stats only train. Fresh same generator initialization, 6k updates, full train corpus, common frozen mBART token features and shared duration head. No flow sharing across latent spaces even if dimensions match. Save 2k/4k/6k and dev noise/time MSE diagnostics. Generate actual motion on dev_screen with predicted duration, common seed/noise and same sampler; run oracle length and shuffled captions on fixed subset (same noise, same length). Score primary E_geo and guards. Use full Heun25 by default if fast enough; cheap solver rank check before using smaller NFE. If encoder/codec or text cache changed, key invalidation and fresh flow required.
4. Store per-clip metrics, actual GPU time, mask counts/ratio, stage loss curves, exact evaluation manifest, model/hash. Every core row must have `L1_GENERATED` or `FAILED/BLOCKED` with reason. Do not replace missing results with 0, affinity score, or historical 20fps row. At completion, compute actual same-rung single-vs-mix gains and marginal contrasts for all groups; all core subsets exist at this rung, so no missing parent comparisons.

This is the main coverage guarantee: 32 independent trained representations and generation outputs, rather than testing 5 chosen pairs. 31 nonempty subsets include all five, not only 25 multi-masks through cardinality4. Stop only after every eligible arm completed L1. A healthy but worse candidate remains measured and eligible for audit/rescue.

### 5.3 Optional very broad warm-start fork (legacy/extension and Extended8)

A common trained checkpoint alone evaluated on clean input cannot distinguish different hypothetical mask mixtures: same E produces identical clean H. Need at least some candidate-specific updates. For each additional registered group (or every 162 Extended8 group), use copy of common REF8/appropriate reference at fixed 6k (for legacy/extra families reference must include their eligible distributions or use REF5 explicitly as biased starting point). Fork independently for **512–1,024** updates (lock 1k initial), full online+predictor+EMA state cloned; reset optimizer moments for all forks, same branch LR/EMA schedule and batches. Include reference-policy continuation and selected independent-trained core comparators for calibration; no branch inherits another branch. Evaluate same fixed clean probes and optional 500–1k codec probe; if want generation for every fork, train a *new* cheap codec+flow per fork, otherwise explicitly label no generated result. Use teacher target drift guards and record update magnitude. This estimates *local adaptation from a shared initialization*, not standalone mask transfer; old reference already saw masks excluded in each fork. Warm-start rankings may favor similar reference mixtures and miss late-developing specialization; analog warning from weight-sharing NAS. Do not use fork result for final transfer claims. All core candidates still have independent pilots. For broad mode: run every eligible named policy at least fork, not only attractive ones; additionally promote independently trained matched pairs in each extension family, one low/random/discordant audit and best predicted groups. If budget limited, use just L0 for extras and report exactly which did not get fork. If user wants actual standalone low-fidelity generation for **every** expanded group, remove forks as replacement and run independent 6k/4k/6k on all; §8 budget formula. No procedure can guarantee coverage of unlimited hyperparameter variants for finite time.

## 6. Multi-fidelity scheduler — coverage-preserving modified Successive Halving

### 6.1 Default balanced schedule (counts are soft; closure may add runs)

| Rung | Arms nominal | SSL cumulative per arm | Fresh codec budget | Fresh flow budget | Evidence |
|---|---:|---:|---:|---:|---|
| L1 | 32 | 6k | 4k | 6k | Actual generation and full subset comparisons at low fidelity |
| L2 | 16 | 12k | 6k | 8k | Rank stability, rescues, calibrated signals |
| L3 | 8 | 24k | 10k | 12k | Stronger representation and generation |
| L4 | 4 | 48k | 20k | 20k | Near-full validation, uncertainty |
| L5 | 2 | 80k | up to50k | up to40k | Final recipe; same guardrails; add baselines/parents |

All rungs use actual generated metrics, same predicted length and dev_screen. Full-H/compact oracle at each promoted checkpoint; low-fidelity stage budgets may underestimate slow codecs/flows; compare rank stability after increase. If head budget too low on all configs (e.g. no caption sensitivity), increase that stage for all before pruning SSL. A generator pilot failure across all configs is shared bottleneck, not reason to discard all masks. At L5 use fixed early-stopping rule from file03 on dev, and final checkpoints selected by predeclared geometric score/guards, not EMA raw loss. Continue from exact SSL prefix only. Because teacher changes at every SSL rung, codec and flow are normally trained **fresh** (budget accounts for it). Exception: if deliberately hold encoder checkpoint fixed and only increase downstream budget, codec and flow can resume if their input coordinates unchanged; if compressor changes, flow cache invalid even when shape same. Keep two fidelity axes distinct in logs: encoder updates vs codec/flow updates. To isolate which axis changes ranking, run two-stage checks on audit panel (same teacher, deeper codec/flow; same fixed downstream budget with deeper SSL). Do not assume rank improvement due solely to SSL.

### 6.2 Score and guardrails

Use file07 definition unchanged (lower better):

`E_geo(S,r) = .45 ln(JPE_hand/J_hand) + .25 ln(JPE_body/J_body) + .20 ln(PA_hand/J_PAhand) + .10 ln(PA_body_ua/J_PAbody_ua)`.

J is same-rung reference and trained/evaluated at every rung where score is used. Positive baseline denominators, same clips/metric/length protocol. `Q=-E_geo` (higher better), geometric relative improvement vs J = `100*(1-exp(E_geo))`. This is research selection index, not official SOKE metric. All four original metrics report separately; PA full-skeleton additional, plus native wrist/fingertip/hand-relative geometry, path-normalized DTW and duration MAE/bias. Macro-average across corpora if union, baseline ratios per corpus first. For ranking within rung, using same positive reference contributes only a common constant to logs; if J temporarily unavailable, rank by weighted logs of raw metrics and mark missing reference (train J before claiming transfer). Do not compare E_geo at different rungs as absolute performance unless using fixed anchor reference or raw metrics. For learning curves/rank comparisons use raw weighted logs, with reference always same rung for relative gains. Do not mix geometry and gradients into composite selection. Guardrails (predeclared v2): 100% finite outputs, no motion collapse; individual body/hand JPE not >5% worse vs matched J without declared tradeoff; speed/accel ratio .70–1.30 **diagnostic** not proof, paired velocity/accel & timing/static signs; fixed internal BLEU-4 not >1 point lower if reliable scorer available. Apply same rule to every arm. At short rungs guardrail violations other than validity do not automatically permanently discard (all may be immature); use as flags and retain recovery arm if needed. If no valid semantics scorer, winner **geometry-only provisional**. Caption shuffle failure must be investigated; use paired same noise/oracle T, fixed negative caption within language/length bin. No use test to define thresholds. Sensitivity to weighting and guardrails report, not choose favorable scoring after seeing test.

### 6.3 Promotion with uncertainty and coverage (not just top half)

At L1 evaluate all before promotion, except REF5 pretraining order. At each rung use paired clip/source bootstrap (2,000 resamples) to estimate confidence intervals for Q differences and rank uncertainty. Resample same indices across candidates, recompute metric aggregates/score, not treat frames as independent. Bootstrap captures evaluation sample variability conditional on trained weights, **not seed or future training variance**. Record seed17 only for screen. Set practical threshold δ=log(1.02) for ~2% multiplicative error improvement; this is initial research convention, calibrate/lock before new results. If rank intervals overlap cutoff or improvement slope strong, prioritize rescue. Slow-start uncertainty cannot be inferred from bootstrap alone.

Nominal L2 (16 arms):
- Protect all six single-mask baselines (J,H,C,W,T,R) for first promotion, plus REF5 if reference measurement at12k is needed. These are not counted as extra beyond16. This gives same-rung parent comparisons for pairs. Reserve up to9 remaining slots (8 if REF5 protected).
- Fill remaining slots approximately 60% by best actual generated Q with guards, 20% by uncertain/learning-curve improving or affinity-vs-generation discordant, 20% by stratified random audit of candidates outside top; at least one eligible pair, triple and quadruple not already represented if possible. Use deterministic tie-break/hash and seed for random audit; publish inclusion reason and probability where applicable. No default preference for HCT/HWT over unseen group. If all top groups same size, keep size diversity for predictor calibration. If ties/uncertainty cross boundary, increase slots within budget or flag unresolved. Reserve one low-rank arm even if seemingly negative to test early false negatives, unless invalid data or hard failure.

L3 (8) and L4 (4): protect J and required immediate subset parents/best constituent for top hypothesis; use actual generation ranking, uncertainty, best-of-size and at least one audit/rescue slot where capacity allows. If all needed parents don't fit, either expand count (budget add) or limit the claim explicitly. Never compare a 24k group to a 6k constituent and call it positive transfer. Maintain required comparison closure at *same fidelity*: for best group S, train all its singles and all immediate subsets to same rung if claiming outperform all; otherwise state exactly which comparisons measured and which NA. To claim 4-mask group better than all smaller groups globally requires all relevant groups at same fidelity, not just its own immediate subsets. L5 nominal 2 includes best structured and J reference (or two finalists plus J outside count); add best constituent and parent(s) that differ from J for confirmatory contrasts, plus random/no-SSL reference if claiming superiority vs them. In practice 3–6 final runs often needed for a specific transfer claim. Multiple training seeds 17/29/43, same data split/initialization scheme and fixed sampler. Avoid adding all closure arms blindly for every candidate at full budget; choose primary contrasts before confirming and report missing rest. For small number of training seeds, report per-seed paired differences, mean/std and modest inference, not clip CI as evidence of seed reproducibility.

### 6.4 Verify that halving works on this task; do not eliminate late winners blindly

After L2, evaluate rank agreement L1→L2 on a **stratified audit panel** (high/mid/low initial scores and different cardinalities; protected baselines help). Need e.g. ≥8 arms with both levels before using rank statistics as decision evidence. Panel selected before seeing high-fidelity results; selection biases estimate, report sampling. Compute Spearman, Kendall, top-k retention and false-pruning examples using observed pool. Distinguish (a) signal→L1, (b) L1→L2, (c) L2→L3, (d) low solver→full solver. Do not overinterpret n small, dependent groups. As provisional conservative trigger: if rank rho<.6, multiple inversions near cutoff, or an audit arm from lower half becomes best/within δ, **widen next rung/rescue other similar arms**, extend min fidelity or improve downstream probe, do not rigidly halve. A high rho alone does not ensure no best-candidate inversion, check top-k recall and practical regret. If uncertain/no stable rankings, keep all arms to12k if affordable or report that selected winner is best observed among promoted candidates only. Do not claim lower candidates genuinely bad at full budget. Under fixed wall-clock cap, stop adding extra runs transparently and label unresolved.

Optional small residual surrogate (ETAP intuition, not reproduction): after ≥15–20 actual groups, model `Q` or Δ-best at same rung using fixed features [size, indicators, incoming TAG, proxy loss changes, probe, previous-rung generation Q]; regularized ridge or shallow tree, grouped CV holding out combinations (avoid same subset at different rungs leaking), compare against simpler score and random/size-only baselines. Predict uncertainty conservatively and use it only to order additional experiments. Train on dev_screen labels, not test. With 32 fully observed L1 groups, not necessary to predict L1 missing; useful for Extended8 or higher rungs with calibration. No need fit neural ETAP or MTG-Net with tiny group count. Do not infer true synergy from surrogate-predicted group values. For expanded arms, acquisition priority can alternate best predicted Q, high uncertainty and random/undercovered cardinalities, with measured matched controls. Store prediction timestamp/version before labels become available. Never feed later-rung metrics to predictor intended for earlier rung.

## 7. Actual transfer and higher-order interaction — complete low-fidelity map

At L1 all core subsets have Q; compute comparisons across all rather than only P-JT/P-HC/P-HW. For each metric separately use higher-better orientation (`Q=-E_geo`, for error metrics negative or log ratio with same reference), report original metrics. For S size≥2:

- `Δ_i(S)=Q(S)-Q({i})` all constituent singles, `Δ_best(S)=Q(S)-max_i Q({i})`, plus vs global best single locked on same dev. Positive group vs mean singles is weaker than beating best. Report both best constituent and global strongest baseline; multi-mask can outperform each of its own singles yet not J.
- `MC(i|S\i)=Q(S)-Q(S\i)` for each member; all immediate parents at L1. Pair counts 10×2=20 directed additions, triples10×3=30, quadruples5×4=20, REF5×5=5 →75 immediate nonempty-parent edges. All 75 computable at same rung without extra training. 5 single vs no-pretraining optional separate baseline, not included. Report missing parent at higher rungs instead of extrapolating.
- Pair interaction on a common nonempty background B: `I(i,j|B)=Q(B∪{i,j})-Q(B∪{i})-Q(B∪{j})+Q(B)`; e.g. B=J, i=H,j=T. This uses four equal-mixture configs; reflects both composition and dilution of weights as size changes, not pure factorial independent contribution. To isolate awareness interaction use fixed probability slots matched random/aware (file06 X08 or C0–C3); those contrasts have more direct causal interpretation under controls. No empty-set masked SSL unless define separate no-pretrain or clean AE, and do not use inconsistent Q. If group beats all parents, evidence of complementarity under fixed budget, not proof each objective intrinsically independent. Negative marginal in one background does not imply mask universally harmful. If need Shapley-like summary, use only measured subset gains with explicit baseline/size weights, not necessary for selecting one group.

Classification (same-rung observed): for paired difference G and interval [l,u], choose δ predeclared (2% log-score for Q, metric-specific practical thresholds for original metrics). `positive` if l>δ and guards acceptable; `negative` if u<−δ relative to named comparator; `practically equivalent` only if entire CI within [−δ,δ] (conditional evaluation uncertainty); `uncertain` otherwise. At single training seed use label `pilot_positive` etc, no seed-general claim. Group can be positive vs J and negative vs best constituent on different metrics; preserve direction and comparator. Use paired bootstrap of difference including best-of-constituents selection uncertainty (compute max within each bootstrap or preselect baseline on independent dev), and multi-seed confirmation. Multiple comparisons exploratory at L1; predeclare final hypotheses, use Holm or suitable correction if making many confirmatory claims. No cherry-pick best seed or worst comparison. To identify gradient conflict as cause, compare matched mask exposure or PCGrad intervention on specific group; dilution, target count, ambiguity, bottleneck and language alignment also potential causes.

### 7.1 Required result tables (generate from registry)

- `coverage.csv`: group_id, family set, exact p, requested/effective policy, legacy alias, eligibility, L0 first-order coverage, exact coverage, fork status, independent_rung, oracle/generation status, reason_not_promoted, elapsed GPUh. Denominators per scope (core32, legacy N, Extended8 162); blocked not counted as success; publish count all.
- `affinity.parquet`: checkpoint, trajectory, batch/draw, src_group, target_family/proxy, GCS/GCR aggregated, norms, first-order/exact TAG, eligibility, target count, mode, eta, seed. Also pairwise heatmaps and group incoming values. NA distinct from zero.
- `generation.csv`: candidate/rung/seed, encoder/codec/flow budgets, dev manifest hash, all SOKE metrics, E_geo/Q, raw weighted-log score, dynamics, length, caption shuffle, BLEU status, oracle metrics, valid count, FLOPs/GPUh. `per_clip` with clip ID, each metric/path length for paired bootstrap.
- `transfer_edges.csv`: rung, group, parent/constituent, comparator type, delta/CI, label, guard flags, exposure, same-protocol check. A row for every 75 edge plus all best-single contrasts at L1, 0 missing for healthy core. Higher rung missing explicit. `interaction.csv`: backgrounds and two added masks, four matched groups, I and CI.
- `signal_validation.csv`: source signal, target actual gain/score, pool inclusion rule, budget, n groups, Spearman/Kendall, top-k recall, observed regret, sign accuracy when enough resolved cases; no claim global prediction. `promotion.jsonl`: candidate ID, rung, reason, score/uncertainty, required parents, random seed, selected flag, any overrides, budget. Freeze before next-rung results.

## 8. GPU budget — realistic accounting from seed17

CSV historical C1 cumulative seconds: 6k=6840.70 (~1.90h),12k=13085.42 (~3.63h),24k=25123.17 (~6.98h),48k=40024.59 (~11.12h),80k=61338.73 (~17.04h). C2 after resume step20k (fast microbatch) 60k further updates=30768s (~.513 s/update); initial C2 20k=20837s (~1.04 s/update), first4k=5331s (~1.33 s/update). C4 6k=1121s (~.187 s/update), overall100k=18828s (~.188 s/update). C3 15k=7603s, excluded in screening. Legacy five-stage total ~38.87h/run from segment sums; current native25fps, different mask ratios/cache/recipe/length can change throughput. These are measured historical times, not promised new training times.

### 8.1 Balanced core budget (one seed, no extra closure)

| Rung | Incremental SSL updates | Fresh codec updates | Fresh flow updates |
|---|---:|---:|---:|
| 32×6k | 192k | 128k | 192k |
| 16×(12−6)k | 96k | 96k | 128k |
| 8×(24−12)k | 96k | 80k | 96k |
| 4×(48−24)k | 96k | 80k | 80k |
| 2×(80−48)k | 64k | 100k | 80k |
| Total | **544k** | **484k** | **576k** |

Compared with 32×80k=2,560k SSL updates, 78.75% fewer SSL updates under nominal schedule. No reduction claim for total runtime without including fresh codec/flow. Initial L1 all32: SSL ~60.8h; codec128k at .513s/update ~18.2h (at historical early 1.33s ~47.3h); flow192k at .187 ~10.0h. Known subtotal **~89h fast codec / ~118h slower** before affinity, probes, caching, eval, failed runs. Native benchmark again on first anchor. One GPU these are GPU-hours ≈ serial training time, not parallel wall clock. Nominal L1–L5 SSL ~143.7h using recorded rung deltas; codec484k ~69.0h at fast rate, flow576k ~30.1h, known subtotal ~243h (or ~353h if codec1.33s), plus overhead, extra baselines/closure/multiple seeds. Old 32×38.87h≈1244h full legacy comparison is illustrative and **not same recipe** (old20fps, different full caps and C3). For fair budget comparison also compute new recipe full sweep after native benchmark. Reporting savings on same quality target requires empirical validation.

If time limited, use low-fidelity **4k SSL + 2k codec + 4k flow** all32 as L1-mini (~40.7h SSL from historical 4k, ~9.1h fast codec, ~6.4h flow = ~56h before overhead). This is riskier because historical 4k teacher selection was questionable and cheap codec may not converge; use only as first observation, do not permanently discard until min6k for all or calibration establishes usable rank. Prefer6k initial under user's willingness to spend more. To increase reliability, extend every candidate to8k or12k before halving if observed rank unstable; extra budget explicitly computed, not silent. Mini rung is not equivalent to balanced schedule; if moving to6k teacher changed, refit codec/flow.

### 8.2 Additional groups / expanded options

Per independent 6k/4k/6k group historical fast subtotal ≈1.90+.57+.31=2.78h. For 132 extra Extended8 groups ≈367h plus core; all162 subsets + REF/R references ~450+ GPU-hours at pilot alone, no confirmation. This is why broad default uses all affinity and cheap candidate-specific forks rather than automatic all-independent expansion; if required, explicitly accept this cost and distribute over GPU workers. Every eligible named C/X legacy policy added independent costs ~2.78h at L1; registry dedup exact duplicates; otherwise count each. 132 extra 1k forks at early rate 1.14s/update ≈41.8h SSL only plus REF8, probes/caches, any downstream; faster not free, warm-start biased. Extension signals/virtual updates also measured cost. No end-to-end quality claim for fork-only arms. For a budget B hours, reserve affinity overhead/measurement, fixed core pilot and final comparisons first, then fill extensions by declared coverage mode. If extra budget only enough for fork L0+, do not hide lack of independent result.

### 8.3 Speed engineering without corrupting comparison

Cache train-only mBART token embeddings/masks once (frozen text); duration head once per corpus/recipe; cache SOKE reference FK keyed by asset hashes, ID and protocol. Frozen encoder H cache only active candidate, if same full clip context and crop semantics (cropping H from globally contextual encoder is **not same** as encoding cropped clip; lock full-clip codec in all arms). H is large: 7,092 clips × example average100frames /2 ×40×192×2 bytes≈5.45 GB/candidate (illustration, actual sizes from manifest), do not keep all32 resident; stream/cache chunks or recompute, compare numerical parity BF16/FP32. Latent cache much smaller, store by E+C+normalization+split hash. Do not reuse H if encoder changed; do not reuse flow if codec changed. Use FP32 physical FK and normalization as required, BF16 transformer, data RAM cache where possible, fixed length buckets and microbatch/gradient accumulation correct sample averaging. Profile data I/O, GPU utilization and effective update throughput on first pilot. Verify pad invariance, deterministic resume, no stale caches; change runtime knobs across all compared arms or log measured differences. Use fixed dev subset with cached reference geometry, vectorized parity evaluator; batch generation, use inference mode for frozen E/D (not when computing DGA). Don't cut frames by changing FPS to save compute. No architecture shrinking without separate rank calibration. Single GPU use synchronous queue; if multiple workers use ASHA with protected all-arm first rung before pruning.

## 9. Application to all methods and datasets

- **Method C first:** complete core32 L1, progressive rungs, final matched claims. Shared reference useful for measuring mask interaction, not reuse candidate SSL weights. Method B shares exact trained JEPA checkpoint when same objective/backbone/data/cadence; no duplicate SSL. Train own raw-pose FM with frozen teacher loss per checkpoint, compare B vs C as different downstream setup. If claim best mask for B, evaluate all core B pilots using reused SSL checkpoints, not assume C ranking; B pilots may be more expensive due teacher gradient through predicted pose. Can initially use representative subset only with scope label.
- **Method A (MAE)**: same core mask registry; clean sample fraction fixed as file01 (20% clean across masked candidates), clean-only AE control; actual loss reconstruction vs JEPA differs. Independent 32 AE pilots if full A coverage claim; codec trained jointly (no fresh RAE stage), generation fresh, optional decoder refinement fixed. Compare actual geometry and transfer, not raw SSL loss. MotionMaestro-SLP joint-preserving graph-temporal backbone is separate architecture condition; don't silently change compression or generator while comparing masks. If budget restricted, evaluate J/R/best+runner-up and one discordant, report no exhaustive MAE optimum.
- **SSL_SLP R1**: existing trajectory sampler joint/chain/hand mixture = strong R0N manual baseline, not same J-only. Keep original frame tokens and valid-frame target; time-varying mask [B,T,G] expand channels and velocity dependency stencil (`v_t` masked if either source hidden/invalid), no FK leakage. Manual neutral protocol vs original133D face history separate. Full registry L0 and independent pilots if claiming exhaustive R1 search. Use frame encoder width768 and original Gaussian codec, so throughput differs. R2 replaces encoder from matching Method C checkpoint via trainable adapter; retrain codec/flow (same dimensions ≠ same latent space); compare R2-J vs R2-best and R1 matched same masks to isolate architecture vs policy. Original text finetune/duration coupling means cannot share frozen text cache/duration with Method C unless explicitly frozen in new matched track. Keep native loader and SOKE eval from file04. No repository change made in v4.
- **Cross-corpus**: first PHOENIX screening not guarantee CSL/How2Sign. For efficient confirmation train union encoder on finalists and reference/parent contrasts, fit separate corpus-specific generators and native duration heads. Report each corpus plus macro-average; if claim exhaustive multilingual mask optimum, run L1 core32 again on union under same sampling, not only chosen finalists. At least one lower-ranked PHX audit in union to test rank shift. External FAST data/checkpoints subject to provenance/split audit, separate label. Dataset cadence and length protocol locked independently. Final held-out test only after model/recipe/config freeze; previous test viewed historical limitation; no additional tune based on new test.

## 10. Implementation pseudocode / configuration (proposed, not existing commands)

```yaml
search_version: v4
method: multimask_jepa_rae
scope: phoenix_native25_core5
families: [J, H, C_h, W, T]
max_group_size: 5
mixture: equal_per_sample
background_random: 0.0
controls: [R-only]
ssl_max_steps: 80000
seed_screen: 17
final_seeds: [17,29,43]
reference: J-H-C_h-W-T
reference_checkpoints: [2000,4000,6000,12000]
affinity:
  gram_batches: 16
  exact_batches: 4
  exact_core_all: true
  holdout_batch: true
  freeze_target_predictor: true
  proxy_online_heads: [geometry, text_retrieval]
rungs:
  - {n: 32, ssl: 6000, codec: 4000, flow: 6000}
  - {n: 16, ssl: 12000, codec: 6000, flow: 8000}
  - {n: 8, ssl: 24000, codec: 10000, flow: 12000}
  - {n: 4, ssl: 48000, codec: 20000, flow: 20000}
  - {n: 2, ssl: 80000, codec: 50000, flow: 40000}
promotion:
  require_all_core_l1: true
  protect_j_each_rung: true
  protect_singles_l2: true
  add_required_parent_closure: true
  rank_correlation_warning: 0.6
  practical_log_delta: 0.0198026273
  audit_fraction: 0.2
  uncertainty_fraction: 0.2
  random_audit_seed: 20261209
  allow_rescue: true
  actual_generation_required: true
legacy_policy_registry: import_v2_and_file06
extended8:
  enabled: false
  families: [J,H,C_h,W,T,Mj,KA,KB]
  max_group_size: 4
  all_first_order: true
  all_short_forks_if_broad_mode: true
  fork_updates: 1000
  independent_confirmation_required: true
eval:
  dev_screen_target_count: 128
  dev_confirm_locked: true
  native_fps: true
  predicted_duration: true
  sampler: heun25
  soke_path_cost: sum
  neutral_raw_face: true
  official_bt_if_verified: true
  test_for_selection: false
```

```python
# Abstract orchestrator; integrate actual trainer interfaces after audit.
registry = enumerate_all_core()  # 32, immutable IDs/config hashes
check_mask_contract(registry + legacy_registry)
repair_and_lock_recipe_on_dev()
ref = run_ssl(registry.ref5, stop=6000, save=[2000,4000,6000])
for theta in ref.snapshots:
    measure_all_primitives_and_groups(theta, fixed_train_eval_banks)
# Use signals only for queue order, never gate core inclusion.
active = list(registry)
for r in rungs:
    for cfg in active:
        ssl = resume_own_ssl(cfg, cumulative_steps=r.ssl)
        if not check_health(ssl):
            register_failure_and_diagnose(cfg, r)  # no silent discard
            continue
        teacher = freeze(ssl.ema)
        probe = fit_fixed_probes(teacher, train_only=True)
        codec = fit_fresh_codec(teacher, steps=r.codec)
        oracle = eval_oracle(codec, dev_screen)
        latent_cache = make_latent_cache(teacher, codec, train_stats_only=True)
        flow = fit_fresh_flow(latent_cache, steps=r.flow)
        score = generate_and_score(flow, codec, shared_duration, dev_screen)
        log_all(cfg, r, probe, oracle, score, hashes=True)
    if r.is_first:
        assert all_core_accounted_for()  # generated or documented blocked/failed
    compute_same_rung_transfer_edges()
    audit_signal_and_rung_predictive_validity()
    if r.is_last: break
    active = promote_with_audit_rescue_and_parent_closure(
        active, next_nominal_count=r.next_n, budget_remaining=budget())
    # If rank unstable, widen/rescue; if cannot afford closure, restrict claims.
lock_finalists_on_dev()
confirm_with_multiple_seeds_and_union_if_needed()
evaluate_locked_test_once()  # never inside search loop
```

## 11. Acceptance checklist / deliverables

1. Audit native pose schema/FPS, evaluation parity, target masking and no-leakage tests; resolve actual code/config vs v2 proposals. Reproduce historical diagnostics only with retained checkpoints, not fabricate absent ones.
2. Registry full 32, all 75 immediate edges at L1; log exact coverage for all registered legacy and extended policies, blocked reasons, no silently pruned pair. No weighting or geometry changes between arms.
3. L0 common trajectory measurements include exact direction on every eligible core subset; report gradient norm/magnitude, same vs held-out TAG, proxy gradients with correct online head, target normalization and context eligibility.
4. All core arms actual low-fidelity generator outputs, no ranking solely by affinity or SSL loss. Common train/val and seed; fixed sample order/noise. Full-H vs compact oracle separate, C3 optional locked. Record failures and reruns.
5. Same-fidelity comparison closure for all claimed positives/negatives; uncertainty and actual rank calibration. Preserve low-rank/discordant rescue. Use all sizes, no implicit monotonicity assumption. No global optimum claim beyond observed pool/budget.
6. Runtime ledger includes fresh downstream stages, caches/eval/probes, all failed/extra runs, ref trajectory, repeats and extended forks. Benchmark native25 throughput; report measured GPUh not only SSL updates.
7. Final results SOKE-compatible native reference, PA convention and B-T limitations explicit. Test locked. Multiple seeds/union where claim requires. Save manifest, resolved config, checkpoint hashes, predictions and per-clip scores.

**Bottom line:** With 5 core mask families, exhaust independent low-budget trials for all32 configurations and measure all direct affinities; then progressively allocate larger budgets with auditing rather than hand-picking pairs. The wider 8-family space has 162 size1–4 groups: fully enumerate/measure, optionally fork all for additional evidence, and do independent confirmation for selected groups and controls. If full low-fidelity generation coverage of this wider pool is mandatory, budget it explicitly. This balances broad coverage with real downstream evidence while preserving the distinction between estimated affinity, short-budget transfer and full-budget performance.

## 12. Chạy implementation trên PHOENIX native

Entry point `affinity_v3 exhaustive` dùng trainer và evaluator của Method C trong cùng package. Run PHOENIX dùng seed 17 cho L1–L4 và 17/29/43 cho L5. ID `REF5` là ứng viên độc lập năm mask và là trajectory chung cho L0. Phép đo named legacy/extension trên REF5 ghi rõ trajectory và eligibility. Các hàng FAST có trạng thái `BLOCKED` kèm lý do. Mặc định `extended8` và `broad_forks` tắt theo phạm vi core của §3.3 và §5.3.

```bash
python -m methods.multimask_jepa_rae.affinity_v3 policies --exhaustive
bash methods/multimask_jepa_rae/affinity_v3/run_exhaustive.sh outputs/affinity_v4_phoenix_native25_seed17
tmux capture-pane -p -t slp:affinity-v4 -S -80
python scripts/audit_affinity_v4.py outputs/affinity_v4_phoenix_native25_seed17/study
```

Supervisor lưu snapshot code, cấu hình và checksum trong thư mục job. Audit và search chạy tuần tự. Mặc định mỗi phase đợi GPU rảnh và đủ bộ nhớ trước khi bắt đầu. Chạy lại cùng lệnh để resume. Để chạy tới một phase cụ thể, truyền file cấu hình ở đối số hai và `audit`, `reference`, `calibration`, `L1`–`L5`, hoặc `forks` ở đối số ba. Có thể truyền chuỗi rỗng cho đối số hai để dùng file cấu hình đã lưu trong job. Bật `exhaustive.extended8: true` hoặc `exhaustive.broad_forks: true` theo ngân sách trong một run mới.

- `study/candidate_registry.json` và `study/coverage.csv` ghi law theo policy, audit, số phép đo, kết quả theo rung và lý do loại hoặc chặn. `study/affinity.parquet` chứa first-order, exact TAG và các hàng cross-only dùng lại update của parent.
- `study/seed17/calibration.json` lưu kết quả anchors, Full-H, compact oracle, duration, caption shuffle và budget đã khóa. Nếu tất cả anchors gần tĩnh sau khi tăng budget đồng đều, báo cáo `calibration_blocked.json` giữ bằng chứng để chẩn đoán.
- `study/seed17/L1/transfer_edges.csv` ghi 75 immediate parent contrasts nếu đủ 32 pilot. Mỗi rung lưu `generation.csv`, `per_clip.parquet`, `interactions.csv` và `signal_validation.csv`. `promotion.jsonl` ghi cả lý do giữ và lý do dừng.
- Rung L1–L4 giữ archive pose đã sinh, per-clip metrics, hash checkpoint và SSL optimizer state. Artifact codec/flow trung gian được thu gọn sau khi kết quả đã ghi xong. L5 giữ model inference và archive cho dev_confirm và full dev.
- `study/final_lock.json` ghi các so sánh ghép cặp theo seed và checkpoint đã khóa. Lệnh chạy search chỉ đọc train/dev. Phép chấm test có entry point riêng và xác thực chính xác checkpoint đã khóa.

Lệnh audit chỉ đọc artifact bằng CPU. Nó đối chiếu sampling law của 32 cấu hình core, từng khóa exact TAG, ID clip đã sinh và từng edge cha–con với registry, manifest và budget đã khóa. Ở L5, nó đối chiếu đủ seed đã khai báo, archive dev_confirm và full dev, các so sánh ghép cặp của winner và checkpoint được phép chấm test. Dùng `--verify-artifacts` để kiểm tra thêm SHA-256 của archive dự đoán và checkpoint đã khóa. Kết quả `pending` báo pha đang chờ artifact được ghi.

### Dev audit seed 17 trước khi khóa pilot v4

| Chẩn đoán | Artifact dev đã lưu | Quyết định cho v4 |
|---|---|---|
| D0 | 519 clip ở cả 20 fps neutral-neutral và 20→25 fps theo reference SOKE. Hand JPE của C4 26k lần lượt là 6.034 và 7.510. [20 fps](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/validation.json) · [SOKE export](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_full_c4_best/metrics.json) | Giữ số lịch sử theo từng giao thức. A0 của v4 kiểm parity trên packed native 25 fps. |
| D1 | Hand JPE C3 oracle 0.796, flow oracle duration 5.964 trên dev 20 fps. [So sánh ghép cặp](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/diagnostic_metrics.json) | Lưu Full-H và compact oracle ở mỗi rung để định vị lỗi teacher, codec và generator. |
| D2 | Trên dev 20 fps, thay caption làm hand JPE tăng 0.721, CI95 [0.634, 0.813]. Checkpoint 100k tốt hơn 26k về DTW dù dev flow MSE lịch sử xấu hơn. [Caption và checkpoint](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/diagnostic_metrics.json) | Chấm motion sinh thật và kiểm caption shuffle đồng điều kiện. |
| D3 | MAE 12.38 frame ở 20 fps, khoảng 0.62 giây. Predicted duration tăng hand JPE 0.070, CI95 [0.014, 0.127] so với oracle. [Duration](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/diagnostic_metrics.json) | Fit duration native dùng chung. Chấm chính ở predicted duration và lưu oracle riêng. |
| D4 | Probe lịch sử chỉ có teacher 4k và 80k với random encoder trên 24 clip dev. [Manifest](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/manifest.json) · [Probe](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/encoder_probes.json) | Chạy lại probe v4 tại 2k/4k/6k và các endpoint được promote. Hai mốc 20k/40k lịch sử thiếu checkpoint tương ứng. |
| D5 | C3 giảm hand JPE oracle 0.0171. Trên cùng latent sinh, C3−C2 là +0.0018, CI95 [−0.0014, 0.0051]. [C2/C3](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/diagnostic_metrics.json) | Giữ C3 tắt trong sweep chính. |

V4 có recipe và provenance riêng. Calibration chạy mới probe, oracle, duration và caption shuffle trên PHOENIX native. Bảng trên ghi bằng chứng chẩn đoán từ artifact dev lịch sử. Xếp hạng v4 dùng kết quả sinh motion native ở từng rung.

Manifest v4 khớp đủ 7.092 ID train của annotation SOKE. Đối chiếu annotation RWTH 7.096 ID xác định bốn clip thiếu cả annotation SOKE lẫn thư mục pose fit tại máy chạy. Dev có 128 clip screening và 391 clip confirmation. [Audit ID train](../../../outputs/affinity_v4_phoenix_native25_seed17/study/native_phoenix_train_id_audit.json) · [Bản sao annotation RWTH đã đối chiếu](https://huggingface.co/datasets/quagrain/RWTH-Phoenix-2014T/blob/0be08c4/annotations/manual/PHOENIX-2014-T.train.corpus.csv).
