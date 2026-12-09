# 06 — Review CAM / MAM / GRM / CATM và kế hoạch mở rộng masking candidates cho 3D SLP

**Revision 1.0 · 08/12/2026 · Addendum cho 01–05 Method v2**  
Phạm vi: PHOENIX-2014T, CSL-Daily, How2Sign; SOKE pseudo-ground truth (PGT); manual motion only; text-to-3D sign production. Không thay thế các file v2, không sửa kết quả run seed17, không phải báo cáo kết quả huấn luyện. Các cấu hình dưới đây là đề xuất có thể implement và kiểm chứng, chưa được tối ưu thực nghiệm.

## 0. Executive decision

Tài liệu nguồn `SLP_Masking_Strategies_CAM_MAM_GRM_CATM(1).md` (v1.1) có chất lượng đặc tả tốt: phân biệt base masks/derived features, không coi motion intensity là ngữ nghĩa, phân biệt FAST gap và intra-sign, kiểm soát source dependency của GRM. Tuy nhiên, **không đưa thẳng CAM+MAM+GRM+CATM vào một mixture rồi gọi đó là bốn kiến thức độc lập**. Cần phân biệt mask geometry (what), sampling policy (where), prediction objective (what to predict) và view mixture (how often). Cùng geometry + cùng distribution + cùng objective là cùng một pretext task, dù đặt tên khác.

| Thành phần nguồn | Quyết định | Tên triển khai mới | Mức ưu tiên |
|---|---|---|---|
| CAM shape-only span | Approve, chuẩn hóa | Cs (CAM-short) | P0 audit, P1 training nếu khác C v2 đáng kể |
| CAM arm | Merge với W | W / Wloc / Wori | Không thêm family độc lập |
| CAM full-hand/full-clip | Defer | Cchain/full | Sau khi chứng minh anchored span hữu ích |
| CAM face | Reject trong scope | Không có | — |
| MAM joint/patch | Approve | Mj, đối chứng Uj | P0 extension |
| MAM temporal-window | Merge với E(T) | C8; Ecal(T) nếu đổi score | Không chạy trùng C8 |
| GRM-S HH/HB/FF | Conditional approve | Gs, G0 | P2, chỉ nếu mask distribution khác H/W |
| GRM-E | Reject core | Không có | Relation channels không tồn tại |
| Relation auxiliary loss | Optional objective ablation | G-rel | P3, không gọi là mask-only |
| CATM-KIN A/B | Approve | KA, KB, K0A/K0B | P0 extension |
| CATM-FAST A/B-intra | Conditional approve | FA, FI | P2 sau audit alignment/provenance |
| CATM-FAST B-gap | Defer | FG | P3; common eligible subset |
| FAST BIO parser | Diagnostic variant | FBIO | Không thêm candidate trước parser audit |

**Hai mở rộng cốt lõi**: motion-salient joint-patch masking (Mj) và motion-only anchor-aware temporal masking (KA/KB). GRM có giá trị như controlled hypothesis về *relation-conditioned source selection*, không mặc định khác biệt khi pose chỉ là local rotations. CAM giữ làm building block, không tính một contribution mới chỉ vì rút ngắn span.

## 1. Nguồn, evidence và mức độ xác minh

Đã đọc file nguồn đầy đủ tại sandbox, năm file Method v2 (tập trung §1–3 của 03/04, §3/7–9 của 05), `SOKE_EVALUATION_PROTOCOL.md`. Những tên/thuật toán nguồn bên dưới là từ file người dùng, còn quyết định/sửa đổi/candidate X là đề xuất trong addendum. Đối chiếu public literature (08/12/2026): abstract, project/code index và kết quả tìm kiếm primary sources. Một số arXiv HTML fulltext không truy cập được trong lượt này; **không khẳng định đã kiểm tra lại các con số Table 4/6 hay chạy FAST**. Các chi tiết API, BIO parser, LMDB, checkpoints nêu trong file nguồn cần pin và kiểm thử trước triển khai. Không suy diễn effectiveness trên SLP từ action recognition/translation. 

| Nguồn | Evidence áp dụng được | Giới hạn |
|---|---|---|
| [SHuBERT, ACL 2025](https://aclanthology.org/2025.acl-long.1397/) | Multi-stream masked prediction; tiền lệ che theo articulator, đối chứng channel/time/random | Video/cluster prediction cho understanding; không chứng minh CAM short-span thắng trong 3D SLP |
| [SignBERT+, TPAMI](https://arxiv.org/abs/2305.04868) | Joint/frame/clip masking và hand-model-aware learning | Recognition/translation, không phải latent generation |
| [MAMP, ICCV 2023](https://arxiv.org/abs/2308.07092) | Motion-intensity-guided mask và motion prediction | Hai yếu tố sampling và target phải tách; không mặc định high motion = lexical importance |
| [Sandler 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3608481/) | Hand configuration, location, movement, vai trò non-dominant hand | Cơ sở linguistic, không phải thử nghiệm mask |
| [SignSparK](https://arxiv.org/abs/2603.10446), [project](https://cogvis-cvssp.github.io/papers/signspark/), [code](https://github.com/JianHe0628/SignSparK) | FAST segmentation và sparse keyframe generation | Không chứng minh CATM motion-only SSL; annotation và source representation cần align |
| [SOKE](https://arxiv.org/abs/2411.17799) | Part-aware sign pose, dữ liệu và benchmark | Không có evidence GRM hoặc CATM |
| [MotionBERT](https://motionbert.github.io/) | Contextual recovery trong skeleton | Không chứng minh edge-based sampling |
| [Node and Edge Dual-Masked](https://doi.org/10.1007/s10115-023-01950-2) | Node/edge masking trong graph SSL (nguồn R7 của tài liệu) | Graph edge topology khác geometric displacement; tham khảo gián tiếp, chưa xác minh fulltext trong lượt này |
| [SIDQL](https://arxiv.org/abs/2407.00925) | Keyframe extraction/reconstruction-error intuition (nguồn R13 của tài liệu) | Greedy KIN là đề xuất riêng; chưa xác minh fulltext |
| MotionMaestro, uploaded paper, §3.1 | Joint shared masked tokenizer, structured masks | Task-aligned generation khác single-task SLP |
| [Successive Halving](https://proceedings.mlr.press/v51/jamieson16.html), [Hyperband](https://jmlr.org/papers/v18/16-558.html) | Multi-fidelity budget allocation | Proxy rank phải được kiểm chứng; không bảo đảm global optimum |

## 2. Data contract bắt buộc và lỗi cần sửa trong tài liệu nguồn

1. SOKE 133D = body 30 + LH45 + RH45 + jaw3 + expression10. Core: 10 body rotations + 15 mỗi hand = **40×6 = 240D**, không phải 42 joint slots như ví dụ CAM nguồn. Neck/head rotation vẫn thuộc body; không học jaw/expression hoặc facial landmarks. Wrist rotation thuộc body. Tập 12/21/21 keypoints dùng chấm không phải tập 40 rotations. Verify hand_mean, local conventions, joint ordering với adapter và FK test, không suy diễn thứ tự ngón từ số index. 
2. PHOENIX native 25 FPS; CSL-Daily giữ loader cadence đã xác minh; How2Sign upstream subsample source >24 theo rule release. Không áp 20 FPS, không tạo 25 FPS bằng upsample dataset 20 FPS rồi gọi native. Dùng timestamps/source indices. SSL mining trên native clips trước crop; paired flow/duration theo SOKE reference preprocessing §10. Không coi reference repetition/crop là timestamp vật lý.
3. `A` availability và `M` artificial hidden (True = hidden). `S=A&M`, `O=A&~M`. `M` ở patch grid `[K,40]`, expand lên frame trước mọi projection; p=2 core, p=1 repo frame encoder. Padded subframe không target. Dùng mask/missing indicators riêng theo v2. Pose valid không đồng nghĩa confidence cao; nếu không có confidence, dùng finite/quality flags đã audit, không chế score. Không dùng test để fit saliency/anchor threshold.
4. Source §6.2 viết `π=(1/4,1/4,1/4)` cho bốn families: thiếu phần tử; nếu equal mixture phải `(0.25,0.25,0.25,0.25)`. Trong addendum không chạy equal-four ngay; tất cả mixture rows ở §7 sum=100. Source CAM ví dụ 42 slots: trên 40 rotations, che 15×4 trong 16 frames là 60/640 = **9.375%**, không phải 8.93% (8.93% đúng với ví dụ 42). Không lấy global ratio 35% làm mặc định cho short localized mask.
5. MAM score example nguồn có rounding; implement công thức stable softmax thay vì copy bảng số. `eta` là uniform weight; 0.5 giữ xác suất vùng tĩnh nhưng không bảo đảm quota. Không gọi motion low là hold label. GRM cần dependency đủ mạnh, không chỉ intersection với một node. CATM A/B không phải tập bù hoặc hai views bắt buộc, chỉ đối lập về anchor treatment.
6. Mask policy module chỉ trả index/valid mask; metadata clean saliency, relation values, BIO, keyframe error không được truyền vào encoder/predictor/generator. Mask location có thể mang side channel, không thể tuyên bố zero statistical leakage. Với fixed mask, thay đổi hidden raw features phải không đổi student input/output; khi re-run data-dependent sampler có thể đổi mask (test riêng).

### 2.1 Unified API (proposed)

```python
# clean_native: raw physical rotations + timestamp + validity, metadata only
# x: train-normalized core pose or repo input adapter
M, meta = mask_bank.sample(policy_id, clip_id, crop_offset, fps, A,
                           clean_native, rng, patch_size=p)
S = A & expand_patch(M, p, T)
O = A & ~expand_patch(M, p, T)
assert (S | O).equal(A) and not (S & O).any()
x_visible = where(O[..., None], x, 0.)
# encoder receives x_visible, O, A and positions only
# target loss uses S for core joint JEPA, valid-frame target for R1
```

Precompute train-sidecar by `(dataset, id, source_hash, cadence, joint_map_hash, crop_policy, mining_version)`; record units and timestamp. Crop offset must be passed; crop edges are not sign boundaries. Native full clips may be cached, but JEPA online and moving teacher features cannot be cached across updates. Teacher frozen features may be cached at exact clip/crop and checkpoint identity.

**Fallback:** preflight eligibility before drawing; at most 10 attempts. Try smaller legal span from same family or documented matched control fallback; flag requested/effective family. No silent random-fill, no dropping different clips per model in primary intention-to-treat comparison. All paired policies share eligible subset for causal diagnostic and report all-data policy result. If common support too small, defer rather than force budget. Min visible fraction .2, nonempty targets and context; ensure valid patch retention after expansion. Example 128 native frames, p=2, 40 joints: 2,560 patch slots. One finger×4 patches = 12 (0.47%); one hand×5 patches =75 (2.93%); all joints×5 patches=200 (7.81%). Equal family probability is not equal exposure. Count both valid frame-joints and patch targets; report per-part coverage, frame/patch ratio and masked scalars. Keep geometry-specific severity, use count-matched control when comparing placement. 

## 3. CAM review and approved implementation

**Source §2**: CAM chooses part identity and contiguous short span with context; shape-only vs full-hand vs arm separated. Existing C v2 already samples 75% hand (15 fingers, span .2–.5 crop) +25% W. New Cs differs only in short *physical duration* and explicit shape-only. SHuBERT gives motivation to test articulator masking, not proof whole-stream better. 

### 3.1 Cs (CAM-short)

- Choose L/R 50/50. Hide 15 local finger rotations in one contiguous span with both sides of same hand observed; keep wrist/body and opposite hand. Window seconds `[.16,.24,.32,.40]`, convert to legal full patches with `round(sec*fps/p)` min1 (at 25fps p2: 2,3,4,5). Require >=1 fully visible valid patch on each side. Use valid target fraction >=.8 within group as proposed threshold and preserve context on both sides after patch expansion. Start one window per view; if coverage audit demands more, run separate fixed two-window variant with nonoverlap and retained context. No forced 25% global masking. Short clips use shared fallback. 
- `Cs0` control: same clip, span count, length and number of joints, choose 15 from matched anatomical groups without selecting a full target hand (e.g. from both hands stratified), preserve context. Cannot match target part distribution per sample while removing full-hand structure; match marginal counts over dataset and report residual differences. Another comparison `Cl` (C v2 hand-only .2–.5 crop) isolates span length but requires identical arm mixture outside this draw. 
- Do not inject bimanual motion gate initially; stratify eval by activity of both hands, one hand active, static-reference hand. Removal/shuffling opposite hand at evaluation is diagnostic with distribution shift; compare to same perturbation in control and temporal-only interpolation. Not proof of linguistic semantics.

### 3.2 W and full-hand variants

W v2 includes wrist-only, elbow+wrist, shoulder+elbow+wrist. Rename subcases for diagnosis: `Wori` (wrist local rotation, orientation), `Wloc` (elbow and/or shoulder rotations actually affecting wrist center). Wrist rotation alone does **not** move wrist center in standard FK; test numerically. Keep W v2 unchanged for historical controls, add Wloc-only if signing-location error persists. Source full-hand includes location and orientation: on rotation-only input, hide relevant arm parents + wrist + fingers if actually testing both shape/location; don't call 15 fingers + wrist mask full location masking. This is harder and overlaps CAM/W; defer. `CAM-FULL` trajectory shape-only overlaps repo hand trajectory mask; use existing Jrepo unit ablation, not duplicate. No face.

### 3.3 Expected effect and gate

Cs may be easier than C v2 because near temporal anchors; success means better downstream hand/coordination or same quality with less ambiguity, not simply lower JEPA loss. Check interpolation baseline and gap-stratified error. If Cs and Cl have overlapping physical span distribution on dataset, skip separate training; if Cs fails to beat control, keep C v2. Do not assume short windows are superior.

## 4. MAM review and approved implementation

**Source §3** is strong: separate body-relative wrist path, local finger angular motion, palm orientation, normalize units, uniform mixture, leakage awareness. It is **a location sampling policy**, not necessarily a different geometry. Existing C8 uses motion-aware full-temporal blocks E(T); source MAM also supports joint/group patches, which is a genuinely different placement comparison. 

### 4.1 Mj and Uj (same mask geometry)

Unit = one rotation joint × one patch (`p=2` core, `p=1` repo), complete channels. For a native sequence at timestamps `t`, compute before cropping/patching but don't use motion across crop boundary as encoder velocity; saliency sidecar can use local neighbor within clip, choose consistent policy. Body-relative wrist displacement from physical FK; palm orientation from verified FK frame; local finger angular speed `acos(clamp((trace(R_prev^T R_now)-1)/2,-1,1))/dt` (FP32, stable near zero; offline computation). Torso reference based on stable body landmarks; use fixed shape/scale; avoid face and target-derived basis in input. Body saliency: angular speed of body joints, plus wrist path/orientation for arm-specific score if configured; do not assign wrist path score to unrelated head/torso joints.

Robust per-family/per-part scale `s=P95(positive valid train values)`; clip normalized to [0,2]. If unavailable/near-zero disable term (not divide by tiny number). Median filter 3 native frames within contiguous valid spans optional fixed across run; outlier filter audit PGT jitter, not smoothing GT. For fingers use weights shape .60, path .25, ori .15, renormalize over available terms. For body use own local angular motion normalized per group, optionally use path/ori separately in later study. For each patch use mean of valid scores (record missing). Start `tau=1, eta=.5`, stable softmax on known scores; unknown units get zero motion weight but uniform share. If all equal/unknown use uniform. Gumbel-top-k or multinomial without replacement. **Uj is exactly same function with eta=1**, same candidate set/count/constraints. If using per-part quota, use same quota in Mj/Uj. 

Select count from fixed train histogram of Rmatch/C4 conditioned on length; for initial matched comparison use a fixed target-ratio draw uniform [.08,.16] of valid patch slots, round count, identical per clip/view in both variants; avoid large 35% without pilot. Choose once and freeze. Uj/Mj sample per part proportional to available slots (optional quota 25/37.5/37.5% body/L/R for fully valid skeleton). Match total and per-part counts via identical integer allocation; redistribute only if part invalid, log. This is important to distinguish motion placement from increased hand exposure. Do not enforce all targets high motion. If comparing against C8, use same geometry T for both T and E(T), not Mj directly as a placement-only test.

```python
# identical count, RNG and candidate universe for Uj and Mj
for part in parts:
    units = valid_joint_patch_units(part, A)
    n = allocated_count[part]
    scores = normalized_scores[units]
    p_motion = stable_softmax_known(scores, default='uniform')
    weights = eta / len(units) + (1-eta)*p_motion
    keys = log(weights) - log(-log(clamp(uniform_rng(len(units)),1e-7,1-1e-7)))
    M[units[topk(keys,n)]] = True
```

Mask is applied before token mixing. Full raw values in cached saliency never passed through student. For SSL_SLP velocity input, see §9. MAMP predicts motion in addition to using motion-aware mask, but first keep v2 objective fixed. Optional `M-motion` auxiliary velocity/relative-rotation target only after Mj beats Uj; compare both with/without same auxiliary head (2×2). No acceleration initial objective due noise amplification. 

### 4.2 Ecal(T) optional refinement of C8

If train-wide robust score is preferred to v2 per-clip normalization, implement Ecal(T) with T template unchanged, select feasible center using .5 uniform + .5 motion weights from window-aggregated robust saliency. C8v2 remains original historical policy, `C8-cal` new only if needed. Do not run E(T), Ecal(T), Mj and multiple eta values all full training at once. First Mj/Uj, compare C4/C8 if already available, sweep eta .25/.75 only after gain and hold deficit. Report motion quantiles, static vs active region coverage, target ratio and clip rejection. Mask-only prior and shuffled-score control if benefit ambiguous. If scores dominate from noisy fingers, disable component or adjust clipping based on train audit, not test.

## 5. GRM review: conditional, not an automatic new family

**Source §4** correctly rejects edge-only reconstruction with visible endpoints. Geometry relations are relevant (Sandler, SignBERT+), but raw rotation-only core doesn't have explicit edge feature stream. Relation list sampled independently of motion may yield exactly same mask as Hs/Wloc. **A relation name stored in metadata does not change learning if pose target and mask distribution unchanged.** GRM-E rejected in core; adding edge stream would change representation/backbone and require separate study. No hand-face relations in current manual scope; no contact supervision claim from noisy PGT. 

### 5.1 Gs (relation-guided source masks, prototype)

Build dependency map from actual SMPL-X FK with neutral shape and verified rotation adapter. For relation `r(i,j)` compute clean physical value for diagnostics only at first. Map a relation endpoint to rotation sources by perturbation + skeleton ancestry. Keep reference endpoint and frame basis sources visible; exclude cases sharing hidden parent that makes reference invalid. No FK positions as encoder inputs. Use family list:

| family | relation (body/hand frame) | source to hide | reference retained |
|---|---|---|---|
| HH | L wrist – R wrist vector | target shoulder/elbow source, choose side uniformly | opposite wrist parent chain, torso |
| HB | wrist – torso reference vector | target shoulder/elbow source | torso basis/origin |
| FF | thumb tip – index or middle tip; other verified finger pairs | selected finger chain rotations affecting endpoint | other finger chain; wrist/palm basis |

Orientation O optional via wrist local rotation and ancestors; HF excluded. Wrist-only perturb does not change HH/HB wrist-center distance; must pass FK dependency test. For FF use hand-local frame (not just wrist-subtracted if orientation matters) or fixed palm frame dependent on verified sources. Some endpoints are mesh-regressed landmarks; actual dependencies may include shape/pose blend effects, so confirm with FK/mesh tests, not idealized skeleton IDs. Relation vector sign convention fixed. Avoid claiming exact dependency for mesh beyond verified asset. 

**Novel sampling question:** plain uniform relation list can be equivalent to conventional anatomical mask. Gs initially family probabilities 1/3, eligible edge uniformly, span [.16,.24,.32] sec (legal p2 windows; source range .12–.24 adjusted to patch), choose one hidden source group. `G0` control sample from same source groups (FF finger, HH/HB arm chain), same span/target count/part marginal, independently of relation identity. If `P(M|X)` equal, G0 and Gs are identical under pose/latent target, **do not train both**; merge into Hs/Wloc or use a relation loss study. 

To create a truly different mask policy if desired, propose `Gnear`: use HH/HB/FF *reference-relative proximity* as selection weight (not true contact). Compute per family train robust normalized distance, select from .5 uniform+.5 soft proximity distribution (e.g. `exp(-d_norm/tau)` tau1), choose source group and span as above; match G0 uniform over same windows/edges, maintain per-family counts and target lengths. This selects geometrically relevant interactions rather than mere edge identities; novel hypothesis, not validated method or source default. Require confidence/quality gates, no face, no exact contact threshold; audit distance bins and side-channel. Could bias near regions disproportionately and ignore wide signing space; keep uniform component. If near relations not reliable in PGT, drop Gnear. 

### 5.2 GRM objective ablation (only after mask-only)

`G-rel` is separate from mask. For MAE: relation targets calculated on predicted rotations via differentiable FK, target clean reference, mean by family, only eligible relation whose source is hidden and no alias. Use vector L1 normalized physical scale, no duplicate distance if vector used, no ground-truth bypass except same visible reference for all models. Compare `G0 pose`, `Gnear pose`, `G0 pose+rel`, `Gnear pose+rel` same target universe and auxiliary head. For JEPA keep pure latent prediction first; if adding geometry prediction head to masked latent predictor, call hybrid objective, not pure JEPA. For frozen RAE, adding relation loss during codec stage affects all candidates if isolating mask; don't add only to Gnear. Start relative weight based on gradient norm audit, not arbitrary large lambda. Relation improvement may reflect auxiliary loss not masking. 

### 5.3 No-train redundancy gate

On fixed 500 train clips per corpus sample 16 masks per policy with fixed RNG. Compare joint marginal, per-part coverage, contiguous run lengths, source group distribution, mask shape histogram, relation/distance distribution; paired Jaccard (only meaningful with paired templates; independent draw overlap alone insufficient). Compute exact finite-template equivalence where feasible; if distributions within e.g. total-variation .05 for grouped templates and no target distinction, merge rather than run (threshold heuristic, no proof equality). If Gnear proximity quartile distribution is not different from G0 or mostly tracks PGT artifacts, do not promote. No need GRM-only full run unless it survives this gate and provides evidence beyond H/W.

## 6. CATM review: separate complementary policies, not union

**Source §5** is the most developed section. Distinguish anchor, intra-sign nonanchor, O-gap and unknown. CATM-A hides selected anchors (new); B-intra keeps anchors and hides in-between (overlaps S v2); B-gap restricts to O gaps (not B v2 boundary-centered across segments). FAST source is external supervised segmentor (not pure motion-only SSL). SignSparK evidence for sparse keyframes motivates test but does not establish A+B gain. 

### 6.1 KIN offline anchor mining (approve first)

On native valid runs select endpoints. Fixed initial anchor budget `round(.2*T_valid)`, min separation ~.12s (3 frames PHX), at least endpoints per run; for infeasible tiny runs skip, no fake gap. Greedy interpolation-error maximum: interpolate rotations SLERP using timestamp, FK, compare clean local joint geodesic (body), hand-local handshape (fingertips), wrist orientation, body-relative wrist location; normalize each by positive train robust scale and mean equal weight (.25 each if all available), not sum raw radian and meters. Optionally use mean local finger geodesic instead of fingertip error if FK too expensive, record variant. Only compute candidates with valid endpoints/stencils, ignore jitter by quality flags. Add max error index, recalc affected intervals, stop at budget or no eligible/error below train-calibrated floor. Static clips uniform anchor fallback flagged. Cache anchor indices/timestamps and achieved budget. No text/gloss, no face. KIN anchors are kinematic, not signs; no transition claim.

**Patch rule critical**: at p2, anchor protected patch is `floor(frame/p)` (relative to actual crop after alignment). Deduplicate collisions; mask whole patch, not individual anchor frame then leak through embedding. If A mask includes another protected anchor or B span includes protected patch after quantization, reject/resample. For KIN both neighboring protected anchors must remain visible in same valid run. Require min 1 legal target patch and context on both sides; if dense anchors leave no room for B, adjust anchor density before training (audit .15/.20; no per-candidate adaptive tuning). Example spacing 3 native frames at p2 can leave adjacent anchor patches, no B target; report eligibility instead of hiding anchor. Choose crop containing complete relevant interval, don't redefine crop start/end as lexical anchor.

### 6.2 KA, KB and matched controls

| ID | Definition | Intended knowledge |
|---|---|---|
| KA | Choose eligible interior kinematic anchor, hide one contiguous full-body patch window centered on it; initial lengths .16–.32s, retain neighbor anchors | Recover salient pose/configuration and hard-to-interpolate changes |
| KB | Choose between adjacent anchors, hide 1–4 contiguous legal full-body patches (.08–.32s at PHX p2), preserve bounding anchor patches | In-between motion, timing, dynamics |
| K0A | Random relocate KA template to eligible interior location with matching span and context, anchor identity not used for placement | Tests informative anchor placement rather than generic block |
| K0B | Build random/uniform pseudo-anchor set with matched count/spacing and feasible gaps; apply same B policy; match window length, bounding context distance | Tests informative anchoring instead of sparse interpolation |

KA retains at least one anchor before/after; do not hide clip endpoints. In B do not hide all nonanchors. Same all40 active units for A/B/control; number of windows and target counts matched within each pair, not forced equal across A/B. Default one window per example; if tiny target count relative to old T, log and optionally multi-window same-family ablation. Distinguish A-vs-B geometry from anchor relevance. When computing `K0B`, avoid passing true anchors as visible condition beyond natural context; matched pseudo-anchor sets generated independent of motion except matching count/spacing. Use identical fallback rules and eligible subset. A and B selected in separate draws, no union. KIN is motion-only, but mask index statistically conveys motion; compare uniform/shifted anchors and simple SLERP reconstruction. 

### 6.3 FAST (conditional, not first launch)

Follow source §§5.3–5.5 for option LMDB `segment` or frozen FAST from raw WiLoR/RGB; do NOT feed SOKE-fitted SMPL-X directly to model expecting raw WiLoR features. Pin SignSparK repo/code, weights SHA, training provenance, license. Source says FAST input native 50/25 FPS, labels 2=B,1=I,0=O, loader run convention merges contiguous 1/2; verify current code and actual timestamps before training. Run parser reproduction first; BIO split-at-B diagnostic variant, not silently switch. Hard labels are not probabilities. Same clip ID is insufficient, align time offsets/resampling/crop and manual overlay. Require no downstream test overlap in external model training if claim contamination-free; unknown provenance report, no claim pure SSL. No need run FAST on test for main inference; never use segment metadata at inference.

`FA`: within accepted segment midpoint anchor (onset/offset later), full patch window retained other anchors; same sizes as KA if feasible. `FI`: between anchors inside same accepted segment, same B conditions. `FG`: only valid O gap between adjacent accepted segments, endpoints outside mask. Never bridge over rejected segment, no gap for adjacent BIO segments, no relabel I as G. Gap duration .08–.40s native, require >=1 full patch, both endpoint anchors visible; exclude long pause/unknown by explicit fixed criteria. `FA0/FI0/FG0` matched placement controls from same template bank. Source suggests run vs BIO comparison: only if actual parser choices differ significantly on train data and validation segmentation improves; no separate full generator run first. 

Audit proposed 50 train +30 dev clips/corpus (manual signer-assisted if possible); report eligible fractions for A/I/G separately, anchor collisions, gap distributions, parser disagreement and timestamps. v2 gates >=70% eligible and >=80% approximate boundary agreement ±.2s are planning heuristics; FG inherently sparse, use common eligible subset and full-mixture fallback report, not demand 70% for all FG clips. If no verified FAST source, no linguistic segmentation claim; use KA/KB or v2 event-labeled masks. Do not compare FAST and KIN on different clips or unaccounted external supervision. 

### 6.4 What to reject/defer

- FAST gap-only mixture with uncertain boundaries; pseudo O may be pause. No inference-time keyframes.
- Mask all anchors / all nonanchor / entire sign by default; one-to-many ambiguity and weak context. Keep bounded spans and compare interpolation baseline.
- A+B union on same view, no evidence. Equal A/B categorical is fine after A and B separately compared.
- KIN error saliency vs MAM velocity can overlap. Compute mask energy/error quantiles and distribution; fast motion and nonlinear path are related but not identical (constant angular speed vs sharp direction change; static lexical pose still important). Do not claim orthogonal features. 

## 7. Candidate extension: controlled replacements, not brute force

Keep existing v2 IDs C0–C8 exactly; IDs `X01...` below do not conflict with source file CATM ablation C0–C11 or historical training stages. All percentages conditional on masked example (MAE clean branch separate, fixed 20%). Family selected categorical per example; one shared encoder, predictor/decoder. `R` = same fixed v2 random baseline (5%), not new `Uj` component. `C` = original v2 mixed hand/arm. `H` = original HAM; `Hs/F/J/W/T/S/B` as v2. No adaptive sampling weights from validation mid-training. 

### 7.1 Reference and planned candidates

| ID | Mixture (%) | Matched control / interpretation | Priority |
|---|---|---|---|
| J-only | J100 | strong joint trajectory single policy | P0 mandatory v2 |
| R-only | R100 | generic pretraining | P0 mandatory v2 |
| C4 | H30 C25 T40 R5 | main boundary-free structural reference | P0 mandatory v2 |
| C0 | H30 C25 S25 B15 R5 | original, only valid sign/event label as audited | v2 reference |
| C5 | Hs30 F25 T40 R5 | hand-centric scales | v2 reference |
| C7 | H30 W25 T40 R5 | phonology-oriented | v2 reference |
| X01-U | H30 C25 T20 Uj20 R5 | random-patch component in C4 replacement | P1 paired |
| X01-M | H30 C25 T20 Mj20 R5 | motion-aware fine-grained patches, compare X01-U | P1 paired |
| X02-U | H30 C25 K0A20 K0B20 R5 | temporal anchor control | P1 paired |
| X02-K | H30 C25 KA20 KB20 R5 | motion-only anchor mixture, compare X02-U | P1 paired |
| X03-A | H30 C25 KA40 R5 | A-only within temporal slot, compare X02-K / X03-B | P2 attribution |
| X03-B | H30 C25 KB40 R5 | B-only within temporal slot, compare X02-K / X03-A | P2 attribution |
| X03-UA | H30 C25 K0A40 R5 | A-only matched placement control | P2 if A promising |
| X03-UB | H30 C25 K0B40 R5 | B-only matched placement control | P2 if B promising |
| X04-C | H30 Cs25 T40 R5 | short CAM shape-only replaces C mixed policy, compares C4 | P2 if Cs audit distinct |
| X04-C0 | H30 Cs0 25 T40 R5 | span/size matched anatomical control | P2 if X04-C promising |
| X04-L | H30 Cl25 T40 R5 | long hand-only CAM; compare X04-C for span effect | P2 conditional |
| X05-G0 | H20 C25 T30 G0 20 R5 | matched geometry source baseline | P3 redundancy gate |
| X05-G | H20 C25 T30 Gnear20 R5 | relation-guided proximity placement, compare X05-G0 | P3 conditional |
| X06-F0 | H30 C25 FA0 20 FI0 20 R5 | FAST matched temporal control | P3 FAST audit |
| X06-F | H30 C25 FA20 FI20 R5 | FAST anchor/inside mixture | P3 FAST audit |
| X07-Gap | H30 C25 FA20 FI10 FG10 R5 | gap contribution over X06-F | P3 if FG eligible |
| X07-Gap0 | H30 C25 FA20 FI10 FG0 10 R5 | matched gap placement control | P3 paired |
| X08-00 | H30 C25 K0A10 K0B10 Uj20 R5 | both new placements random | P3 interaction |
| X08-10 | H30 C25 KA10 KB10 Uj20 R5 | KIN awareness only | P3 interaction |
| X08-01 | H30 C25 K0A10 K0B10 Mj20 R5 | MAM awareness only | P3 interaction |
| X08-11 | H30 C25 KA10 KB10 Mj20 R5 | combined MAM/KIN | P3 interaction |

Spaces in `Cs0 25`, `G0 20`, `FA0 20`, `FG0 10` separate ID from percentage. All rows sum 100. X01-M vs X01-U isolates placement within joint-patch slot; X01-U vs C4 measures reallocating half the T slot to joint patches (not saliency alone). X02-K vs X02-U tests anchor placement; X02-U vs C4 measures geometry change. X03-A/B vs X02-K tests temporal mixture at fixed 40% slot; comparing mixed against both pure subtypes tests whether combination outperforms best constituent under conditional fixed H+C. If claiming synergy *of awareness* in A/B, add two missing mixed controls KA20 K0B20 and K0A20 KB20 (same H30 C25 R5) only after X02-K positive; no need initial all-factorial. X04-C vs C4 confounds length and arm fraction; use X04-L and X04-C0 before claiming specific mechanism. X05-G uses proposed Gnear, not source default Gs. If Gs passes redundancy gate, substitute Gs for Gnear in paired rows and rename `X05-Gs` (do not change silently). X06-F vs X02-K is exploratory FAST-vs-KIN because eligibility/source differ; compare on common clip set/geometry and report external supervision. X07-Gap vs X07-Gap0 isolates gap placement, while vs X06-F reallocates intra frequency. X08 factorial isolates awareness at fixed geometry; it does NOT isolate interaction between entirely different geometry families. No row combining all 4 strategies merely because they were in source file.

**Optional user-source mixture** only if Mj, Gnear, and CATM all pass gates and Cs chosen: `X09 = Cs25 + Mj25 + Gnear25 + KA12.5 + KB12.5`, no R; matched `X09-R5 = Cs23.75 + Mj23.75 + Gnear23.75 + KA11.875 + KB11.875 + R5`. These are equivalent equal-family weights with CATM split. Do not launch both. Use `X09-R5` if comparing to R5 core; budget/part exposure may be poor without whole-joint mask; require diagnostic against best simpler candidate, no automatic promotion. If Gs redundant, do not include it just to satisfy equal-four design. 

### 7.2 If whole-trajectory is still best

If v2 J-only or repo original R0N is better than C4 in pilot generation, retain it as backbone mixture instead of forcing H/C. Conditional candidates use J55 T20 Uj20 R5 vs J55 T20 Mj20 R5; J55 K0A20 K0B20 R5 vs J55 KA20 KB20 R5. These are alternative pair designs **replacing X01/X02**, not additional mandatory grid. In SSL_SLP R1 use native trajectory mixture `R0N-manual` in place of J (manual group map verified) and retain `Jrepo-original` full 42-group historical reproduction separately. If baseline wins despite extension, valid result; keep simpler model.

### 7.3 Config example and registry

```yaml
candidate_id: X01-M
mask_bank_version: ext1
mask_policy: {H: 0.30, C: 0.25, T: 0.20, Mj: 0.20, R: 0.05}
mask_draw: categorical_one_per_sample
min_visible_fraction: 0.20
max_attempts: 10
patch_size: 2
mam:
  geometry: joint_patch
  eta_uniform: 0.5
  temperature: 1.0
  finger_weights: [0.60, 0.25, 0.15]
  scale: positive_train_p95_per_part_feature
  score_clip: 2.0
  ratio_range: [0.08, 0.16]
  per_part_count: proportional_valid
  score_cache_version: native_fk_v1
train:
  dataset_scope: phoenix_only
  seed: 17
  cadence: native_loader
  ssl_rung_updates: [8000, 20000, 40000]
  # use fixed max-horizon LR/EMA schedule, not restart at each rung
```

X01-U changes only ID and `eta_uniform:1.0`/policy slot name Uj. KIN config: anchor_fraction .20, separation_seconds .12, native timestamp, groups equal normalized, patch-protected anchors, KA lengths .16/.24/.32, KB 1–4 patches, choose one window; control bank stores template/eligible support. Save resolved config, source/asset/split hashes, dataset/crop and mask RNG, model seed, initial checkpoint SHA, schedule horizon, optimizer/EMA, requested/effective family, examples/frames/target counts, FLOPs/runtime, metrics/CI, status and rejection reason. `stage` names SSL/CODEC/REFINE/FLOW/LENGTH; candidate prefix X avoids C1 ambiguity. All paths/new functions in this document are design interfaces, not existing runnable modules.

## 8. Resource-efficient experiment order and candidate scoring

### 8.1 Existing seed17 repair comes first

Historical 20fps run poor hand JPE vs SignRAE, overfit flow after ~26k, teacher raw loss best4k despite higher later context sensitivity. Cannot attribute to masks. Before any new sweep run existing artifact dev diagnostics (not new training on test): oracle codec vs generated at same length, true/shuffled caption, C4 checkpoints around26k, duration oracle vs predicted, teacher4k/80k frozen probes, C2 vs C3 with same latent and generated samples. Then lock native cadence recipe and fair reference. No reuse historical 20fps scores as direct baseline for native25. Drop C3 clean-only decoder refinement if generated latent eval not better; keep it common across candidate comparison. Use 40k flow cap initially, early stopping by dev sampled generation, not solely velocity MSE. These are v2 fixes, not evidence a particular mask improves. 

### 8.2 Sequential priority (additional runs, not all table rows)

| Round | Action | Promotion rule |
|---|---|---|
| 0 | no-GPU mask audit, 500 train clips/corpus×16 masks, 50/30 train/dev FAST overlay if relevant | legal, coverage, source dependencies, match controls, skip duplicates; log actual acceptance |
| 1 | v2 P0 J/R/C4 (+C0/C7/C5 as budget/audit permits) at 8k SSL | obtain stable same-recipe anchors, frozen probes, choose best base mixture, don't re-run identical configs |
| 2 | four extension runs: X01-U/M and X02-U/K (or J-based pairs), 8k SSL | promote pairs jointly, not just treatment; check hand/geometry, dynamics and collapse |
| 3 | 20k SSL cumulative for promising pair(s) and strong reference; cheap codec 4k + flow 8k, fixed held-out screen dev | actual generated motion decides, retain one near-tie or diverse rescue; if proxy misleading widen |
| 4 | conditional X03 A/B attribution or X04 short CAM, only if prior result motivates; G and FAST later after no-train gates | matched control and minimum relevant difference, not random search |
| 5 | finalists 40k SSL, 20k codec/20k flow pilot; full validation predicted duration | compare frozen candidate and baseline, confirm robustness |
| 6 | full confirmation locked seeds, union pretrain and per-corpus downstream, then final test | multiple seeds, no iterative test tuning |

If budget only permits two additional SSL runs, choose X01-U/M first (no segmentation, cheap score caching) or X02-U/K if pilot shows temporal error dominant and KIN coverage good. If C4 not yet trained, run C4/J first. Four extension 8k runs =32k SSL updates instead of 4×80k=320k (90% fewer SSL updates at this initial rung only); not total cost estimate. 20k promotion increment 12k per run, and changed teacher requires fresh codec/flow. Use measured native throughput rather than 20fps logs. 

For MAE, cheap oracle codec naturally available; for JEPA, frozen linear ridge probe at fixed frame/part alignment, then small full-H and compact-Z decoder. Probes cannot guarantee generability. Use same train fitting subset, same fixed dev probe bank and targets (geodesic error, fingertip mm, body-relative wrist mm, relative hand vector, angular and linear dynamics); compare teacher 4k/8k/20k with same probes, random frozen baseline. Do not rank raw latent loss across moving EMA targets. Monitor cross-example variance/effective rank (not just tokenwise LN), context shuffle gap, representation reconstruction; no arbitrary preference for maximum rank. Use perturbation tests and mask-only positional baseline. Compare probe rankings with sampled generation across ≥3, preferably ≥5 promoted runs, Spearman/Kendall uncertainty; if poor concordance (e.g. rho<.5 heuristic), stop aggressive elimination. Keep near ties. Same SSL horizon schedules for all rungs; resuming from 8k checkpoint is valid only if optimizer/EMA/data state and planned schedule preserved. No shared flow warm-start across different latent spaces; cache frozen features and text when legal, FK reference once. 

### 8.3 Metric hierarchy and scoring

Primary final metrics on generated dev motion, predicted duration, exact same protocol (§10). Reference J-only or fixed R0N for repo, not historic 20fps. For corpus `d`:

```
E_geo(d) = .45 ln(JPE_hand / ref_hand)
         + .25 ln(JPE_body / ref_body)
         + .20 ln(PA_hand / ref_pa_hand)
         + .10 ln(PA_body_ua / ref_pa_body_ua)
E_macro = mean_d E_geo(d)
Q = -E_macro   # higher better for interaction analysis
relative_gain_percent = 100*(1-exp(E_macro))
```

This is proposed operational selection score (v2), not official SOKE metric; all errors positive finite, reference same ID/sampler/protocol/budget. Body_full PA separate until official convention resolved. Do not score partially missing values. Use both geo score and individual metrics. Macro-average across corpora equally; PHX screening provisional. Report same score for oracle-duration diagnostic separately, never substitute it for predicted length rank. 

Guardrails (predeclare v2 thresholds as hypotheses): valid coverage 100% benchmark IDs, no collapse, JPE body/hand not >5% worse than reference absent predeclared reason, duration MAE/bias in seconds, physical speed/accel ratios .70–1.30 plus temporal alignment/static/jitter diagnostics, semantic BT noninferiority (e.g. −1 BLEU point, same frozen scorer, corpus bootstrap). Dynamics ratio ~1 is insufficient evidence (seed17). If official BT unavailable internal BT named separately; without scorer or fluent signer evidence winner is geometry-provisional, not semantic winner. Supplement global wrist location and orientation metrics because wrist-aligned JPE can hide misplaced hands; report oracle-aligned frame metrics, generated sequence metric alignment defined before comparison. Distinguish accumulated DTW meters from per-step mm, avoid gaming duration by inspecting per-step DTW and signed length bias. 

**Mask-specific diagnostic table**

| Treatment | Expected knowledge | Targeted check (not primary winner criterion) | Failure sign |
|---|---|---|---|
| Cs vs Cs0/Cl | cross-hand coordination | hand FK, inter-hand vector; activity bins, opposite hand ablation; same-hand interpolation baseline | benefit only static hand / short interpolation |
| Mj vs Uj | dynamic fine articulation | handshape angular error, fingertip displacement, native speed/accel, high/low energy quantile bins | high-energy improvement with static handshape degradation; PGT jitter |
| KA vs K0A | salient pose recovery | anchor error using fixed held-out mining bank, compare SLERP | gain only from prior mask location |
| KB vs K0B | in-between movement | gap interior error vs interpolation, path/velocity error | B cannot beat SLERP or all gaps trivial |
| Gnear vs G0 | signing geometry | signed HH/HB/FF relation error by proximity quartile; global location | same mask distribution or no relation gain |
| FG vs FG0 | coarticulation proxy | accepted gap diagnostics, velocity and continuity, eligible coverage | learns pauses or noisy labels |

For generated clips with different lengths, diagnostic phase/anchor errors need a declared alignment (e.g. common full-body DTW path for relational geometry, not separately align both hands); no GT anchor supplied at inference. Phase timings measured physically on native timestamps, not repeated reference frames as if physical samples. Report confidence/quality bin strata when available. 

### 8.4 Complementarity and uncertainty

All scores use same dev IDs, fixed noise per ID, true prompt, same sampler and duration protocol. Pair treatment/control on matched seed/crop/count and report `delta=Q(treatment)-Q(control)`. Use 2,000 paired bootstrap resamples clustered by source video/signer where available; recompute all corpus metrics including BLEU each draw, recompute normalized E using paired ref, report 95% CI. Bootstrap clips not training variance; confirm with ≥3 seeds 17/29/43 if affordable. Exploratory screening one seed not conclusive. Predefine minimal practical gain e.g. 2% composite geometric improvement, not statistically validated threshold; near ties retain both or simpler if uncertain. Confirm locked contrast vs strong baseline, report all attempted candidates and multiple testing caveat (Holm if multiple confirmatory claims). No winner if no pass.

`Q(X02-K) > max(Q(X03-A),Q(X03-B))` supports combined policy at same conditional budget, not proof unique knowledge. Compare matched random A/B mixtures as well. X08 interaction `I = Q(X08-11)-Q(X08-10)-Q(X08-01)+Q(X08-00)` with paired bootstrap and seed variation. Positive I indicates conditional synergy of placement awareness, negative I may indicate redundancy/conflict; not general causal proof. Do not conclude synergy from one seed. Gradient cosine between family gradients on same mini-batch (optional) is a diagnostic, not sufficient evidence. 

Dev split suggested frozen 128 screen/391 remainder PHX if available; if dev has already been extensively used, state limitation. Lock candidate and hyperparameters before final full dev and test; use confirmation dev only for predeclared decisions, no iterative redesign. Use common eligible subset diagnostics plus all-data policy results to avoid selective bias. Multilingual union winners need re-evaluation on every corpus; proxy ranking from PHX may not transfer.

## 9. Applying the library to four methods (keep objectives distinct)

| Method | Input / encoder | Mask effect | Training objective unchanged | Reuse |
|---|---|---|---|---|
| 01 MAE v2 | 40×6, p2 joint-time | hide complete joint/patch, reconstruct full available pose | v2 rotation/FK/hand/location/velocity; same clean and hidden weighting for all | separate pretraining |
| MotionMaestro-SLP variant (prior discussion) | 40×6, graph-temporal joint-preserving AE, stride matched to latent | mask before temporal conv | same reconstruction rule across candidates, decoder refinement if justified | separate architecture study, not compare mask and backbone jointly |
| 02 JEPA v2 | same joint-time backbone | predict selected hidden valid joint-patch latents | EMA teacher, common Smooth L1, no motion/relation head first | share SSL teacher with 03 |
| 03 JEPA+RAE | same JEPA; frozen encoder, compact codec | same SSL checkpoint as 02; codec clean | fixed compressor/decoder/flow, compare actual generated poses | reuse exact teacher if data/normalization/cadence match |
| 04 SSL_SLP R1 | frame token, p1, normalized SOKE feature + velocity | frame×group mask; extend native trajectory sampler | original all-valid-frame teacher feature prediction (not joint target selection) | independent frame encoder training |
| 04 SSL_SLP R2 | import core joint-time encoder via trainable adapter | inherited core policy | retrain codec and flow; matched encoder baseline | reuse 02/03 teacher only if exact compatible |

No candidate-specific architecture tuning. MAE may rank differently from JEPA, R1 may rank differently from joint-time JEPA; if transferring finalist only, claim limited tested subset. For MAE start clean-only, J/R and selected paired extension as budget allows; for JEPA teacher mode and RAE reuse teacher, then run separate downstream head. For MotionMaestro-SLP, keep joint-preserving architecture and mask semantics; stride may differ from patch sampling grid, ensure raw masks applied before temporal convolution, don't assume latent patch target equivalence (AE reconstructs physical input). Hold generation backbone constant when comparing masks. 

**Repo integration, based on source snapshot already audited in 04 v2**: `Hieuvu4438/SSL_SLP` commit `29c6a70f5c54e86a3cb5df1527f7e3a1e2fa694c`; do not claim current branch unchanged without checking. `data.py::sample_group_mask` returns [B,42] (joint/chain/hand whole trajectories), `SignJEPA.channel_mask` projects pose+velocity channels; `masked_inputs` currently broadcasts over time, `loss` predicts clean frame features over valid frames. Add framewise `[B,T,G]` masks (legacy [B,G] expand exact), use native manual group set 0:40 for new strategies. Repo original 42 groups include jaw/expr and historical flow output 133D; run original reproduction separately. For matched manual-only R1 baseline neutralize face input/target in raw coordinate space and exclude jaw/expr from learning/supervision or drop channels consistently as specified in 04; keep exact same manual adapter for all R1 candidates. Report recipe change vs legacy. Do not compare manual-only treatment with full-face historical baseline as mask-only improvement.

**Velocity stencil closure**: with frame pose hidden channel `h[t,c]`, velocity hidden at t if h[t,c] OR h[t-1,c]; for t0 boundary zero deterministic, invalid prev frames not targets. Use valid frame mask and both source validity; no leakage through first difference on next frame. For whole trajectory this matches legacy broadcasting for valid channels (test equality). If velocity input is normalized feature difference (repo) preserve it for R1; offline MAM saliency uses physical SO(3)/FK, not normalized differences. Source cache not passed as input. 

```python
# repo R1 logical code, 133 or verified manual adapter channels
pose_hidden = (group_mask.float() @ pose_members.float()) > 0
prev_hidden = torch.cat([torch.zeros_like(pose_hidden[:, :1]), pose_hidden[:, :-1]], 1)
vel_hidden = pose_hidden | prev_hidden
# add invalid stencil mask where prev or current unavailable; t0 set explicit convention
channel_hidden = torch.cat([pose_hidden, vel_hidden], -1)
u_visible = torch.where(channel_hidden, learned_mask_values, clean_pose_velocity)
# existing FrameEncoder and predictor predict frame teacher target over valid frames
```

If repo `group_channel_matrix` returns 266 membership, use only verified pose half for pose mask; not multiply twice. Keep mask_value shape and checkpoint compatibility when possible. Change training criterion to pass batch values, lengths, crop offset, IDs/timestamps/sidecar into sampler; maintain deterministic validation masks. Existing stage selection uses different feature layers for downstream extraction; do not change all-valid-frame loss to masked-frame-only without separate objective ablation. Baseline `R0N` original unit_probs joint .4 chain .4 hand .2 ratio .3, time constant (manual variant adjust group mapping and budget). For native repo-specific throughput, calibrate 8k etc rather than assume core speed. R2 adapter converts p2 joint features to framewise codec input, valid-aware unpatch/upsample with no GT skip; same adapter for R2-J and R2-X winner; new checkpoint/stat/cache. 

## 10. SOKE evaluation — unchanged mandatory contract

Use uploaded `SOKE_EVALUATION_PROTOCOL.md` and v2 §1. PHOENIX native 25fps source; train data 7,092 available fits vs official 7,096; dev519/test642 per uploaded run; audit other corpora IDs actual release (How2Sign may differ video counts). No test mask mining/statistics, no test checkpoint selection. No new 20fps runs. How2Sign >24 subsample exact upstream rule, CSL verify actual loader; cadence not universal. For benchmark reference apply official length preprocessing <40 integer linspace to40, >400 to400, else center crop to multiple4, as uploaded protocol. SSL mask mining native pre-crop, not synthetic repeated reference frames. Flow paired preprocessing/duration target aligned benchmark convention. Prediction predicted length no crop to reference, native cadence, one sample per ID, fixed sampler/guidance/noise; compare oracle length separately. Export 120 axis-angle manual channels + 13 raw zero jaw/expr then SOKE release normalization; never put normalized zeros for neutral. Main reference original expression, matched manual neutral diagnostic separately. Verify SMPL-X neutral shape, hand_mean, regressors/indices and official stats. Body 12, hands 21 each. Root translation alignment JPE (pelvis/body, wrist/each hand), per-pair similarity alignment PA; independent DTW accumulated path cost in meters (not divided by path), mean across clips, hands average. Keep both PA body_full and body_ua until official Table1 convention resolved. Preserve all mandatory metrics and scorer provenance. User protocol states parity smoke checks, but rerun on new pipeline; not executed here. Official BLEU-4 scorer not yet verified, keep unavailable and internal BLEU labeled. Pin SOKE revision `5cbc55d84b5a7cbf05a9cf020c468052e8d94d00`, check official source, exact IDs and reference arrays, numeric parity before claiming benchmark. See [SOKE paper](https://arxiv.org/abs/2411.17799) and [upstream code](https://github.com/2000ZRL/SOKE/tree/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00).

## 11. Unit tests and deliverables before launch

| Test | Required expected result |
|---|---|
| mask ratios | correct 40-joint denominator, patch/frame counts, no padding, union count once |
| static / invalid motion | Mj uniform fallback, finite, no high score for missing tracking; eta1 exactly Uj |
| internal finger vs wrist motion | local rotation saliency responds to finger changes while wrist stationary; path response independent |
| derived velocity | mutate hidden raw value with fixed mask, visible student channels identical including next velocity; legacy whole-trajectory parity |
| FK source | wrist center unchanged under own rotation in ideal FK, verify actual landmark behavior; parent changes relation; reference retained |
| GRM degeneracy | Gs vs H/W template equivalence detection, no separate training if identical |
| CATM | all O/invalid no anchors; repeated B parser cases per source; no gap adjacent segments; no bridge across rejected segment |
| KIN patch | anchors in same patch dedup, protected patch never hidden in B; after crop preserve true aligned anchors; short clips fallback legal |
| interpolation baseline | no hidden raw used; SLERP short arc, no interpolation across invalid spans |
| deterministic controls | same candidate set/count, seed/crop/mask templates; shuffled metadata control distinct only location |
| fallback | requested/effective counts, matched support, no silent skip or fill; if high fallback report intended strategy not actually evaluated |
| eval parity | exact ID coverage, raw neutral export, cadence, upstream DTW alignment/aggregation numeric tests |

Implementation checklist: mask bank module and policy registry; native cache writer + split guards; CLI mask-audit report (no training); fixed probe and validation mask bank; run registry and promotion script; checkpoint and statistics versioning; test access ledger. In plots show per-part target coverage, actual ratio, span seconds, MAM energy/low-motion bins, KIN anchor density and error quantiles, FAST eligible coverage/parser, GRM relation source and proximity distributions; fixed metric reports with CIs. Don't start training until geometry unit tests pass. 

## 12. Final recommended launch

1. Reuse seed17 diagnostics and native25 recipe correction per files 03/05; run J-only and C4 same recipe if not already done.
2. Implement Cs, Mj/Uj, KA/KB and controls; no-training audit first. Cs is merge/short variant, not new independent core objective. 
3. Run X01-U/M and X02-U/K at 8k, or corresponding J-based pairs if J dominates; promote pairs jointly by probes plus cheap generation; score final by actual SOKE-compatible dev outputs.
4. If CATM gain, isolate A/B using X03; if CAM short spans distinct, X04; only if geometry failure persists and GRM distinct, X05; only if FAST data provenance/alignment passes, X06/X07. X08 only after both MAM/KIN improve individually, then interaction factorial. No full Cartesian grid, no four-family mixture required.
5. Carry best candidates and controls into MAE, JEPA teacher, RAE, repo R1/R2 with method-specific baselines; do not assume transferable rankings. 

**Limits:** no actual SOKE archives, FAST weights/inference or new training were executed in this review. Fulltexts of some cited papers not retrievable; source detailed paper claims treated as reported by source, not independently established. Mask span, sampling weights, thresholds, rung steps and score weights are testable design decisions, not validated optima. Goal is best candidate among tested policies under locked protocol, not proof of global optimality or complete sign-language intelligibility. A strong single strategy may remain best. 
