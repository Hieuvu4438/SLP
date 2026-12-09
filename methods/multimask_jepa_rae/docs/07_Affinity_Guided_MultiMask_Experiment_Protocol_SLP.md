# 07 — Affinity-guided Multi-Mask Selection for 3D Sign Language Production

**Protocol v3 · 08/12/2026 · Research specification, chưa chạy thực nghiệm**

**Main method:** Multi-Mask JEPA + Compact RAE (Method C trong `03_MultiMask_JEPA_RAE_SLP_v2.md`). **Downstream duy nhất:** text-to-3D manual sign motion. Phạm vi mở rộng: Method A (MAE), Method B (JEPA teacher + pose FM), SSL_SLP R1/R2. Tài liệu này là kế hoạch lựa chọn candidate, không phải thay toàn bộ architecture. Thay thế thứ tự search và selection rule ở file 03/05/06 nếu có mâu thuẫn; các data contract, masking primitives, evaluator và architecture đã khóa vẫn được giữ. Các con số budget/threshold dưới đây là thiết kế thí nghiệm, không phải kết quả SLP đã quan sát.

## 0. Executive decision — cần làm gì, không làm gì

Báo cáo `bao_cao_multi_masking_SSL_SLP(1).md` có ba tầng đúng: mask-to-mask, mask-to-downstream proxy, actual downstream transfer. Tuy nhiên, hai loại gradient alignment chỉ đo tương tác tại checkpoint, không đo directamente chất lượng sign production. Đặc biệt, ở Method C, encoder frozen và latent được cache khi train flow; không tồn tại gradient downstream trực tiếp tới encoder trong pipeline thật. Không thể dùng cosine với gradient đó để chọn mask.

**Quyết định:** dùng một common reference trajectory để đo gradient/affinity của các masking families; dùng cheap actual SLP runs để hiệu chỉnh và kiểm chứng. Giảm search space bằng loại redundancy cấu trúc, sau đó chọn pairs/triples/quads có lý do và một số đối chứng có affinity thấp. Không tối đa hóa cosine và không train mọi tổ hợp full end-to-end. Không sử dụng PCGrad/Auto-Lambda làm mặc định; chúng là interventions sau khi xác nhận vấn đề.

```mermaid
flowchart TD
 A[Audit SOKE native pose / mask library] --> B[Common reference JEPA: five primitive families]
 B --> C[Gradient Gram + held-out TAG-style virtual update]
 B --> D[Frozen clean-motion probes and proxy heads]
 C --> E[Rank and stratify combinations: pairs triples quads]
 D --> E
 E --> F[Independent short SSL runs + matched singles]
 F --> G[Full-H / compact codec pilots]
 G --> H[Short text-conditioned flow on each latent space]
 H --> I[Calibrate signal vs measured downstream gain]
 I --> J[Promote finalists and required subset controls]
 J --> K[Full training, multiple seeds, locked SOKE evaluation]
```

Research questions (preregister): RQ1 local optimization: mask nào làm tăng/giảm loss mask khác, khi nào, ở layer nào? RQ2 representation: mixture giữ thêm thông tin handshape/location/coordination/dynamics hay chỉ học trùng lặp? RQ3 transfer: mixture có tốt hơn strongest single và parent subsets trong cùng budget trên SLP? RQ4 prediction: early affinity, probes và pilot generation có dự đoán được transfer thực tế không? RQ5 cost: bao nhiêu GPU-hours tiết kiệm được với regret chấp nhận được? RQ6 generalization: kết quả ổn định giữa seed, objective và corpus hay không?

### 0.1 Các nguồn nội bộ đã đọc lại

- Báo cáo upload ngày 08/12/2026, 531 dòng: §§3–5 (gradient/TAG/DGA), §§6–7 (probes/gain), §§8–11 (protocol/statistics), §13 (bibliography).
- `slp_methods_v2/03_MultiMask_JEPA_RAE_SLP_v2.md` §§1–5,7: 40 joints, patch2, dense factorized encoder, EMA, compact part codec, flow, duration, repair seed17.
- `01_MultiMask_MAE_SLP_v2.md` §7; `02_MultiMask_JEPA_SLP_v2.md` §7; `04_SSL_SLP_MultiMask_Integration.md` §7: interfaces khác nhau. `05_Fast_Candidate_Selection_Protocol.md`: multi-fidelity, proxy calibration, budgets.
- `06_Masking_Strategy_Review_and_Candidate_Extension.md` §§3–9: Cs/Cl, Mj/Uj, Gnear/G0, KA/KB/K0A/K0B, FAST; toàn bộ X-series. `SLP_Masking_Strategies_CAM_MAM_GRM_CATM(1).md`: đặc tả nguồn.
- `SOKE_EVALUATION_PROTOCOL.md` §§1–5 và `PHOENIX_SEED17_TRAINING.csv`: giao thức nội bộ, historical evidence. Chưa chạy lại evaluator, source repo mới nhất hoặc GPU trong lượt này. Không xem các source code paths được nhắc tới trong tài liệu là executable files đã được kiểm tra lại.

## 1. Literature verification — paper thực sự nói gì?

Ký hiệu evidence: **F** = đã truy cập phần toàn văn liên quan; **A** = trang abstract/proceedings đã truy cập nhưng không xác minh toàn bộ chi tiết method; **L** = tài liệu local hoặc previously specified, không dùng như independent external verification. Link tới paper gốc ở mỗi hàng. Ngày truy cập 08/12/2026. Đây là targeted verification, không phải systematic review. Không cần đọc mọi appendix của tất cả paper để kiểm tra một claim; không khẳng định đã đọc toàn bộ khi chỉ đọc phần liên quan.

| Báo cáo | Verification / intuition | Quyết định cho SLP |
|---|---|---|
| [1] Yu et al., [PCGrad, NeurIPS 2020](https://arxiv.org/pdf/2001.06782), §2.2–2.3 (F) | Định nghĩa conflict theo cosine âm, magnitude similarity đúng; interference bất lợi liên quan cùng lúc direction, imbalance, curvature. Không phải mọi conflict có hại. | Giữ cosine, norm, conflict rate như diagnostics. Không threshold loại mask. PCGrad chỉ causal intervention phụ. |
| [2] Fifty et al., [TAG, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/file/e77910ebb93b511588557806310f78f1-Paper.pdf), §4.1 Eq.1, §4.2, §5.2 (F) | Relative loss change sau update shared params; fixed head/batch. Group ≥3 xấp xỉ incoming pairwise affinities; đo xuyên training. Bài gốc chọn nhiều networks phục vụ tasks khác nhau dưới inference budget; theoretical result có giả định convex/smooth/equal norm. | Dùng common reference trajectory và finite-step measurement. Không dùng thuật toán chọn networks hoặc guarantees nguyên xi: SLP chỉ cần một encoder. |
| [3] Du et al., [Adapting Auxiliary Losses Using Gradient Similarity](https://arxiv.org/pdf/1812.02224), Eq.3 (F) | Gradient cosine làm weight của auxiliary task trong optimization cùng main objective. Bảo đảm theo điều kiện của định lý không đồng nghĩa tăng tốc hoặc đảm bảo positive transfer. | DGA chỉ hợp lệ với differentiable proxy cùng encoder, không áp trực tiếp cached latent flow. Không adaptive clipping weight khi đo. |
| [4] Liu et al., [Auto-Lambda, TMLR 2022](https://arxiv.org/pdf/2202.03091) (F, abstract/background) | Meta-learning task weights thông qua validation objective, task relation thay đổi theo thời gian. | Mượn intuition validation-aware; không gọi virtual probe-loss change là Auto-Lambda, không thêm bilevel optimization ở vòng chính. |
| [5] Standley et al., [Which Tasks Should Be Learned Together?, ICML 2020](https://proceedings.mlr.press/v119/standley20a.html) (A) | Task subset comparison dưới trade-off time/accuracy, có hợp tác và cạnh tranh. | Xác nhận bằng actual subset training, không phải chỉ gradients. |
| [6] Ayman et al., [ETAP, ICLR 2026](https://arxiv.org/pdf/2602.18591), §3.1 Eq.5–7, §3.2, §4.2, Appendix D (F) | First-order loss-normalized gradient/update score; ensemble học mapping và residual correction từ ground-truth gains của một số nhóm. Không chỉ là trung bình cosine. |
| [7] Guo et al., [Task Conflict Calibration (TC²)](https://arxiv.org/pdf/2511.13787), Empirical Evidence, Fig.1 (F) | Tách batch thành support/query tasks kiểu meta-learning, SimCLR trên ảnh; quan sát correlation conflict và transfer ở các run. Không phải masking-family experiment. | Động lực kiểm tra fluctuation/conflict và seeds, không bê causal model/theorem hay mask threshold. |
| [8] Hu et al., [SignBERT+, TPAMI 2023](https://arxiv.org/pdf/2305.04868), Fig.2/§3 (F) | Mask joint/frame/clip trên 2D hand poses với hand-model-aware reconstruction, downstream understanding. | Giữ local/part/temporal families; không coi recognition ablation là bằng chứng SLP. |
| [9] Yuan et al., [MoGenTS, NeurIPS 2024](https://arxiv.org/pdf/2409.17686), §3.3–3.5 (F) | Joint-preserving VQ quantization, temporal random frame masking rồi spatial random masking trên các frame còn lại; tác giả cũng thử graph masking và báo simple random hiệu quả nhất trong thiết lập đó. | Hỗ trợ giữ joint-time grid và random baseline. Đây là composed mask của text-conditioned generative model, không phải mixture SSL, không dùng gradient cộng của hai masks để mô tả union. |
| [10–11] Saunders et al., [Progressive Transformers ECCV 2020](https://arxiv.org/abs/2004.14874) (A), [IJCV 2021](https://doi.org/10.1007/s11263-021-01457-9) (F, article) | Continuous production, back-translation là proxy cho nội dung. | Dùng fixed scorer, không đồng nhất BLEU với intelligibility. |
| [12] Walsh et al., [SLRTP2025](https://arxiv.org/pdf/2508.06951), §5/7, Tables 2–3 (F) | Challenge đo pose/text/distance; phân tích under-articulation và duration confounds. | Bổ sung dynamics/duration/semantic diagnostics. Không thay SOKE DTW bằng challenge DTW-MJE. |
| [13] Kornblith et al., [CKA, ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html) (A) | So sánh geometry của representations. | Optional, không suy ra redundancy hay transfer chỉ từ CKA cao/thấp. |
| [14–15] [MAE CVPR 2022](https://arxiv.org/abs/2111.06377), [I-JEPA CVPR 2023](https://arxiv.org/abs/2301.08243) (A) | Raw reconstruction và target-feature prediction là objectives khác nhau. | Tách hai objective studies, không so raw SSL losses. |

**ETAP — lưu ý quan trọng:** Table 2 của paper cho thấy pairwise affinity correlation chưa cao ngay cả ở domains gốc (TAG 0.10–0.43, ETAP 0.32–0.47 trên bốn benchmarks). Table 3 và §3.2 cho thấy nhu cầu có ground-truth group gains để fit predictor. Đây là lý do không lấy rank affinity làm ground truth, không fit ETAP spline/residual trên vài SLP combinations. Việc báo cáo cho ETAP trong bảng trên thiếu một quyết định: giữ first-order score làm cheap approximation; chưa dùng ensemble regressor đến khi có đủ independent held-out combinations. Những số correlation này chỉ mô tả benchmark ETAP, không phải expected SLP correlation.

Các nguồn bổ sung:

- [V-JEPA, Bardes et al. 2024](https://arxiv.org/pdf/2404.08471), Appendix B (F): hai spatial mask scales trên cùng video, target representation được tính một lần, online/predictor forward riêng. Mượn efficiency cho diagnostic multi-view, không bắt buộc đổi training từ alternating sang multi-view. Không đồng nhất short/long spatial blocks với short/long finger spans.
- MotionMaestro PDF local, §3.1/3.2, Appendix D (L): chung tokenizer với masked+clean inputs, graph-temporal reconstruction, clean decoder refinement, conditional latent flow. Mask conditions phục vụ nhiều tasks. Dùng làm motivation MAE, không chứng minh phối hợp cụ thể của masks SLP hoặc JEPA.
- [SOKE, ICCV 2025](https://arxiv.org/html/2411.17799v3), §3–4, Tables 1,3,4 (F): part-wise tokenization, evaluation body/hand DTW và B-T BLEU-4, multilingual scaling. Không phải joint-time JEPA. Giữ reference protocol. SOKE Table 1 không phải các số seed17 hoặc SignRAE internal.
- [Hyperband](https://jmlr.org/papers/v18/16-558.html) (A) và [Successive Halving](https://proceedings.mlr.press/v51/jamieson16.html) (cơ sở đã ghi file05): cấp phát budget theo các mức fidelity. Protocol dưới đây là successive-halving-inspired với protected controls, không tuyên bố triển khai đầy đủ Hyperband hoặc guarantee tối ưu.
- MAMP, SignSparK, MoRAE, GRM sources, phonology trong file06 vẫn là motivation cho mask geometry. Không dựa trên numerical ablations của các paper đó để quyết định thắng/thua trong lượt này vì chưa kiểm lại toàn văn liên quan. Với FAST, vẫn cần audit actual timestamps/PGT. Không cần thêm face, external sign segmentor hoặc VQ vào core để tính metrics.

### 1.1 Những điểm báo cáo cần sửa trước implementation

| Vấn đề | Verifier decision |
|---|---|
| GCS dương/âm, GCR | Công thức đúng cho cùng checkpoint/gradient convention. Dấu chỉ dự đoán small SGD step. Không dùng ngưỡng phổ quát; group mean có thể giấu cặp xung đột. |
| `g_S=sum p_i g_i` | Đúng cho expected gradient tại checkpoint nếu sample distribution cố định, không phải expected AdamW update hoặc group training trajectory. Nếu batch loss tính theo toàn số target slots, effective family weights khác p_i; sửa reduction. |
| TAG direction | Đúng; same-batch version sát paper. Dùng thêm held-out batch để giảm self-batch optimism, gọi TAG-style held-out. Denominator nhỏ/zero phải đánh dấu NA, không silently eps thành điểm cao. |
| Shared head | Báo cáo dùng task-specific heads; ta có shared predictor. Đo encoder-only primary với predictor frozen, thêm joint encoder+predictor diagnostic trên vài cặp nếu cần. EMA fixed. Không coi frozen-head virtual step là real train step. |
| Group incoming mean | Đúng với equal pair averaging, không tương đương arbitrary weighted group. Dùng actual p_i renormalize excluding i. Pairwise first-order không mô tả curvature hay higher-order training. |
| DGA/SLP affinity | Main C4 flow cached/frozen target: gradient không tồn tại. Bật requires_grad xuyên label có thể tạo target-moving shortcut. Chỉ dùng explicit fitted proxy, không gọi main SLP gradient. |
| CKA | Formula đúng với centered sample matrices; optional. Dense token position encoding có thể dominate similarity. Kiểm tra centered per position, part-specific, variance. |
| Δbest, MC, LOO | Đúng; chỉ so same recipe/budget. Δbest âm không tự chứng minh gradient conflict; thêm mask làm giảm exposure của masks cũ. Cần control dilution hoặc gọi fixed-budget underperformance. |
| BLEU, WER, DTW-MJE | Đúng như metric phụ, nhưng official comparison phải SOKE body/hand JPE & PA-JPE + B-T BLEU-4. DTW-MJE của challenge không thay thế. WER phân biệt spoken-text WER vs gloss WER, không tự đưa gloss vào generation. |
| Pearson/R²/F1 | Correlation dùng cho kiểm định dự đoán, không chọn ngưỡng sau khi xem kết quả. R² của fitted predictor trên held-out, không phải bình phương Pearson mặc định. F1/AUROC cần đủ 2 lớp. N nhỏ, groups share baselines. |
| 15 subsets của 4 | Đúng 4+6+4+1. Nhưng library thực tế lớn hơn và overlapping; không brute-force cả library. |
| Việc đo trên all-mask model | Hợp lý để kiểm soát checkpoint, song common reference có thể bias do mixture/teacher. Đo lại actual subgroup trajectories; không coi quan hệ bất biến. |

## 2. Khóa kiến trúc, dữ liệu và training estimand

### 2.1 Data contract (không lặp lỗi 20 FPS)

- SOKE PGT: PHOENIX-2014T DGS, CSL-Daily CSL, How2Sign ASL. PHOENIX 7,092/519/642 clips theo run seed17, phải audit lại native assets, 4 train IDs chênh corpus gốc; split không overlap. PHX native 25 FPS **train, dev, test**. CSL và H2S theo đúng upstream loader, H2S downsample >24 theo release, không đặt tất cả 25. Ghi timestamp, effective FPS và source index. Không upsample dữ liệu 20 cũ rồi gọi native. Không dùng external data trong core.
- 133D export = 30 body + 45 LH + 45 RH + 3 jaw + 10 expression. Model input 40 local rotations ×6 = 240D. 10 body, 15/15 hand. Không face/non-manual stream; neck/head rotation giữ như manual adapter. Joint mapping/finger ordering và hand mean SMPL-X phải lấy từ adapter đã audit. Không mặc định 41 hoặc 42 rotation joints. 12 body/21 mỗi hand là **evaluation landmarks**, không phải slots input.
- `X[B,T,40,6]` normalized bằng train-only mean/std; FK/saliency lấy physical rotations FP32, valid mask; train normalization khác release SOKE normalization. No raw velocities/FK input trong core. Validity `A`, artificial hidden `M`, context `O=A&~M`, target `S=A&M`. Mask toàn 6 channels, trước contextual aggregation/patch. Patch2 (80 ms tại PHX25). Odd T padded invalid. Hidden values mutation test. Temporal span tính giây rồi round về patch. Rebuild statistics native.
- Freeze data order, crop schedule, bucket/microbatch, optimizer accumulation, seeds. Core screen PHX-only, crop 64/96/128/192 native frames để giảm cost (2.56/3.84/5.12/7.68 s), nếu muốn duration-faithful v1 dùng 80/120/160/240 nhưng không trộn hai recipe. Full downstream paired train trên reference length contract v2 (SOKE min40/max400/center crop), physical probes dùng native uncropped timestamps. Pad invalid; không lấy GT duration ở main inference.
- Train-only fit SSL, normalizer, saliency scales, mining anchors, probe heads, codec, flow, length. Tách fixed dev_screen 128 và dev_confirm 391 bằng hash seed17 stratified length và signer/source nếu biết, lưu manifest; không tái chia theo kết quả. Nếu source groups không cho đúng 128, ghi actual counts. Dev đã dùng nhiều ở historical work: không coi confirm hoàn toàn độc lập với mọi quyết định cũ. Test đã quan sát seed17, không dùng tiếp để tune. Final locked test một lần; nếu muốn unbiased new test cần external held-out chưa thấy.

### 2.2 Architecture Method C — giữ nguyên trong search

| Stage | Module / contract | Candidate-dependent? |
|---|---|---|
| SSL | Body projection + shared hand stem, side/joint/time embeddings; dense `H[B,K,40,192]`, K=ceil(T/2); local graph/part attention 2 blocks, global factorized ST 4 blocks, 6 heads, FFN4; temporal local ±8 patches; predictor width128, 4 heads, 3 blocks, target queries; EMA teacher | Có, chỉ mask sampling đổi. Online & EMA init giống nhau; cùng predictor. |
| Codec | Frozen chosen EMA teacher clean H; attention pooling 3 part tokens `[K,3,64]`; decoder joint query expansion w192 2 local+2 global, rot6d output; không skip qua bottleneck | Train mới riêng cho mỗi teacher; cùng architecture, budget, loss weights |
| Refine | Frozen encoder/compressor, decoder-only clean refinement | Optional khóa chung, default OFF pilot; chỉ bật full nếu repair chứng minh có lợi |
| Flow | Text-conditioned latent FM, latent normalized train-only; w384 8 blocks 8 heads; frozen mBART-large-cc25; 10% text dropout; same duration conditioning/solver | Train mới riêng cho latent space. Không reuse flow across teachers. |
| Length | Frozen text + language ID, head log1p native benchmark frame count | Dùng chung trong corpus/recipe nếu text model fixed; train một lần |

Keep exact implemented v2 architecture rather than invent new modules: graph bias, target normalization, predictor query reduction, part losses, EMA schedule, stochastic depth must be resolved and hashed. File 03 §7 and actual code are authority for details. Preflight compare config actual vs proposal; if mismatch record before all runs. No change bottleneck, text encoder, loss objective, mask ID embedding, per-family head, adaptive weighting during mask comparison. Alternative MotionMaestro-SLP graph-temporal joint-preserving AE is a separate architecture condition, not interchangeable with core. 

JEPA objective: fixed clean target `Y=stopgrad(E_bar(X,A))` (apply same target normalization in all families); select legal hidden patch/joint slots. `L_i=mean_examples mean_valid_target_slots mean_channels SmoothL1(P(E(X_visible,O),q_i),Y[S_i])`. In dense encoder predictor keys restricted to configured visible slots; patch entirely hidden at target joint with at least one valid subframe. Teacher sees A, not pad. Loss mean over each example (not pooled all masked tokens over batch), then examples; no part weights added during search unless already resolved, shared reduction. Report raw per-target losses + per-part counts. With per-sample sampling probability p_i and conditional loss mean, expected gradient is sum p_i g_i. If predictor/head has family-specific code paths, do not silently use only subset params for cosine; measure shared online parameters common to all.

Codec loss from historical/v2: `rot6 + .1 geo + 5 FK + 10 hand + 5 location + .25 velocity`, use exact existing physical units/normalizers. Validate stable scales and FK hand mean in D0. Do not change coefficients per candidate. Compact latent 192D/patch, raw 480D/patch, H 7680D/patch. If oracle full-H good compact poor, change width or joint pooling as one separate architecture ablation, rerun common reference and baselines on locked new recipe. Do not attribute codec failure to masks.

### 2.3 Historical seed17 triage (mandatory before new sweep)

Historical run 20fps, not official native. Report: teacher picked 4k vs 80k by moving target loss .05045 vs .05484, same-position variance .145→.462, real-shuffled gap .082→.350. This is consistent with target drift/context dependence, not proof 80k better. Dev codec best46k .11379→.12285, refinement best4k .11082, flow best26k .68358→.77679 while train .648→.552; duration MAE ~12.38 frames at 20fps (~0.62s). Historical dev hand JPE 6.034 vs MoRAE AE 5.429, speed ratio .982, accel .958; not proof sign correct. User test 25 export hand7.035 vs historical SignRAE6.440, no matched seed/recipe; no causal mask conclusion.

Perform D0 data/eval parity and D1–D5 from file03 on available checkpoints: full-H/compact oracle, teacher probe 4k vs later/random, caption shuffle vs correct (same noise/length), predicted vs oracle length, decoder refinement same latent, C4 flow checkpoint scan. If no retained checkpoint, mark unavailable, do not claim rerun. Freeze repaired recipe using J and old C0 only on dev; cap flow40k, codec50k, SSL80k with checkpoints. Early stop on actual dev generation for flow, representation/codec diagnostics for teacher; not raw target loss across EMA. Default no refinement pilot. Do not use test results to choose recipe.

**Primary estimand:** fixed total exposure/update/compute comparison, same architecture and downstream budget, equal mixture of active structured families. Individual mask receives fewer examples in groups. This is precisely deployment-relevant mixture performance, not intrinsic biological complementarity. Secondary estimand with per-family exposure matched costs more; only run for selected ambiguous negative-transfer case. No claims of causal gradient interference without intervention.

## 3. Audit old candidate library and reduce to meaningful families

Core definition (rename `C_h` to avoid confusion with candidate C0 and stage CODEC):

| Primitive | Definition and starting parameters | Intended dependency; risks |
|---|---|---|
| J | Whole-joint trajectory: 8–12 of 40, stratified body (~2–3), LH/RH (~3–5 each), whole crop. | Joint dependencies, no same-joint temporal interpolation; strong baseline, missing lexical independent details. |
| H | v2 HAM unchanged: 70% Hs (1–2 finger chains/side, .25–.60 crop); 30% same chain(s) whole crop. | Fine articulation, cross-finger and local time; long variant already overlaps F. |
| C_h | Hand-only CAM, uniform side, all 15 local finger rotations masked for .20–.50 crop; anchors on both sides when feasible; wrist remains in body. | Conditional handshape and cross-hand/body; **not** full wrist location removal; asymmetric ambiguity. |
| W | WAM nested wrist / elbow+wrist / shoulder+elbow+wrist equally; .20–.50 crop, keep fingers, arm temporal anchors. | Wrist orientation & signing location; wrist-only rotation does not move wrist center, separate diagnostics. |
| T | TBM all40, short .2–.4s, medium .5–.8s, long .9–1.5s equiprobable, clamp ≤.6K, retain both sides. | Dynamics and temporal context; short interpolation easy, long ambiguity. |
| R | Random joint-patch masking; fixed train-audited count histogram conditional on crop length; use matched per-part variant for geometry controls. | Generic robustness and nonsemantic control; not in main 5-family set. |

`C` old is 75% C_h and 25% W: nesting masks in a family then also combining W makes probability attribution ambiguous. New core splits them into distinct policies. H internally has two scales but stays fixed compound distribution; if studying Hs vs F, split H later. These definitions preserve v2 where possible; C_h is a deliberate refinement. Use H vs F only in second stage. `Cs` short .16–.40 s shape-only from file06 is not core C_h. To avoid search explosion, compare Cs vs C_h only after coordination hypothesis is supported. `MAM` motion-aware placement, `CATM` anchoring and `Gnear` relation placement are **sampling modifiers** with matched controls, not assumed independent geometry families.

All main comparisons use **no background R5** to permit unambiguous single-vs-mixture transfer. R-only pure comparator. Exact historical C0–C8/X series keep original weights and R5 when reproduced separately; these cannot be labeled as identical to equal-weight core mixtures. If later choose to add R5, compare R5 in both parent and child: each structured family gets 95/K and R gets 5; single `J95` = J95 R5. Never compare gain with unmatched R5 baseline and call it isolated contribution.

### 3.1 Audit of ALL v2 candidates

| Old ID | Original policy | Decision in v3 |
|---|---|---|
| J-only / R-only | J100/R100 | Mandatory singles. J is operational generation score reference. |
| H-only, C-only, T-only, W-only | respective single | Keep H/T/W and **C_h-only**; legacy C-only if mixture C attribution required. |
| C0 | H30 C25 S25 B15 R5 | Historical anchor; reproduce native when boundaries auditable (or label event/fallback). Not main search primitive. No proof old failure due S/B. |
| C1 | H30 C25 S0 25 B0 15 R5 | Matched C0 control, run only if FAST/event segmentation study enabled. |
| C2/C3 | C1 but S or B aware | Conditional 2×2 factorial with C0/C1, not four mandatory full runs. |
| C4 | H30 C25 T40 R5 | Keep intuition, canonical counterpart H+C_h+T (equal no R); exact legacy row if necessary compare to v2. |
| C5 | Hs30 F25 T40 R5 | Defer; H already has whole-trajectory submode. If H strong/weak hand probe, compare Hs/F singles & pair matched count and duration to H mixture. |
| C6 | J55 T40 R5 | High-priority pair J+T, equal weights. Exact C6 later sensitivity; not identical. |
| C7 | H30 W25 T40 R5 | High-priority triple H+W+T. Explicit split of orientation/location vs shape. |
| C8 | H30 C25 E(T)40 R5 | Merge as T→E(T) placement contrast; MAM joint-patch more distinct. Do not run both unless TBM strong and saliency hypothesis survives. |
| J95/T95 | single structured family + R5 | Only in legacy R5 comparisons. |

### 3.2 Audit of ALL file06 extension IDs

| Old ID | Decision and exact reason |
|---|---|
| X01-U / X01-M | Retain paired MAM test, high-priority extension; Uj and Mj same patch counts/part quotas, changes placement only. Test on best core anchor (not force H+C_h if J wins). |
| X02-U / X02-K | Retain paired KIN A/B vs matched random A/B, high-priority second extension; no gloss/FAST needed. |
| X03-A / X03-B | Conditional after KIN pair shows value; A-only and B-only with same anchor background and temporal slot 100% (or fixed slot); tests complementarity of A/B. |
| X03-UA / X03-UB | Controls if claiming each mode awareness. Need both if A vs B difference may be geometry. |
| X04-C / X04-C0 / X04-L | Defer until C_h useful or too ambiguous; shorter/longer span matched, C0 anatomical control. Legacy C mixed arm variant confounds old comparison. |
| X05-G0 / X05-G | Conditional GRM proximity; require geometry difference beyond H/W/C_h and relation target leakage audit. Gs with uniform relation edge can be same mask law as H/W, no reason train if indistinguishable. GRM-E reject in rotation-only core. |
| X06-F0 / X06-F | FAST conditional after KIN; separate external supervision and same eligible clips, compare placement matched controls. |
| X07-Gap / X07-Gap0 | Only if FAST gap audit sufficient and gap-vs-random useful; no O gap invented for touching segments. |
| X08-00 /10 /01 /11 | Retain factorial for interaction of MAM and KIN **awareness**, only after both pass separate pilot effects. Not evidence for arbitrary higher-order mask geometry synergy. |
| X09 / X09-R5 | No automatic all-four mixture. Only if Gnear, MAM, KIN, Cs all distinct/valuable and budget available; then compare best subset. |
| J-based replacements for X01/X02 | Keep as adaptive extension when J wins; replace old H/C anchored experiments, not extra grid. |

No pure root trajectory/face masks, scalar 6D masking, feature alias targets, union all masks, long future lexical generation without text, GRM edge-only completion, full two-hand deletion. Reason: no relevant data, direct shortcut, uncontrolled ambiguity, or redundant attribution. None is claimed empirically harmful if not tested.

### 3.3 No-training audit: mandatory before reference run

Use e.g. 2,048 train clips stratified length and corpus, 8 draws per mask (fixed bank). Record realized ratio global/per part, target geometry sizes, whole trajectory fraction, temporal gap histograms, body/left/right counts, fallback rate, target motion energy and valid stencils. For comparison use same underlying clip/crop where legal. Assess distribution overlap (per-part × span × joint count histogram Jensen-Shannon, mask Jaccard conditional matched templates, fallback fraction). Jaccard of independent random draws alone is not redundancy measure. If two policies produce identical mask distribution and objective by construction, merge without training; if similar distributions only, retain one unless distinct downstream hypothesis. No threshold JSD universally establishes redundant knowledge. Check data-dependent placements with mask-only baseline (positions and mask indicator, no motion) and motion shuffle. Saliency/location can statistically reveal target even without raw leak. Keep train-only scales, uniform mixture, context guard. For Gnear require source intervention FK dependency not just joint name, and compare to G0. For KIN ensure at least one eligible in-between patch after quantization; FAST alignment audited separately. Log failed draws; no silently drop hard clips. Primary fallback deterministic legal R with requested/effective tags; for family-specific gradient audit exclude fallback and report eligibility, separately compute intention-to-treat (requested distribution with fallback) for real recipe. Require same valid clip pool for pair/group Gram; if not enough intersection, report NA and keep control.

## 4. Measurement design — gradient, affinity và proxy downstream trên cùng encoder

### 4.1 Reference trajectory và checkpoints

Train một encoder JEPA reference `REF5` với J/H/C_h/W/T mỗi loại 20%, cùng backbone & loss, không R. Đây là dụng cụ đo, **không phải candidate 5 masks mặc định sẽ thắng**. Không dùng chung weights reference làm init của candidate independent runs. Lấy checkpoint at 2k,4k,8k,12k; có thể extend 20k nếu early rank biến động mạnh, sau đó 40/80k chỉ khi cần kiểm chứng dynamics. Mốc 0 chỉ diagnostic initialization; bỏ khỏi primary ranking. Log pretraining health: teacher variance cùng vị trí, effective rank centered per position, shuffled context, constant target baseline, mask-only predictor. Chọn reference epoch không theo smallest raw moving-target loss. Không cần converge 80k để thu thập early signal. Nếu có artifact native cùng config thật, có thể reuse; seed17 20fps không phải reference mới.

Tại mỗi mốc dùng 12 paired batches (pilot) × 2 mask draws, ví dụ batch8–16 đủ memory. Batches dùng training fold `B` và dev_screen held-out `B'` (12 batch cùng size hoặc repeated stratified draws), cố định clip IDs, crop, mask template seeds, no dropout in measurement, no augmentation khác nhau. `B` và `B'` disjoint, cùng language/corpus và length strata. Tăng lên 24 batches nếu pair direction rất biến động; nếu compute hạn chế giảm full TAG subset nhưng không giảm common gradients. Không dùng `B'` để cập nhật model thật. Mỗi observation là batch/draw/checkpoint, không phải từng frame độc lập. Tạo paired bank trước khi nhìn affinity; chỉ sử dụng observations hợp lệ chung. Training reference tiếp tục với train-only RNG bình thường, diagnostics separate RNG fork.

Hai tracks:

1. **Same-batch:** `g_i^B` và `g_j^B`, sát TAG nguyên bản, đo local compatibility.
2. **Held-out:** update từ `B`, evaluate objective `j` trên `B'` với teacher fixed tại checkpoint. Bắt được khả năng generalize local updates, nhưng vẫn chỉ SSL validation objective. Phân biệt `K_BB` symmetric và `K_Bval` asymmetric. Không lấy gradient của dev để train encoder thật. 

Teacher clean forward mỗi batch một lần rồi select targets cho mỗi mask (V-JEPA intuition). Cùng EMA snapshot giữa mọi forward/virtual update. Không tái chạy target encoder sau virtual update. Nếu predictor normalized target with layernorm, dùng đúng target transform trước khi cache. Đo full encoder (stem, embeddings, all blocks; exclude padding-only parameters if universally inactive), shared predictor frozen primary; audit shared encoder+predictor secondary cho top/high-conflict pair. Không gradient EMA, codec, flow, length. Encoder graph dense, mỗi family cần student forward/backward riêng; target reuse giảm overhead nhưng không miễn phí.

### 4.2 Gram matrix: chỉ N gradients để tính nhiều tổ hợp

Với `N=5` primitive families, `g_i = ∇_θ L_i`. Flatten đúng common trainable encoder params, unused gradients zero ở vị trí cố định (nếu globally unused exclude ở tất cả), detach FP32; không AMP scale. Dùng FP64 accumulate dot nếu cần. Norm < relative floor thì cosine undefined. Log near-zero gradient, no valid target, NaN; không set cosine bằng 0 để lấp dữ liệu.

$$
K_{ij}=g_i^\top g_j,\quad n_i=\sqrt{K_{ii}},\quad C_{ij}=K_{ij}/(n_i n_j).
$$

- GCS: mean/std/median/10th percentile theo batches, direction layerwise. GCR = fraction `C<0` among valid; thêm sensitivity `C<-0.05` (descriptive only). Không dùng 50% làm decision threshold. Norm/magnitude similarity `2 n_i n_j/(n_i²+n_j²)`. Log weighted norm `p_i n_i`, max/min; gradient norm imbalance có thể do loss scale/difficulty, không tự kết luận harmful.
- Group `S` với weight vector `p` (zero outside, sum1): `||g_S||²=pᵀKp`; `g_iᵀg_S=(Kp)_i`; `cos(g_i,g_S)=(Kp)_i/(n_i sqrt(pᵀKp))`. `g_iᵀg_{-i}` dùng `p` renormalized excluding i. Không nhầm self included với cross-mask contribution.
- Group conflict summary mean/min GCS, mean/max GCR, incoming weighted affinity; retain full vector. Add normalized cancellation `r_cancel=||g_S||/sum_i p_i||g_i||` in [0,1] if denominator positive, not an objective; low values mean cancellation at that checkpoint. A group can have high cosine yet low benefit due redundant tasks or wrong knowledge. High GCR may still have positive downstream transfer.
- Compute group scores per observation then aggregate; ratio of mean Gram to mean norm is not mean cosine. For held-out use `K^{val}_{ij}=(g_i^B)^T g_j^{B'}` and losses on B'. Not symmetric. No `g_i^B` recompute per subset. First-order gain for each j is matrix-vector multiply. Five gradients (+ five held-out gradients) suffice to approximate all subsets per batch. Never require 30 trained encoders to get these initial gradients.

Example calculation (illustration, not SLP result): `g_H=(1,0)`, `g_C=(-0.1,1)`, `g_T=(1,1)`. `cos(H,C)≈-0.10` but mixture `g=(1.9/3,2/3)` has positive dot with all three. A conflict exists without destructive group update. If adding a large negative direction, mixture could harm a small task despite positive group average. Check per-task incoming affinities rather than only mean.

### 4.3 TAG-style finite virtual update: giữ directional information

For any mask i, SGD-like virtual delta `Δθ_i=-η g_i`, `A_i→j = (L_j(θ)-L_j(θ+Δθ_i))/L_j(θ)`; target/predictor/batch/mask fixed. Sign dương = local loss reduction. For group exclude self `g_-j = sum_{i≠j} p_i g_i/(1-p_j)`; `A_-j→j` measured directly for shortlisted groups. Keep absolute change and denominator. If base loss <= floor (e.g. 1e-8 in FP32 and sensitivity with relative floor), NA not artificial giant value. Use measurement FP32 at least loss/inner products/parameter deltas; if tiny perturbation below BF16 resolution run forward FP32 for TAG. Raw update size matters: primary `η=2e-4` SGD virtual step (not actual AdamW lr effect), repeat half/double on pilot to verify sign; if all changes near numeric noise or huge nonlinear change choose one global measurement step before ranking (calibrate self-loss median ~0.1–1% decrease, design range only). Also compute fixed norm step direction-only `Δθ=-δ g/||g||` with δ=median||ηg_i|| at checkpoint; label separately, no mixing rankings. Do not adapt η per candidate to make positive affinity. Real training remains AdamW with schedule; diagnostic does not update optimizer, EMA, RNG, running buffers. 

First-order score (ETAP-inspired without momentum): `A^lin_i→j = η K^val_ij / L_j^val`. Same-batch uses K. Weighted incoming estimate for target j: `a_j(S)=Σ_{i∈S\j} p_i A_i→j/(1-p_j)`. Finite pair mean is approximate, direct group leave-one virtual update differs due curvature. Also compute actual joint update `A_{S→j}` incl self and `curvature_residual = A^finite - A^lin`; sign inversions indicate local nonlinearity/noise, not proof of high curvature globally. `mean(a_j)`, `min(a_j)` each candidate. Do not use first-order score as independent evidence in addition to cosine/dot from same gradients. With SGD same batch first-order signs coincide with dot sign (except denominator near zero), TAG captures finite-step effects. AdamW clone update optional only on 2–3 finalists with same full moment states, decay-only counterfactual if isolating influence; expected Adam update cannot be recovered by linear combination.

Compute plan: at 4/8/12k, 6 of 12 paired batches, evaluate exact finite TAG on 5 source updates ×5 target losses (diagonal +20 directed cells), no backward for lookahead. 3 mốc ×6 batches ×25 =450 held-out forwards (+ baseline/student gradients; draws only 1 for finite pilot). Same-batch finite on 4k 4 batches (100 forwards) for source fidelity; increase only if needed. Direct finite group check only for selected top/discordant pair, two triples, one quad, each leave-one and proxy update. Baseline `L_j` cached. Shared encoder update not mutated; `torch.func.functional_call` or cloned encoder. Full pairwise table uses all first-order observations; label exact subset observation IDs and NA. Reuse target and probe heads. Do not store all huge flattened grads on GPU: process parameter chunks or move to CPU, Gram via dot; actual finite update needs g vector for each source so retain on CPU or regenerate on subset. No retain_graph over all masks, free activations.

### 4.4 Implementation pseudocode (architecture-agnostic; adapt actual repo)

```python
# theta contains ordered encoder parameters ONLY, values float32 for diagnostics.
# snapshot frozen predictor and teacher; eval() disables dropout but not autograd.
# all calls operate on a copy / functional params, no .step() / EMA update.
from torch.func import functional_call

def compute_mask_grads(enc, pred, teacher, batch, mask_bank, theta):
    with torch.no_grad():
        Y = teacher_clean_targets(teacher, batch).detach()
    grads, losses, specs = {}, {}, {}
    for name, M in mask_bank.items():
        spec = make_visible_and_targets(batch, M)  # true hidden M; S,A,O checked
        if not spec.valid: continue
        loss = loss_jepa(enc, pred, batch, spec, Y,
                         reduction='mean_examples_then_targets')
        gs = torch.autograd.grad(loss, tuple(theta.values()),
                                 allow_unused=True, retain_graph=False)
        grads[name] = [g.detach().float().cpu() if g is not None
                       else torch.zeros_like(v, device='cpu', dtype=torch.float32)
                       for g,v in zip(gs,theta.values())]
        losses[name] = float(loss.detach())
        specs[name] = spec
    return grads, losses, specs, Y

# Pair gradients measured on common B; val gradients on B'.
G, L, specs, Y = compute_mask_grads(enc, pred, teacher, B, bank_B, theta)
Gv, Lv, specsv, Yv = compute_mask_grads(enc, pred, teacher, Bv, bank_Bv, theta)
K = gram(G, G)              # [5,5], accumulate in fp32/fp64
Kval = gram(G, Gv)          # row i update source, col j evaluation task
# param-vector addition in same ordered parameter names
for i in masks_with_valid_grads:
    delta = scale_grad(G[i], -eta)
    pprime = {name: v.detach() + d.to(v.device, v.dtype)
              for (name,v),d in zip(theta.items(),delta)}
    with torch.no_grad():
        for j in common_valid_masks:
            l_after = eval_jepa_functional(enc, pprime, pred, Bv, specsv[j], Yv)
            record_tag(i, j, Lv[j], l_after)
# one common eval mask bank, one teacher target per batch; no target recomputation
# score each candidate from K/Kval and p; direct group check only shortlist
assert snapshot_hash_before == snapshot_hash_after
```

Caveats: `loss_jepa` must not call teacher update; actual target selection validity from patch map; `theta` params need requires_grad=True during diagnostic, optimizer still frozen; don't use inference_mode for student/grad-enabled clean proxy. `functional_call` buffers fixed; no random augmentation after spec computed. If mixed precision simulation uses casts, track actual delta norm after cast. `gram` maps ordered parameter lists and handles missing observations NA; do not take pairwise rows from incompatible batches then construct group PSD matrix as if same observation. Test analytical quadratic and finite difference, perturbation reversibility, `.grad` not polluted, teacher snapshot hash, model train/eval state restored, hidden target mutation, near-zero norm, odd lengths, empty target, padded key mask. For actual sequential runs, keep diagnostic code outside optimizer schedule.

### 4.5 DGA adapted to RAE — what can/cannot be measured

Pipeline C:

$$H=E_{\bar\theta}(X),\quad Z=C_\alpha(H),\quad \hat X=D_\psi(Z),\quad L_{FM}=\|v_\omega(z_t,t,c)-(Z-\epsilon)\|^2.$$

Training FLOW freezes tokenizer and uses detached/cache Z. `∂L_FM/∂θ_online` is absent. Even if one differentiates through target Z after disabling detach, reducing velocity loss by moving latent target could shrink variability or reshape coordinate system; this is not the transfer objective of a separately retrained generator. Do not use raw flow MSE gradient through target as main signal. Likewise, if RAE encoder frozen, `requires_grad=False` gives no gradient but does not mean useless encoder. The actual transfer objective is a nested function of representation plus separately trained codec and generator, not local ∂L_FM.

Use two **diagnostic probes fitted on common online clean representation** (θ online is the measured encoder; EMA teacher is exported candidate). To avoid mismatch, fit probes on online and evaluate local gradient there; separately report EMA clean reconstruction/transfer for checkpoint selection. If EMA-vs-online diagnostic needed, measure `g_i` of copied EMA as online with fixed predictor and teacher and clearly label different state; not default. 

**P_geo:** fixed lightweight decoder/probe maps clean H to same physical pose. Fit on training clips (e.g. 1,024 stratified clips or full cached train if cheap), 1k steps with common architecture and seed, then freeze. Joint-linear head `192→12` for p2 rotations per joint, plus shared small temporal probe for velocity if needed. Physical FK metrics: finger rotation geodesic, palm-local fingertip error, body-relative wrist position + orientation, two-hand relative vector, velocity/accel; train targets same input representation. For differentiable proxy loss use standardized robust target losses, means per body/hand family. Normalize meters vs radians by fixed train-only baseline errors or physical scales, freeze across checkpoints/candidates. Report all components, not only summed loss. If linear head weak, optional fixed-capacity small decoder; no complex new module. No text in this proxy. 

**P_txt:** frozen mBART features for training captions, clean H → pooled body/L/R sequence representation with length-aware pooling (mean plus temporal bins 4; cap same for all), small projection heads e.g. 256D; train symmetric InfoNCE retrieval on train pairs with language-aware negatives; duplicate normalized same-sentence text is positive group rather than false negative, same caption may sign differently, do not force poses across sign languages identical. Positive paired text/motion and negative bank fixed for diagnostic. Head trained enough to exceed random/length-only retrieval on dev_screen, otherwise proxy unavailable. Include same-length distractors, prevent dataset ID shortcut (within-language eval); report R@1/5/10, median rank, contrastive loss, caption permutation control. This is semantic accessibility proxy, not text-to-motion generation. Label task-aware selection using paired data; SSL remains motion-only. PHX repeated weather captions may inflate retrieval; hold source grouping and report same-sentence duplicates; if not enough semantic signal skip P_txt instead of fake. 

Compute `g_geo=∇_θ P_geo(Eθ(clean X); frozen head)` on B' and `g_txt` likewise. `D_geo(S)=cos(g_S^B,g_geo^B')` etc, `Ddot=Σ_i p_i <g_i,g_proxy>`. Finite `A^proxy_S=(L_proxy(θ)-L_proxy(θ-ηg_S))/L_proxy(θ)` with same fixed head, no head re-fit after one step (re-fitting is separate actual probe experiment). Before/after noise/negatives identical. This estimates local effect on **existing readout**; representation rotation can hurt fixed probe even if re-fit improves, therefore compare independently trained probes on actual candidate teacher checkpoints. Downstream proxy gradients near zero/poor fit are NA. Do not force use. At 4/8/12k fit/cache heads once per reference checkpoint, compute on same dev batches. `g_geo`, `g_txt` two extra backward per observation; groups derived by inner products without extra backward. Only shortlist group finite proxy steps. Keep proxy metrics separate, semantic improvement does not justify degraded geometry.

For optional compute saving: frozen linear/ridge probes with cached H are cheaper than neural head and enable closed-form fit, but still need grad through online encoder when computing DGA; do not compute cosine against weights of head alone. No decoder inference gradient required for true DTW/BLEU (not differentiable and not used). Do not use random/untrained head for alignment. If task-aware selection not permitted, disable P_txt and DGA to labels, use pose-only proxy + actual dev generation later.

### 4.6 Final signal retention / elimination

| Signal | Tier | Role in selection |
|---|---|---|
| Validity, mask coverage, leakage tests, health | Gate | Reject invalid implementation, collapse only confirmed with probes and context controls. No numerical affinity needed. |
| GCS, GCR, per-layer norms, cancellation | Core diagnostic | Explain compatibility, choose discordant group, no direct veto. |
| Held-out first-order affinity, incoming worst + mean | Core cheap prioritization | Estimate direction and relative loss progress; pair/group scores computed cheaply. |
| Exact same/held-out TAG + direct group | Core calibration on subset | Validate signs/curvature at finite steps; do not calculate every group every step. |
| DGA and proxy finite update (geo, text) | Conditional secondary prioritization | Only fitted differentiable heads on correct shared params; no true generator gradient. |
| Frozen probes, Full-H / compact oracle | Core screening | Detect lost info and codec bottleneck; never sole final selector. |
| CKA | Optional | Compare retained models and per-part redundancy; not required before search. |
| Gradient surgery, Auto-Lambda, ETAP ensemble, full Hessian | Defer | Would introduce extra training objectives/cost; test only if diagnosis supports. |
| Actual SOKE dev geometry, BLEU, duration/dynamics, gain vs singles/subsets | Final mandatory | Evidence for production transfer, not affinity. |

## 5. Candidate design and priority — one small search space with protected contrasts

### 5.1 Enumerate cheaply, train selectively

For core five primitives J,H,C_h,W,T, there are `C(5,1)=5`, `C(5,2)=10`, `C(5,3)=10`, `C(5,4)=5` → **30 unique subsets**. Add R-only baseline, REF5 separate. 25 multi-mask groups; 10 unordered pair relations and 20 directed off-diagonal affinities per measurement. Use Gram matrix to calculate all 25 group scores, not train all. Equal mixture: single 100%, pair50/50, triple1/3 each, quad25 each. Config IDs generated from sorted family names, immutable hash. No shared pretrained checkpoint among independent subsets except same initialization. Candidate per-example mask sampling stratified categorical, no multi-mask union; number of masks not number of forward passes in training. Diagnostic parallel views don't alter training paradigm.

**All combinations to score (not all to train):**

| Cardinality | Candidates |
|---|---|
| 1 | J, H, C_h, W, T; plus R outside core |
| 2 | JH, JC_h, JW, JT, HC_h, HW, HT, C_hW, C_hT, WT |
| 3 | JHC_h, JHW, JHT, JC_hW, JC_hT, JWT, HC_hW, HC_hT, HWT, C_hWT |
| 4 | JHC_hW, JHC_hT, JHWT, JC_hWT, HC_hWT |

Protected hypotheses:

| ID | Mix | Why priority; what it tests |
|---|---|---|
| P-JT | J50 T50 | General whole-joint dependency vs temporal dynamics. Direct test vs J/T singles. J can dominate; don't assume positive. |
| P-HC | H50 C_h50 | Finger anatomy vs inter-hand context. Both are hand-focused; possible redundancy; test local detail vs coordination. |
| P-HW | H50 W50 | Local handshape vs body-relative wrist orientation/location (phonology-inspired); body target coverage improves. |
| T-HCT | H,C_h,T equal | Boundary-free generic spatio-temporal; clean counterpart to C4, tests timing+articulation+coordination. |
| T-HWT | H,W,T equal | Phonology-oriented counterpart to C7; contrast C_h vs W at fixed H,T. |
| P-best | Best unselected pair from ranking | Data-driven alternative not limited to intuition; may include J. |
| P-discord | One low/discordant pair from ranking | Falsification control; e.g. high cosine but low proxy or low cosine but good proxy, not selected after seeing final generation. |
| T-adaptive | Best additional triple with at least one trained parent | Only if budget and pair result suggests direction; maintain marginal comparison. |
| Q-adaptive | Best eligible quad extending strongest trained triple | At most one initial; run only if triple shows positive value and next family plausible. No 4-mask by default. |

Keep R-only, J-only and original C0 as scientific references. C0 native reproduction conditional on boundary availability; not counted in core 30; if segmentation not reliable run event/fallback label as descriptive baseline, not lexical. C4 exact and C7 exact can be additional reproduction rows only if needed to separate effect of changed mixture weights. No silently rename equal-mix variants as C4/C7.

### 5.2 Pre-run ranking procedure (screening score, NOT final quality)

1. Calculate `mean_incoming` and `worst_incoming` based on time-averaged held-out first-order or validated exact TAG where observed. For uniform weights formula in report valid; use full actual p for nonuniform. Use equal weights over predeclared 2/4/8/12k checkpoints; also report early/mid signs. If exact TAG changes signs often, rank using exact on shortlist and mark instability. Rank within cardinality, not compare single vs quad TAG scale. Higher mean/worst desirable; no theorem.
2. For groups with valid proxy, calculate `A_geo`, `A_txt` first-order on held-out (validate direct on shortlist); average observations, rank within size. If proxy absent for many groups, exclude that metric for all groups in same ranking. Do not turn NA into zero. Compare across time, report worst layer/corpus but no arbitrary thresholds.
3. Use Pareto and a transparent rank-based score to allocate exploratory runs. For each group size, `r(x)=(midrank(x)-1)/(n-1)` with larger better; tie midrank, N=1 rank0.5. `R_tag=.5 r(mean_incoming)+.5 r(worst_incoming)`. `R_proxy=.5 r(A_geo)+.5 r(A_txt)` if both valid; one valid use that, none unavailable. `P_priority=.5 R_tag+.5 R_proxy` if proxy valid else `R_tag`. This is a **proposed scheduling heuristic**, weights fixed before observing actual candidate results, not trained predictor. GCS/GCR not added again because correlated with dot/TAG; no triple counting. Log each component, vary weights .25/.75 for sensitivity only. Pareto conflicts preserve at least one diverse group. Rank doesn't guarantee positive gain; negative scores still can rank highest.
4. P-best highest priority not already in JT/HC/HW; P-discord from remaining choose maximal absolute rank gap `|R_tag−R_proxy|` with preference for low TAG/high proxy or high TAG/low proxy; if proxy unavailable choose bottom quartile TAG (valid, not collapsed). Tie break lexicographic ID before results. Protect JT,HC,HW. If priority unstable, choose diverse group (e.g. adding C_h to J vs another hand-only). Record chosen candidates, scores, reasons and timestamp. No dropping sole low-affinity control.
5. After pilots, actual downstream score dominates. For new triple choose a parent pair already evaluated at same budget, choose from 10 triples adding one family, compare with constituents. If top triple lacks parent, either train parent or explicitly forgo marginal claim. Two protected triples HCT/HWT measured regardless of initial affinity (unless invalid mask implementation); for HCT use HC parent and T single, HWT use HW parent and T single. Optional adaptive triple if J-based mixture strong. Quad choose from five, requires observed triple parent and candidate additions. If J-only best and no mixtures pass practical gains, stop; do not manufacture quad.

### 5.3 Matched positive/negative transfer and exposure controls

Each actual group `S` compare to singles **all constituents** at same rung and to global best tested single; to parent subsets for MC/LOO. Pair affinity high and transfer negative is valid scientific result. If candidate beats each single but not parent, group contains unnecessary family under budget. For example HWT vs HW tests adding T; to claim T specifically useful beyond temporal allocation, need same budget and shared data; removing T renormalizes weights, not a pure causal partial derivative. 

If a harmful group shows high conflict, examine whether each constituent exposure reduced (K=2 halves expected draw count). Secondary control: train group at 2× total updates to match per-family exposures of singles (or compare singles trained at U/2 alongside fixed total group U); don't claim compute fairness in exposure-matched run. For variable geometry, record valid target-token exposure and effective family probabilities, not only examples. Use matched count random control: for group vs R, construct random masks sampling exactly group's realized target count and per-part counts per clip if feasible; preserves ratio, not structure. R-only default histogram baseline; extra Rmatch(S) only finalist if structure vs ratio claim. For T vs W etc do not force global same ratio if destroys geometry; report count histograms and within-geometry comparisons.

## 6. Fast experimental schedule with actual generation checks

### 6.1 Rung plan and budget — designed to avoid all 30 E2E

Start PHX native on single GPU. Reference pilot and independent SSL models all same final planned LR/EMA schedule 80k ceiling, warmup2k, no schedule reset on promotion. `8k/20k/40k/80k` are budgets, not guaranteed convergence. Evaluate same fixed-step checkpoint at each screening rung to prevent checkpoint selection confound; also optionally probe 4k/8k/12k, but do not select best of different count checkpoints across candidates. Final teacher choose using frozen probes + matched codec pilot (predeclared schedule) then lock. Reference can be measured while candidates queue; no data or model mixing.

| Stage | Runs / budgets | Output and decision |
|---|---|---|
| A0 | Mask audit + existing artifact triage | lock data, evaluator, recipe; no new full training |
| A1 | REF5 12k; 6 single runs (J,H,C_h,W,T,R) ×8k | full affinity bank; 6 EMA checkpoint probes; rank all groups |
| A2 | 5 pairs (JT,HC,HW,P-best,P-discord) ×8k | probes and cheap generation (see A2 downstream below) |
| A3 | 2 protected triples HCT,HWT ×8k; optional adaptive triple | compare singles and measured parent; may early skip adaptive |
| A4 | 0–1 quad ×8k (if justified); optional C0 native ×8k | compare actual parent, no automatic quad; checkpoint count cap |
| B | promote up to 6 relevant runs (include matched singles and parent controls) →20k SSL, fresh codec/flow pilots | compare same fidelity; if claims require extra constituent, promote it too or narrow claim |
| C | up to 3–5 finalists/control runs →40k SSL, codec20k, flow20k | all dev_screen; rank stability; keep J and best constituent for best group, parent as needed |
| D | selected group + strong single(s)/required parent, 80k SSL cap, codec50k, flow40k cap, 3 seeds | full dev_confirm, frozen final test protocol; report actual GPU-hours |

A1–A4 planned 6+5+2+1=14 independent 8k runs + REF5 12k = **124k SSL updates** maximum core launch (no optional C0/adaptive triple, no promotions). If no quad 116k; if two optional 8k additions 140k. Compare 30 core subsets ×80k=2.4M SSL updates (plus R and downstream). This is early screening only, not claimed 95% total savings or equivalent accuracy. B up to 6×12k extra=72k; C up to 5×20k extra=100k; D separate. Budget caps on number of promoted models not counts of endpoints; if best group has 4 constituents and strong baseline/parent, cannot claim fully confirmed Δbest under cap3–5 without missing controls — either expand budget, choose fewer masks, or restrict claims. Do not compare final full model vs 8k baseline and claim transfer. 

**A2/A3 actual generation pilot required for transfer claims.** Do not rank 14 candidates by pretrain loss. For each new group and its singles/parent if not yet evaluated, start cheap matched downstream at same SSL checkpoint 8k: fit Full-H diagnostic probe/decoder (e.g. 1k), compact codec4k, fresh normalized latent flow8k. Initially 6 singles (all core) + protected pairs/triples; use common dev_screen 128, seed17, actual generated motion. If cost tight, train J,R,H,C_h,W,T singles and JT/HC/HW first, then P-best/P-discord, triples and optional quad. Each added group has cheap SLP results, not only probe. Save latent cache and text embeddings to amortize. Use same generator initialization, architecture and text condition. Freeze encoder after SSL rung; changing SSL teacher invalidates codec and flow, so retrain downstream pilot when promoted. No resume generator on changed latent space. Duration head shared fixed native; use predicted duration in pilot and oracle diagnostic on fixed subset. Cheap Heun 10–12 steps could be used if all candidates identical and calibrated vs final Heun25; default Heun25 to avoid solver rank confound (small dev set). Fixed CFG1.0 and noise seeds. Common dev noise keyed by ID, not caption so caption shuffle paired. Use same target normalization per fit and record stats hash. If codec4k not yet adequate for ANY candidate (oracle error high), extend all relevant pilots to same 8k codec; if flow8k outputs near-static/shuffle equal for all, extend flow to 12–20k before selecting. No candidate rejected purely because a pilot insufficiently trained.

### 6.2 Measured time model (no promises)

Historical seed17 CSV 20fps: SSL8k ~2.53h,20k ~6.10h,40k ~9.73h; C2 post-resume approx .513s/update, flow roughly .189s/update inferred from prior plan. Use historical only as estimate; native 25fps and diagnostics different batch shapes. At 14×8k + ref12k, rough SSL time ~35.4h + ref~3.7h (interpolated, not measured). 14×4k codec ~8.0h and 14×8k flow ~5.9h at historical rates; subtotal ~53h excluding diagnostic/probe/cache/eval, optional runs/promotions. A small tier of 6 singles +3 protected pairs + REF5 costs less. B/C/D additional; no claim exact time or percentage. Before first batch profile 200 train steps and 3 diagnostic batches per mask; estimate `T=ΣU_stage*r_stage + N_diag*r_diag + cache + eval`, count GPU-hours actually used. Peak RAM/VRAM, tokens/s, optimizer updates, processed views, target slots. Reference diagnostics overhead with 5 train gradients, 5 val gradients, 2 proxy grads × observations, plus finite forwards; budget explicitly. If overhead >~20% of reference SSL time (operational cap not science threshold), reduce exact TAG frequency/observations, keep cheap Gram and actual pilots. Avoid full ETAP regression at this scale. Use BF16 student/flow, FP32 geometry/norms/EMA, cached teacher clean features only once frozen, no stale latent stats. No test cache access during search. Parallel CPU preprocessing/offline anchors, cache reference FK, frozen text features, train pose statistics; no cache generated predictions across different checkpoint/noise.

### 6.3 Screening checkpoints, health and representation fidelity

At 8k,20k,40k checkpoints (EMA and online optional), evaluate fixed clean-motion train/probe set, dev_screen same IDs. Diagnostic representations should not be ranked by JEPA loss across EMA teacher (target drift). 

| Probe/metric | Definition / purpose |
|---|---|
| Same-position variance / effective rank | center by joint/time position over samples, inspect part covariance; effective rank exp(entropy of normalized eigenvalues); report dimensions and samples. Raw all-token variance can just be embeddings. No universal cutoff. Compare random encoder, constant baseline, healthy teacher; small rank can still encode useful motion. |
| Context-shuffle gap | `L(shuffle visible context)−L(real)` on fixed masks, target fixed; normalized by constant-target reference or target variance with floor; also compare position-only model. A larger raw gap can be scale effect. |
| Finger rotation/hand-local fingertip probe | linear probe decode rot6d→SO3→FK; compare hand-local tips in wrist orientation frame, not just wrist translation; per-hand metrics. |
| Wrist location/orientation, two-hand vector | body-relative wrist positions & palm orientation; pair relative signed displacement. Does not duplicate wrist-local hand error. |
| Temporal probe | actual velocity/angular error on native timestamps, with valid consecutive stencil; report static and dynamic bins. |
| Full-H oracle | fixed lightweight decoder without compact bottleneck; same capacity/steps. Clean H→pose, direct framewise errors & DTW using same reference timeline. Not true upper bound for downstream generation. |
| Compact-Z oracle | codec from frozen H→Z→pose, same decoder architecture/steps; compare to Full-H to identify bottleneck. |
| Semantic retrieval | same-language text-motion retrieval from frozen H (head train only), caption shuffle/length-only control; optional but helpful. |
| Latent conditioning | compact covariance effective rank, eigenspectrum, per-part std, train/dev distribution, fraction std-floor, no universal rank criterion. Monitor generator target MSE only diagnostic. |
| CKA (optional) | same clean clips/positions, center across samples within joint/time, per-part/layer; high similarity + equal probes and masks same law suggests redundancy, not proof. |

For representation selection use fixed validation diagnostics not a custom score fitted on 3 runs. Optional probe score `P_geo=mean(log(err_k/err_k_ref))` across handshape, wrist location/orientation, dynamics (equal groups; positive errors, train-only normalization); include semantic retrieval separately. No arbitrary sum raw meters/radians. Guard: nonfinite or confirmed collapse fail, hidden leakage fail, no legal contexts fail. Low rank alone or a worse proxy does not eliminate promising motion candidate. At least one rescue candidate with poor affinity but good probe/generation, or high affinity poor proxy, preserved as informative counterexample. Actual downstream score governs promotion. If all candidates fail oracle, debug codec rather than rank meaningless generation.

## 7. Evaluation — select by actual SLP metrics (SOKE-compatible)

### 7.1 Mandatory protocol

Follow local `SOKE_EVALUATION_PROTOCOL.md` and file03 §1.2. Pin SOKE revision `5cbc55d84b5a7cbf05a9cf020c468052e8d94d00`, asset/stats hashes, ID manifests, loader. Native PHX25; CSL/H2S upstream. Reference min40/max400 with integer linspace or center-crop multiple4 per loader. These are benchmark sampling rules, not physical time resampling: save source timestamps; no physical velocity on repeated/subsampled ref frames unless valid timestamps; use separate physical-native diagnostic. Prediction no crop to GT length; duration from shared trained head, neutral raw jaw/expression zero, axis-angle120+13 zeros, SOKE stats, `[T,133]`. Keep GT original expressions in primary; neutral-both supplementary for manual-only fair comparison. Use same face policy across internal baselines. Actual SOKE reference code parity must be run locally; user protocol smoke <1e-6 historical, not new implementation evidence.

FK SMPL-X neutral fixed release betas, root/lower-body/eyes zero upstream, 12 body points and 21 hand each with mesh hand regressor. DTW-JPE translation align pelvis/body, wrist each hand; local mean Euclidean in meters; PA similarity transform per frame pair; independent DTW paths body/L/R; accumulated cost on optimal path, mean per clip and hand average (no path length division in official column). PA body_full (fit full skeleton, score12) AND PA body_ua (fit12), unresolved Table1 convention. Pin code and verify known fixture; do not infer PA from misnamed `DTW_MPJPE_PA_*`. Use `align_idx=0` translation vs `None` PA per uploaded protocol. Report summed DTW values in cumulative distance units, not mm/frame. Extra normalized by path length labeled m/step, duration bias and pathlen. T short, odd length, identity and known rigid transform, reference crop parity and exact split coverage tests. Missing predictions fail evaluation, no selective discard. Final use full dev/locked test IDs, no oracle duration main.

SOKE paper Table1 has 4 geometric columns plus B-T BLEU-4. Correct official back-translator checkpoint still not identified in upload. Until verified set `soke_bleu4=null`, reason. Use fixed internal scorer trained only on train split, same tokenizer/normalization/decoding/beam/seed, report GT ceiling and neutral reference ceiling, BLEU scale 0–100, corpus-level BLEU, not per-sentence average. Label `internal_BT_BLEU4`, not official; optional chrF/ROUGE-L/spoken-text WER, gloss WER only if matching gloss reference/scorer and not mandatory. Do not tune scorer per mask. SLRTP challenge DTW-MJE and total distance not substitute SOKE; compute extra if useful with precise protocol. Native signer human evaluation blinded (if possible per-language), intelligibility/naturalness, explicit manual-only limitation. Without reliable semantic scorer, conclusions only geometric SLP fidelity, not full linguistic correctness.

### 7.2 Generation score and selection rule (lock before observing new results)

Use file05 operational score with J-only trained at same fidelity as reference, positive errors, common IDs, exact summed DTW:

$$
E_{geo}(S)=0.45\log(JPE_h^S/JPE_h^J)+0.25\log(JPE_b^S/JPE_b^J)+0.20\log(PA_h^S/PA_h^J)+0.10\log(PA_{b,ua}^S/PA_{b,ua}^J).
$$

Smaller better; `Q=-E_geo` higher better; relative geometric improvement vs J `100(1-exp(E_geo))`. This is proposed internal multi-metric decision score, **not SOKE metric**. Keep all raw metrics and PA body_full; if official PA convention resolved, lock operational score before experiments or report sensitivity with full and ua; no switching post hoc. On each corpus compute using corresponding J baseline, macro-average E_geo equally across three languages (not pool sample counts). PHX-only screen rank not multilingual claim. Same J reference across comparable groups/rung, not historical SignRAE/seed mismatch.

Mandatory guardrails (operational proposed thresholds, not literature constants): no missing/NaN output; no confirmed collapse; neither hand nor body JPE >5% worse than J unless predefined tradeoff experiment; internal BT BLEU4 >=J−1 point with matched scorer and report paired uncertainty; if no scorer `semantic_status=unknown`, candidate can be geometry-only provisional winner. Dynamics speed/accel ratio .70–1.30 as flag not proof; examine static-collapse, path length ratio, motion timing, duration signed bias bins, hand-to-body location, bimanual vector error. Speed ratio ≈1 could be jitter or incorrect motion; do not reward high velocity blindly. Guardrails should be calibrated on dev baseline before new run; historical 20fps thresholds not evidence. Require caption conditioning control: correct captions should improve text proxy/reconstruction-related generation vs shuffled captions on aggregate; if both equally bad, flow weak, re-check setup not declare successful mask. 

Rule: choose candidates on Pareto of E_geo, BLEU/semantic guard, dynamics guard, cost. Among feasible choose lower E_geo; practical improvement >=2% geometric composite vs relevant baseline (e.g. `ΔQ> -log(.98)≈0.0202` for 2% reduction), with uncertainty; if within margin prefer simpler fewer families and less annotation. 5% body/hand guard vs J does not replace constituent-specific comparisons. If no model passes, no winner; preserve best observed single. If semantic gain with modest geo degradation, report Pareto not force total rank. No adding BLEU raw to geometry. Sensitivity equal weights or hand-priority weights fixed as secondary only. Final selection uses predicted duration (same head across candidates) and locked sampler, not oracle. If changing CFG/sampler, common calibration before mask study; no per-mask favorable settings.

### 7.3 Positive, negative, redundant, uncertain: exact estimands

For every metric choose higher-is-better Q (`-error`, BLEU directly, `-E_geo` for composite), report raw metrics too.

- `Δ_i(S)=Q(S)-Q({i})` all constituents; `Δ_best(S)=Q(S)-max_{i∈S}Q({i})` on matched validation seeds/budget; `Δ_global(S)=Q(S)-max_{j∈all trained singles}Q({j})`. Must have constituent results at same budget. If a constituent not trained say unavailable. Distinguish best observed global not theoretical optimum. 
- `MC(i|S)=Q(S∪i)-Q(S)`, `LOO_i=Q(S)-Q(S\i)`. For initial triple only parent contrast claimed, not all leave-one-outs. For selected final quad train all four triple parents **only if claiming all four marginal contributions**, otherwise state limited tested contrasts. Same total training budget means adding mask reallocates exposures. 
- **Positive transfer (practical)** if Δ_best exceeds predeclared margin and paired uncertainty supports direction, all guardrails, on matched actual downstream. **Negative transfer relative to best constituent** if Δ_best < −margin and CI supports, even if beats some other single. **Mask marginal harm** if MC <−margin with corresponding parent. **Redundant under budget** only if equivalence within practical bounds and fewer masks adequate (equivalence interval entirely inside ±margin), not merely nonsignificant. **Uncertain** if interval crosses thresholds, semantic guard unknown, proxies inconsistent, or insufficient repeats. Report metric-specific classifications, no universal single label.
- `I_AB = Q(AB)-Q(A)-Q(B)+Q(base)` requires well-defined common base/no-mask condition and factorial weights, not automatically valid for varying mixture cardinality. For R5 factorial (C0–3 or X08) use actual matched four cells and contrast difference-in-differences; that is placement interaction, not arbitrary mask synergy. For main mixture use Δbest/MC/LOO rather than invented interaction baseline. 
- To distinguish geometry vs saliency/annotation: compare matched Uj/Mj, K0A/KA etc with same backgrounds/weights. To infer harmful gradient conflict need consistent conflict, actual negative gain, and controlled intervention (e.g. PCGrad or reduced weight) vs plain training. PCGrad changes optimizer and may incur extra compute; use equivalent views/budget, shared predictor grads controlled. Recovery supports but does not uniquely establish cause. No training intervention based only on GCR.

### 7.4 Statistical protocol

Screen seed17 exploratory, paired deterministic inference by clip. Final 3 seeds starting 17/29/43 (more if variance large), common init/sample order where possible, report seed-specific and paired deltas. Clip/bootstrap 2000 draws (cluster source/signer if feasible), recompute complete aggregate score incl reference normalization each draw; BLEU corpus-level recompute, not average sentences. Bootstrap within seed doesn't quantify training seed variance. Report across-seed mean/std and paired differences; n=3 limited CI, no overclaim significance. Selected best-of-many baselines introduces winner selection bias; lock strongest constituent on screen then re-eval confirm independently, also report all raw constituent differences. Multiple comparisons exploratory, confirm primary selected-vs-J and parent contrasts; Holm if formal p-values multiple. Practical equivalence bounds declared before results. Avoid reporting best seed or best metric. Test never used for tuning, note historical test observed. Non-significance ≠ equivalence.

## 8. Extensions — new masking strategies only after core evidence

All extensions are **conditional**. Choose background from best core result, not automatically C4. Freeze core weights/geometry and replace one existing slot with alternative placement; compare identical replacement control. Keep exact legacy X rows if replicating, but new IDs avoid conflating with those percentages. 

### 8.1 MAM: highest-priority new placement contrast

`Uj`: uniform nonoverlap joint-patch targets; `Mj`: same eligible patches, same target counts per part and patch length, weighted sample without replacement. File06 §4: local finger rotation geodesic/s, body-relative wrist path/s, orientation/s, robust scales train-only per family and part, mixture 0.5 uniform+0.5 softmax(score/τ), τ=1 initial, clip outlier, no acceleration first pass. No raw score/target input. No motion-loss added. If T background best, replace portion of T (not all) with Uj/Mj. Example canonical HCT background: `Ext-M0 = H(1/3), C_h(1/3), T(1/6), Uj(1/6)` vs `Ext-M1` same with Mj. Exact X01-U/M optional original H30 C25 T20 U/M20 R5 only if legacy background. If J-only best: `Ext-M0=J75 Uj25` vs `Ext-M1=J75 Mj25`; compare J100; geometry reallocation vs saliency different effects. If best background has no T and >1 family, scale existing weights to 75%, add U/M25; explicit budget. Choose one protocol before scores. Use common reference snapshot plus Mj/Uj gradients (6/7 family if measuring against core) and pilot same 8k SSL, codec4k/flow8k. Match motion saliency and per-part counts only within placement pair (don't match saliency itself, it's independent variable). Diagnostic static/hold vs high-motion PGT target errors, energy outliers, mask-only predictability. If Mj better than Uj and best parent on actual SLP, promote. If Uj equally good, no extra complexity. If Mj improves speed but harms semantics, do not claim global gain. MAM is data-dependent sampling, not proof semantic saliency.

### 8.2 CATM-KIN: complementary anchor vs in-between

Use file06 §6.1–6.2: greedy adaptive interpolation-error anchors (SLERP+FK with train scales, motion-only, not sign boundaries), patch-aligned, protect endpoints, no overlap tracking gaps; mask informative interior anchor KA vs keep anchors and mask in-between KB. Matched random controls K0A/K0B same eligible clip set, span/count/coverage and context; valid after patch rounding. Don't use anchors computed on dev as training labels; offline train cache and fixed evaluation diagnostics separately. `KA` target all40 contiguous .16–.32s around interior anchor, `KB` 1–4 patches strictly between adjacent anchors; A/B not union. 

If HCT best, replace T slot with 1/6 KA +1/6 KB (H/C_h each1/3) vs same random A/B. If J-only best J75 +KA12.5+KB12.5 vs J75 K0A12.5 K0B12.5. If other background no temporal slot, scale to 75% + 25% temporal mixture. Compare with unmodified parent. No SPM/TAM automatically. When KIN mixture useful, train A-only and B-only replacing entire same slot, and matched random A-only/B-only if claiming anchor-specific effect. Compare AB mixture vs each mode and parent. This is conditional within background, not unrestricted A/B single transfer; optionally pure KA,KB singles if claiming absolute best constituent. Affinity measurement `g_KA,g_KB` may conflict on predicting anchor vs interpolation; exact held-out TAG and proxy; actual generation determines. 

### 8.3 GRM and CAM variants (after audit)

`Gnear` only if relation-sensitive placement genuinely changes distribution compared to G0 random matched source; choose HH/HB/FF, hide actual rotation ancestors affecting wrist/fingertip (wrist rotation alone cannot hide wrist location); use raw FK for proximity selection (not relation value as input), mixture with uniform, no contact ground truth claim. If `Gs` source-aware relation mask identical to H/W by construction, merge. Test pair background75% + G0/Gnear25%, keep same JEPA targets; adding relation loss is separate 2×2 objective study not in masking search. Gate on geometry relation metrics AND actual generation, not mere closer contacts. 

CAM-short vs core C_h only if C_h shows value or ambiguity: keep background fixed and replace C_h span rule; Cs .16–.40s vs Cl/legacy .20–.50 crop, same side and 15 rotations. Compare matched random groups same length and count if claiming articulator-specific. If short improves prediction loss only, may be easy interpolation; require frozen probes/downstream. Hs/F split if H bottleneck: Hs vs F vs H mixture at fixed weights/target count matched as feasible, not C5 default. 

### 8.4 FAST/C0–C3 and cross-awareness factorial

FAST optional external segmentor not pure motion-only; audit video/WiLoR/SMPL-X alignment, provenance, train overlap, per-corpus coverage, pseudo-boundaries; KIN not lexical. For C0–C3 retain v2 weights exactly and 5% R, using `S/S0` and `B/B0` same geometry/eligible clips. In absence of reliable boundaries label event masks. Factorial `I=Q(C0)-Q(C2)-Q(C3)+Q(C1)` correct for awareness interaction. Don't conflate TAM boundary-centered mask with CATM-B gap; adjacent segments no outside O gap, do not invent. X06-F0/F and X07-Gap0/Gap only if actual FAST-based signals justify. 

If both MAM and KIN beneficial, X08-style 2×2: fix background 60%, A/B slot20% (10% each), U/M slot20%, no R. Define cells `00=(K0A,K0B,Uj)`, `10=(KA,KB,Uj)`, `01=(K0A,K0B,Mj)`, `11=(KA,KB,Mj)`, same background weights. Contrast `Q11-Q10-Q01+Q00` for interaction of awareness policies. If background uses J-only, J60 fixed. Do not infer mask-family synergistic gain vs every subset without training corresponding subsets. If both individual extensions fail, do not run four-way combination unless explicit exploration budget. No X09 all strategies by default.

## 9. Validate whether signals actually predict transfer

This is a central research result, not merely tuning. Save early scores before downstream runs and keep immutable. For each actual group at matched fidelity, pair predicted signal and `Δ_best` / `Δ_global` / MC when available. `E_geo` and BLEU gains separate. Compare proxy score alone, first-order TAG mean alone, worst incoming, GCS/GCR, rank heuristic, cheap generation vs later full. Do not fit weights then report in-sample success. For early forecast only reference 2/4/8/12k observations available at prediction time; actual subset later checkpoints used for explanatory stability not leak into early predictor. Compute rank correlation Spearman/Kendall, Pearson for numeric association, sign classification only for clearly positive/negative outside practical margins (report ambiguous count). F1/AUROC only if both classes and adequate sample, R² only for actual held-out regressor, not required. Group size confounds: compare within pair/triple when enough; one quad cannot estimate correlation. Shared baselines and overlapping families cause dependent observations; do not count seed×group as independent group; report descriptive small N and paired uncertainty. Hold-out unseen combinations/corpora for any regression (ETAP-inspired) only after enough independent measured groups; with initial 5 pairs/2 triples no spline regression. 

`Regret = Q(best observed group at same budget)−Q(chosen group)`; record if top signal not best actual. Also measure top-k recall (did top candidates include best observed?) and cost of missed promising control; not global optimum because not all 25 trained. Report wall-clock savings vs hypothetical exhaustive matched-budget, separate actual vs estimate. Compare rank at 8k pilot and 20/40k/full. If Spearman weak/unstable (e.g. proposed .5 check) or rank inversions across budgets, widen promotions/rescue; do not trust aggressive halving. 

Recommended outcome table:

| Compatibility | Proxy | Actual gain | Action / valid claim |
|---|---|---|---|
| high | positive | positive | candidate useful; local and downstream evidence, not guaranteed generalization |
| low | positive | positive | useful despite conflict; retain, diagnostic reveals cosine not sufficient |
| high | negative/unknown | negative | optimization compatibility not enough for task relevance; check representation/codec |
| low | negative | negative | possible interference; check dilution/ratio/flow then intervention |
| any | any | uncertain | no transfer claim; add seed/budget or mark uncertain |

If all groups lose to J, publish/record single-mask superiority under fixed recipe. Investigate mask difficulty or target learning before adding more geometry. If groups good probe but poor flow, check compression, conditioning, duration, overfit. Don't claim new mask addresses problem it hasn't isolated.

## 10. Transfer protocol to other three method tracks

### 10.1 Method B — JEPA teacher + pose-space FM

Use exact same core JEPA checkpoint from C, no extra SSL pretraining; freeze teacher and compare pose-space generator with/without teacher loss on generated clean estimate, same raw pose target. Gradients to teacher θ absent in real training, but gradient through frozen teacher **input** needed for generator (do not use `no_grad()` on generated branch). DGA on fitted proxies as in C; no true generator gradient to teacher. Train matched generator for J vs selected candidate, optional best parent; different encoder latent interface cannot use same generator weights to assert effect if teacher loss changes. Teacher regularizer weights fixed. Raw pose FM baseline no SSL. Separate from RAE generability findings; teacher may help dynamics without compressed latent. 

### 10.2 Method A — MAE

Maintain core architecture/compact bottleneck, joint reconstruction losses, clean examples 20% per v2, same clean fraction across masked groups; clean-only AE control (100% clean). For compatibility measure family-specific masked reconstruction gradients on encoder with decoder+compressor fixed, target is pose not EMA. Full actual training updates all trainable modules. If measuring expected gradient including clean branch, `g_total=.2 g_clean + .8 Σ p_i g_i`; primary pairwise among masked families, optional clean-to-mask affinity and compare groups with fixed .2 clean. No raw loss comparison to JEPA. MAE-specific gradients and candidate ranking can differ; run at least R/J, selected C group, runner-up or C4/HCT, and clean-only. If claiming MAE best candidate need independent screening and matched singles/parents. MotionMaestro-SLP closer graph-temporal architecture separate experiment; apply same mask library, repeat diagnostics; cannot reuse Gram matrix from transformer. 

### 10.3 SSL_SLP R1 — frame-token legacy integration

Use file04 source audit pinned `29c6a70f5c54e86a3cb5df1527f7e3a1e2fa694c` as design baseline, verify actual repo code before implementation. Native JEPA uses whole-trajectory group mixture joint/chain/hand; R0N manual reproduction and original 42-group/133D legacy separate, not core J exactly. R1 keeps original frame encoder/predictor/codec/flow and changes only mask geometry. Mask adapted to `M[T,groups]` p=1, target latent may be frame-level rather than per joint; keep exact original target rule (frame teacher loss) for fair comparison. Affected frames vs valid all-frame loss change is separate objective ablation. When using pose+velocity, remove `v_t` when current OR previous source hidden/invalid, and `v_{t+1}` when x_t hidden; additional derived channels dependency closure. Unit tests hidden intervention, pad invariance, masks across crop boundaries. Manual schema/neutral evaluation, FPS parity. Repeat gradient/proxy audit on frame model (different shape, shared params, mask target definition), do not transplant core affinities. Start native original whole-trajectory R0N, R1 with J-based or selected structured mixture, matched baseline control; if performance worse does not disprove core. No change encoder or Gaussian codec/flow simultaneously in R1.

### 10.4 SSL_SLP R2 — encoder replacement

Reuse frozen core EMA if exact native data, rotation order, normalizer, cadence and representation compatible. Train feature adapter from `[K,40,192]` to required temporal frame representation, codec/generator freshly initialized (same recipe across R2-J vs R2-selected), preserve actual masking teacher output semantics; no direct loading incompatible weights by shape. R2 vs R1 conflates architecture; causal mask test within R2. Do not assume R2 compression equivalent to Compact RAE; independent pilot. If original repo uses body/face 133D, keep original baseline labeled vs manual adapter, never silently add face. No repo modification done in this turn. 

**Run order across methods:** optimize C first; B reuses teachers; A re-run limited objective comparison; R1 mask-only verifies transfer on frame encoder, R2 later. No full 30-subset grid ×4 methods. Multilingual: after PHX winner lock, re-run J + best group + best alternative (and required constituents/parent if claiming transfer) on union training, same dataset sampling `p_d ∝ sqrt(N_d)` or actual original repo concat separately. Evaluate each corpus with native loader, no cross-language semantics equivalence; recalc small affinity bank per corpus and macro/per-language ranks, report not generalizing if sign differs. No PHX test data in pretraining; audit external overlap if adding FAST/other datasets. Claim best in tested pool only.

## 11. Implementation registry and deliverables

### 11.1 Proposed YAML (not actual existing CLI)

```yaml
study_id: slp_affinity_core_v3
method: multimask_jepa_rae
schema: soke_manual40_rot6d_native
pretrain_scope: phoenix_train
fps_policy: soke_native
encoder: {patch: 2, width: 192, heads: 6, local_blocks: 2, global_blocks: 4}
predictor: {width: 128, heads: 4, blocks: 3}
codec: {parts: 3, width_per_part: 64, refine_pilot: false}
flow: {width: 384, blocks: 8, heads: 8, cfg: 1.0, solver: heun, steps: 25}
mask:
  main_primitives: [J, H, C_h, W, T]
  reference: {J: 0.2, H: 0.2, C_h: 0.2, W: 0.2, T: 0.2}
  core_weighting: equal_no_R5
  baseline_random: R
  family_per_example: 1
  min_visible_fraction: 0.20
  loss_reduction: mean_examples_then_valid_targets_then_channels
  diagnostics_effective_and_requested: true
ssl: {max_updates: 80000, warmup: 2000, lr: 0.0002, effective_batch: 32}
reference_probe:
  checkpoint_steps: [2000,4000,8000,12000]
  paired_batches: 12
  mask_draws: 2
  batch_size: 8
  finite_tag_steps: [4000,8000,12000]
  finite_tag_batches: 6
  virtual_sgd_lr: 0.0002
  teacher_fixed: true
  encoder_only: true
  proxy_geo: true
  proxy_txt: if_valid
search:
  singles: [J,H,C_h,W,T,R]
  protected_pairs: [[J,T],[H,C_h],[H,W]]
  extra_pair_rules: [best_unselected, discordant_or_low]
  protected_triples: [[H,C_h,T],[H,W,T]]
  max_adaptive_quad: 1
  reference_cap: 12000
  rungs:
    - {ssl: 8000, codec: 4000, flow: 8000}
    - {ssl: 20000, codec: 4000, flow: 8000, max_promote: 6}
    - {ssl: 40000, codec: 20000, flow: 20000, max_promote: 5}
    - {ssl: 80000, codec: 50000, flow: 40000, seeds: [17,29,43]}
selection:
  ranking: rank_mean_worst_tag_plus_valid_proxy
  actual_metric: E_geo
  metric_ref: J
  min_geo_improvement: 0.02
  hand_body_degrade_guard: 0.05
  internal_bleu_noninferiority_points: 1.0
  dev_screen_target: 128
  dev_confirm_target: 391
  predicted_length_main: true
  semantic_required_for_linguistic_claim: true
  test_lock: true
```

Resolve exact EMA, normalization, graph bias, LR schedule, loss weights, crop and data sampler from file03/actual config before run; hash all. Don't let default YAML overwrite implemented settings unexpectedly. If effective batch microbatch/accum adjusted for VRAM, keep fixed by rung and check sample-weighted loss and RNG order.

### 11.2 Candidate selection pseudocode

```python
# Pseudocode. No pre-existing CLI assumed.
audit_and_lock_recipe()
ref = train_ssl('REF5', uniform(['J','H','C_h','W','T']), max_step=12000)
measurements = measure_affinity(ref, checkpoints=[2000,4000,8000,12000])
subsets = enumerate_subsets(['J','H','C_h','W','T'], sizes=[1,2,3,4])
priorities = rank_groups(subsets, measurements)  # singles no pair affinity
lock_priority_table(priorities)
singles = run_pilot(['J','H','C_h','W','T','R'], ssl=8000, codec=4000, flow=8000)
pairs = choose_protected_plus_best_discordant(priorities)
pair_results = run_pilot(pairs, same_budget=True)
triples = [['H','C_h','T'],['H','W','T']]
triple_results = run_pilot(triples, same_budget=True)
if actual_parent_improvement_and_budget(triple_results):
    run_pilot([choose_quad_with_observed_parent(priorities)], same_budget=True)
# every candidate evaluated with its matched constituent(s) or claim flagged missing
record_gains_vs_singles_and_parent()
for rung in [20000,40000,80000]:
    active = choose_with_actual_dev_guards_and_required_controls()
    for c in active:
        resume_ssl_same_schedule(c, rung)
        # H changed -> rebuild codec/latent stats/flow; no stale generator
        fit_codec_flow_with_fixed_budget(c, rung)
        evaluate_dev(c, predicted_duration=True, same_noise=True)
    verify_rank_stability_and_keep_rescue_if_needed()
lock_winner_and_baselines_before_test()
```

### 11.3 Files to produce per run

| Artifact | Required columns/contents |
|---|---|
| `manifest.json` | source commit/patch hash, config, seed, data split IDs/hash, normalization/PGT/FK asset, cadence, candidate weights, requested/effective, valid counts, params, train schedule, device, timestamps |
| `mask_audit.parquet` | clip/crop/draw, family requested/effective, target ratio/count per part, span seconds, anchor quality/fallback, energy, valid stencils |
| `affinity_observations.parquet` | reference/actual trajectory, ckpt step/hash, B/B' IDs hash, draw, i,j, norm/dot/cosine, GCR flag, L before/after, eta/delta norm, exact/linear/same/heldout, predictor policy, NA reason, layer, proxy head hash |
| `group_priority.csv` | immutable subset ID, p, score by checkpoint, mean/min incoming, proxy affinities, cosine/GCR summaries, ranks, priority, decision/reason, recorded before actual pilot |
| `representation_metrics.csv` | teacher hash, step, fixed probe fit seed/budget, rank/var/shuffle gap, rotation/hand/wrist/dynamics, full-H/compact oracle, retrieval |
| `generation_per_clip.parquet` | predicted/GT lengths, native/eval timestamps, noise seed, body/hand JPE, PA both, path lengths, dynamic metrics, reference/source IDs, scorer output, flags |
| `transfer_summary.csv` | candidate, rung, metrics raw, E_geo, Δ_i/Δbest/Δglobal, MC parent, LOO if available, CI, semantic status, guards, promotion, cumulative GPU-hours |
| `signal_validity.csv` | signal and target gain, group count/size, early range, Spearman/Pearson, F1 if valid, regret vs best observed, confidence caveats |
| `test_access_log.jsonl` | sealed test after final lock, model/evaluator hash, output count, missing flags; no test in search |

### 11.4 Minimum tests / launch checklist

- Data native PHX25 raw fits, SMPL-X mapping verified, no accidental face, 133D export neutral raw, SOKE stats correct, rotation/FK round-trip, reference crop and DTW parity; dev protocol same as test, test locked.
- Mask families legal, no alias/velocity leakage, fixed mask bank & availability, no silent fallback, target set valid, equal sample-weight reduction, same params list, EMA fixed target, no pad loss.
- Analytical gradient Gram vs explicit flattened group gradient; finite TAG sign on simple convex toy; same-batch vs held-out labeled; NA near-zero; compare exact/linear; restore state/RNG/optimizer hash; no actual diagnostic training step.
- Proxy trained only on train, validated nontrivial vs random/length-only, fixed head during virtual step, correct online vs EMA distinction, no direct cached-FM gradient assertion.
- Candidate config sums 1, deterministic unique IDs, no hidden R5, matching budgets, actual constituent results at same fidelity, not using old seed17 as matched baseline. Log all candidates incl failed/negative.
- Frozen codec no skip across bottleneck, same latent stats fit per space, new flow per changed latent, duration shared fixed, caption shuffle noise independent of caption, fixed sampling. Semantic scorer status explicit.
- No final model declared before actual dev generation, paired uncertainty and guardrails. Native signer eval if possible; report manual-only and PGT limits. 

## 12. Decision summary / first run command order (conceptual)

**First launch:** fix native data/eval + triage seed17, audit 5 primitives. Run REF5 + J,H,C_h,W,T,R short SSL. Use first-order Gram to score 25 mixtures; measure finite TAG and fitted-proxy alignment on subset. Run protected pairs JT,HC,HW plus best+discordant; evaluate actual pilot generation and constituent gains. Then HCT/HWT, only one quad if data supports. Extend MAM and KIN as matched policy replacements on best parent; GRM/FAST and all-four combinations conditional. Do not start with every old C/X config; legacy IDs retained as controlled follow-up. 

**Deliverables:** pairwise directional matrices, group priority table, actual SLP results and subset gains with uncertainty, signal predictive validity, compute-vs-regret curve, chosen final policy with justification. If low affinity groups succeed or single wins, report that; the purpose is scientific verification, not proving multi-mask regardless of results.

**Limitations:** no actual gradients, probes, new native 25fps training, evaluator parity or model changes executed here. No evidence yet identifies a winning candidate. Selected candidates and thresholds are research design choices, not proven optimal. Some paper references verified only abstract or sections as labeled; MoRAE/SignSparK/MAMP prior details not independently revalidated in this turn. Exact SOKE paper B-T checkpoint and PA body convention remain unresolved. Results must be described as SOKE-compatible under pinned implementation until parity established. Any claim of transfer is conditional on tested recipe, data and budgets, not universal. 
