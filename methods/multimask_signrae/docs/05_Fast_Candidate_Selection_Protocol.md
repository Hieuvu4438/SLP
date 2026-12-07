# Resource-efficient masking candidate selection for 3D SLP

**07/12/2026 | Experimental protocol v2 | Standalone selection guide for Methods A/B/C and SSL_SLP**

Mục tiêu: giảm chi phí tìm masking policy tốt mà không đánh đồng proxy tốt với generation tốt. Không cần train đầy đủ 9×3 methods. Đây là kế hoạch, chưa có kết quả thực nghiệm mới. Tài liệu 01–04 có mask registry, architecture, score và SOKE protocol đầy đủ; dùng đúng các candidate IDs đó. Không dùng test để ra quyết định.

## 1. Evidence và budget thực tế

Đọc CSV `PHOENIX_SEED17_TRAINING.csv`: C1 JEPA 80k, 61,338.7s=17.04h; C2 codec 80k, hai segments 20,837.0+30,768.0s=14.33h; C3 refine 15k=2.11h; C4 flow 100k=5.23h; duration 10k=.080h. Tổng theo elapsed của CSV 38.79h, báo cáo user ~38h54m có thể tính thêm overhead. Không cộng `elapsed_seconds` từng dòng; cộng max theo segment để tránh tính double. Microbatch C2 tăng từ4→16 sau20k theo user; throughput trước/sau không đồng nhất. C1 4k=1.27h,8k=2.53h,20k=6.10h,40k=9.73h; C4 8k=.42h,20k=1.04h,40k=2.06h. C2 sau resume khoảng .513s/update; codec 4k ~.57h ở throughput nhanh (trước resume 1.48h). Cần benchmark lại 25fps native, full sequence length, cache và hardware. Tính thời gian như estimates, không SLA. GPU memory/time phụ thuộc T và attention.

Seed17 JEPA raw loss best4k, nhưng variance same-position .145→.462, gap real/shuffle .082→.350 @80k. Raw loss với EMA teacher trôi không đủ để xếp hạng. Codec best46k và flow best26k; refine cải thiện clean objective 2.6%, chưa có generated latent test. Flow train/dev diverge; duration ~.62s error. Existing run không chứng minh C0 kém do mask. Historical test đã được nhìn thấy, không dùng lại cho lựa chọn. Chốt native cadence PHX25, 40 manual joints (240 rot6d), neutral face, SOKE reference original. Repo SSL_SLP frame JEPA riêng; same controls and protocol.

## 2. Literature: tại sao multi-fidelity có cơ sở nhưng không bảo đảm

- [Jamieson & Talwalkar, AISTATS 2016](https://proceedings.mlr.press/v51/jamieson16.html): iterative learners có thể phân bổ resource thích ứng và giảm thời gian search bằng successive halving. [Hyperband, JMLR 2018](https://jmlr.org/papers/v18/16-558.html) cân bằng số cấu hình với budget/cấu hình, dùng nhiều brackets. [ASHA](https://arxiv.org/abs/1810.05934) dành cho nhiều workers; một GPU dùng synchronous rungs đơn giản hơn. Không có guarantee rank ổn định giữa SSL probe và SLP generation; use calibrated guardrails, rescue runs.
- [I-JEPA](https://arxiv.org/abs/2301.08243), [V-JEPA](https://arxiv.org/abs/2404.08471) dùng frozen representations cho downstream probing; không cần full encoder fine-tuning để kiểm tra signal. Transfer ở đây là pose fidelity/semantic probes, không phải reuse classification numbers. S-JEPA skeleton recognition [project](https://sjepa.github.io/) và [SignBERT+](https://arxiv.org/abs/2305.04868) hỗ trợ domain-aware masking, không chứng minh generator ranking.
- [MAETok, ICML 2025](https://proceedings.mlr.press/v267/chen25v.html) nghiên cứu latent structure cho diffusion; [RAE](https://arxiv.org/abs/2510.11690) tách pretrained encoder và decoder. MotionMaestro user PDF Table5/8 cho thấy clean recon và downstream generation có thể xếp hạng khác nhau. Vì vậy không loại mọi candidate theo oracle codec đơn thuần. SOKE Table3 kiểm cả reconstruction lẫn generation; [SOKE §4.2](https://arxiv.org/html/2411.17799v3#S4.SS2). [SignTok preprint](https://arxiv.org/abs/2611.23944) nhấn mạnh text-aligned latent; geometry proxy không đảm bảo semantics.
- MoRAE [arXiv](https://arxiv.org/abs/2607.29180) là nguồn động lực cho trajectory masking và frozen compact codec. Full paper không truy xuất được trong lượt này; không dùng số Table4 trước đó làm evidence đã xác minh. Repo SSL_SLP triển khai trajectory masking như baseline.

**Đề xuất của chúng ta:** successive halving theo stage-specific probes/cheap generation, không phải thuật toán Hyperband nguyên bản. Calibration xem Spearman/Kendall giữa proxy, pilot và full downstream ranks; chưa biết correlation trước khi có thực nghiệm. Không dùng zero-cost score (parameter count, gradient norm, rank) như predictor chắc chắn; representation collapse diagnostics chỉ gate lỗi. Giữ baseline và rescue candidate để tránh bỏ winner chậm hội tụ.

## 3. Freeze protocol, candidate library and hypotheses

Run IDs: C0 original H+C+S+B; C1 H+C+S0+B0; C2 H+C+S+B0; C3 H+C+S0+B; C4 H+C+T; C5 Hs+F+T; C6 J+T; C7 H+W+T; C8 H+C+E(T); all with R5. Weights fixed as 01–04 §2: C0–3 30/25/25/15/5; C4/5/7/8 30/25/40/5; C6 55/40/5. H short spans + whole fingers; Hs short only, F full finger trajectory, J full joint trajectory, C cross-hand/arm, W wrist-arm, T temporal block, S sign-phase, B boundary, S0/B0 matched random placements, E motion-aware placement, R random patch. J-only/R-only baselines; J95/T95 for matched R5 mixture. R0N repo existing manual trajectory mixture distinct from J-only. No face and no root path masks. Dataset scope PHX-only first, then union with same split/weights. All mask spans seconds matched as cadence differs across datasets. No candidate-specific encoder hyperparameter tuning; full mask contract in each method file.

Prioritize six configs `[J-only,R-only,C0,C4,C7,C5]`; if segmentation audit fails, C0_event or fallback variant explicitly named, run C1 and record eligibility. Additional C6/J95 if J competitive, C1/C2/C3 factorial only after boundary evidence, C8 if T promising. H/C/T/F-only targeted diagnostic only if causal attribution desired. If all structured fail, stop and keep J baseline; don't add more masks blindly.

## 4. Phase -1: zero-retrain forensic diagnostics (existing artifacts)

Use seed17 checkpoint/source snapshots from user's local environment, not present in this response. Test old 20fps dev on two tracks: historical same 20-neutral vs 25-SOKE export (original GT). Preserve all 519; fixed 128 stratified subset for faster iterations, then full. Build new native 25fps loader independently, run exact eval parity. Correct 133D schema manual120+13 neutral, SOKE release stats, fixed shape/regressors, 12 body/21 per hand; PA body_full and body_ua separate; summed DTW, path-normalized diagnostic, internal BLEU distinct. See files01–04 §1 and uploaded SOKE protocol. No reusing 20fps old scores in native search as causal evidence.

| Job | Inputs | Output | Action rule |
|---|---|---|---|
| F0 | old 20fps predictions and dev refs | 20 neutral + 25 export parity | Correct protocol before comparison |
| F1 | C2-best + C3-best, clean dev pose | oracle DTW & same-frame FK, finger/loc/vel | If high, full-H probe vs codec; don't rerun flow |
| F2 | retained C4 checkpoints around26k | same latent noise, oracle T, true/shuffled caption, same sampler | text sensitivity & actual generation ckpt ranking; if no ckpt, train short flow only |
| F3 | predicted and oracle T, identical seed | duration gap, signed bias per quartile, normalized path errors | if major, train duration once/native and improve separately |
| F4 | SSL 4/20/40/80k if retained, random | frozen linear/full-H probe, same layer/crop | choose candidate teacher, not raw loss |
| F5 | C2 vs C3 D only, identical oracle/generated Z | E_geo change, raw metrics | remove C3 if no robust benefit; same Z means no flow retrain |

No fixed cutoff for "major gap" established; use paired difference and relative gap e.g. >5% E_geo as trigger, preregister before observing. If only best checkpoints retained, document missing; don't create fictitious late teacher. Verify old C2 losses exact units; 5/10/5 meter weights vs normalized 0.5/1/.5 are equivalent only if dividing error by .1m. Recompute runtime/calibration before launching. Lock repaired recipe using J and C0 only, same compute and 25-native. Compare each modification separately (FPS unavoidable protocol fix; selection rule, flow cap, text model, compressor). No causal comparison between legacy recipe and all modifications at once.

## 5. Phase 0: mask simulator, no GPU learning

Sample 1,024 train clips PHX and e.g. 256 per CSL/H2S, 8 deterministic masks each family. Report actual per-family ratio, target count, %body vs hands, per-finger/side frequency, span length seconds, context anchors, fallback, rejected samples, missing slots, duplicate frames due SOKE benchmark crop; mask histogram per length bin. Rmatch templates generated from C0 train histogram, not dev. S/B confidence audit 50 train/30 dev per corpus, no linguistic claim if only heuristic motion events. Energy audit high scores vs visual PGT artifacts, mixture .5 uniform. Test mask invariants and mutate hidden values. For SSL_SLP delta leak test both endpoint visibility (pose[t] and delta[t+1]); face always neutral and no loss. Fix invalid family implementation before training. If mask cannot produce enough eligible context, revise geometry or drop with recorded reason. No rank by mask ratios alone.

## 6. Multi-fidelity schedule: 6 → 4 → 2 on one GPU

**Primary lane JEPA + RAE**, share SSL checkpoints with Method B. Use seed17 for initial ranking, same random initialization, same training IDs/crop seeds and batch effective32, update/valid frame exposure. On native PHX, keep equal planned SSL80k LR/EMA horizon across rung resumes (warmup2k, cosine on full cap); not restart schedule at promotion. Store full optimizer/RNG states at step 2k,4k,8k,12k,20k,40k,60k,80k. Do not compare one candidate trained 8k with another 20k in same rung. Use actual valid frames/update and GPU-hours. If different memory behavior, log and apply fair max tokens. `rank` is only within method family and rung.

| Rung | SSL budget cumulative | Evaluation budget (each) | Keep/promote |
|---|---:|---|---|
| A | 6 × 8k | linear ridge + 1k–2k full-H probe, fixed dev128 | 4: J protected, C0 protected for reference (if healthy), top 2 diverse structured candidates; R may be promoted if strong, otherwise keep results and rescue |
| B | 4 × 20k (resume +12k) | compact pilot 4k + cheap flow 6–8k, fixed dev128; oracle & predicted T | 2–3 finalists: J protected, best structured, optional near-tie/rescue; if R dominates include R |
| C | 2 × 40k (resume +20k) | codec 10–20k, flow 15–20k, full dev519 at cheap then official sampler | select finalists by predicted-length E_geo + guards |
| D | finalists to convergence (cap80k SSL,50k codec,40k flow) | full dev, 3 training seeds; only final locked test | report winner vs strongest baseline, no winner if uncertain |

C0 and J reference might force extra promotion; never protect an actually broken/nonfinite candidate. If low-budget rank uncertain, add third slot, not force discard. If R removed at A, full-budget R-only required for claim structured > random; otherwise only pilot claim. If C0 removed after B, preserve full C0 on same recipe if claim superiority to original. Core search budget and confirmatory runs are distinct. Short screening can use fewer train clips only as optional alternative if all candidates same stratified subset and proxy calibration; default use whole train (random updates), not model width reduction because architecture×mask interaction. Smaller crop schedule same across arms, no resize temporal speed; native 25fps. For low budget, start 4 configs J/R/C0/C4 and run C7/C5 after phase A, but label incomplete search.

**Teacher checkpoint selection inside each rung:** compare 4k and current 8/20/40k on identical probes; use current teacher if rank close and training healthy, otherwise pick best dev probe + pilot codec; freeze choice before downstream. A late teacher can be good despite higher loss. Candidate policy optimization and checkpoint selection are nested; preserve all logs, same checkpoint grid and probe budget per candidate. For candidate with slow curve, keep rescue if improving or within 2% threshold. Rank on both 4/8k and 20k to detect crossing. Never rely on raw SSL loss or rank of teacher variance alone.

## 7. Exact proxy evaluation recipe

### 7.1 Feature/probe cache and leakage controls

For each checkpoint, extract frozen clean H on train subset 1,024 stratified IDs (fixed) and dev128/192 (fixed; no test). Compute full clip features once; if probing crops, slice only if encoder context definition same (contextual features from full clip ≠ crop features). Save metadata hash: encoder state, layer, normalizer, fps, manifest, crop. FP16/BF16 feature cache permitted after numerical parity vs FP32; compute feature statistics FP64. H size K×40×192 can be big: for 128-frame T, 64×40×192=491,520 floats ≈0.94 MiB FP16 per clip, ~1GiB for 1,024, much larger than pose; disk cache/memmap or stream batches. Never cache all train teacher features during SSL (teacher changes). Cache fixed frozen features for C2 only. Repo frame H768 per frame smaller; preserve its last4 extraction. Cache mBART features only if frozen and tokenization/corpus IDs fixed; repo fine-tuned mBART cannot cache final encoder outputs without changing method.

### 7.2 Linear/ridge probes (fast)

Train same probe architecture/hyperparams per candidate. Inputs clean H, targets independent physical GT fields: normalized rot6d per joint, wrist-local keypoints (including fingertips), torso-relative wrists, relative wrist vector, adjacent velocity. Use pooled/concat part features as needed for wrist/bimanual; no clean target in feature input beyond frozen H. For joint token probe, projection H[t,j]→two-frame rotation12. For wrist probe concatenate related body/part H with fixed pooling; choose same for all. Ridge fit `W=(H^T H+λI)^-1 H^T Y` streaming covariance / SVD, λ grid [1e-4,1e-3,1e-2] selected on train split heldout, fixed across candidates or same budget; standardize features train-only. If linear fails, small 2-layer MLP width128/192, same updates1–2k; not infer info loss from linear alone. Decode to rotations then FK with correct physical units. Log finger angle rad, fingertip mm, wrist mm, bimanual distance mm, velocity m/s. Effective rank/variance from same position across clips (not mixing positional embeddings). Context shuffle benchmark uses fixed masks and aligned valid length, normalized gain, constant predictor; not score of representation on clean input. Gate nonfinite/collapse obvious, never reject only due low rank.

`E_probe=.40log(fingertip/ref)+.25log(wrist/ref)+.15log(geo/ref)+.10log(vel/ref)+.10log(bimanual/ref)`. Reference same rung J. Use ε only for denominators numerically positive; if reference zero, report absolute difference and fail score rather than divide. Score lower better. Example ratios candidate [.94,1.02,.97,1.00,1.01], score ≈ -.022, ~2.2% improvement; this is illustration only. Use paired clip bootstrap 2k and uncertainty; do not compare absolute latent distances across different teachers.

### 7.3 Full-H oracle and compact codec pilot

Train shallow full-H decoder (2–4k max) and compact Z decoder 4k on common frozen features. Full-H removes bottleneck; compact uses same part dim64 and same architecture for C, same Gaussian64 frame codec for repo. MAE A already has E/C/D jointly trained; oracle decode directly at A rung, same evaluation. B doesn't need codec for inference; use C diagnostics as proxy only. Same train subset or full train distribution, checkpoint budgets; no skip. Compare true pose decode same duration (framewise + SOKE DTW), no resampling beyond official reference protocol. Evaluate E_oracle like E_geo; check hand vs wrist and dynamics separately. Poor full-H may indicate teacher or probe capacity, poor compact relative full-H suggests compressor. Do not automatically discard if good semantic probe or strong dynamics but modest oracle. Low oracle error insufficient to establish latent generability. Spectrum: rank, std-floor count, covariance condition, train/dev latent drift, decoder sensitivity to normalized noise .02/.05. Gaussian compressor only variant after evidence; no changing dims in search. Use codec-specific train stats; freeze codec during pilot flow.

### 7.4 Cheap generator pilot (critical)

Use same generator architecture as full when affordable, train 6–8k (core flow .19s/update historical; ~.3–.42h each, excluding new FPS/caches). Avoid tiny model ranking unless calibrated. If speed further needed, width192/depth4 reduced DiT only as an explicitly separate low-fidelity rung for all, compare ranks on ≥3 candidates vs full architecture. Train on full train paired clips; frozen latent caches and frozen mBART tokens (only core fixed text). Use same duration head trained once for frozen text setup, predicted length primary, oracle separate. Fix noise by clip ID+seed (not caption), cheap sampler Euler5 or Heun10, compare rank to final Heun25 on subset. Repo uses Euler5 final so no sampler fidelity gap, preserve temperature. All metrics same SOKE native grid, actual summed DTW. Stage B2 cheap pose flow may be slower because backprop through teacher; measure. For each candidate true vs shuffled captions (same language and length bin, derangement), fixed oracle T/noise; use same frozen BT scorer if available; meaningful true advantage should exist, bootstrap. Dynamics ratios alone not enough. Fixed dev noise/time MSE bank only diagnostic. Score E_geo from actual sampled motion, not velocity MSE. No sharing flow weights across different latent coordinate systems; fresh same init and equal steps; cannot reuse old compressor/flow simply because shape identical. Save oracle/predicted metrics with tags.

### 7.5 Proxy calibration and promotion

At least J, C0, best structured and one near-tie/diverse candidate should have pilot scores, and ≥3 distinct candidates full(er) downstream where budget allows; estimate Spearman rank correlation `ρ=cor(rank(proxy),rank(full))` and Kendall τ, bootstrap clips/seed and report uncertainty. Tiny sample (n=3) is weak; aim n≥5 across studies if possible. If proxy rank inversion (e.g. probe winner not pilot winner) or ρ<.5, widen promotions and prioritize pilot flow; .5 is proposed threshold not established. Never tune weights after seeing test. Keep "rescue" candidate with good hand or dynamics but poor composite, train one more rung; check low vs high budget rank. Do not claim guarantees of finding global optimum.

## 8. Candidate decision rule, metrics and uncertainty

Reference same-budget J (or R0N for repo; lock). Lower score better:

`E_geo = .45 ln(JPE_hand/J_hand) + .25 ln(JPE_body/J_body) + .20 ln(PA_hand/J_PAhand) + .10 ln(PA_body_ua/J_PAbody_ua)`

All metrics exact summed DTW same protocol/ID/sampler. `improvement=100*(1-exp(E_geo))`. Macro-average E_geo across corpus (equal weights, do not pool clips). Keep body_full PA in separate column; only choose body_ua for operational ranking until official convention verified. Report per-step normalized DTW separately, native physical velocity/accel and duration MAE seconds. Score only when all mandatory metrics finite and reference positive. Handshape JPE wrist-local and PA can hide global location; add body-relative wrist/fingertip and bimanual distance metrics. Guardrails from files01–04 §5: valid100%, no collapse, neither hand/body JPE >5% worse vs J unless predeclared, speed/accel ratio .70–1.30 with timing/static checks, BT ≥baseline−1 BLEU point using same scorer; no scorer means geometry-only provisional. For semantics use paired corpus bootstrap, not per-sentence BLEU average, and GT ceiling. Predicted length ranking final; oracle only diagnosis. If no candidate passes, report no winner. If two within 2% and overlapping CIs, prefer simpler/more robust or keep both. Optional sensitivity weights; not select based on whichever metric favors preferred model.

Paired bootstrap per clip or cluster source video 2,000 resamples. Multi seeds 17/29/43 for final, mean/std and paired deltas; clip bootstrap ≠ training-seed variability. Don't tune candidate based on same test set. Test access log. Multiple comparisons: report all configurations and unadjusted CIs as exploratory; confirm primary selected-vs-J contrast with held-out protocol/seed, optionally Holm for many claimed comparisons. No claims generalization across corpora from PHX-only. Pretrain and score union finalists, per-dataset flows in repo; ensure shared union exposure, no overlap. If validation tuning large, split dev into screen and confirm (e.g. fixed 128 screen /391 held-out remainder, use full dev only for final locked score, no recursive tuning confirm). For other corpora use same split strategy. If dev already used extensively, declare limitation; cannot create independent test from historical test.

## 9. Budget accounting and reuse strategy

Historical stage costs (CSV) are not forecasts for native 25 or union. Example SSL rungs A 6×8k=48k, B 4×12k extra=48k, C 2×20k extra=40k →136k cumulative SSL updates instead of 6×80k=480k (71.7% fewer SSL updates). Using recorded per-run intervals: A6×2.53h=15.2h, B4×(6.10−2.53)=14.3h, C2×(9.73−6.10)=7.3h →36.8h approximate SSL **before full convergence**. New 25fps may cost more. Rung B four codec4k (post-resume rate .513s/update) ~2.3h plus four flow8k ~1.68h, probe/cache/eval overhead additional. C two codec20k and flow20k could cost ~5.7h+2.1h (if cache rates similar); only incremental if same teacher fixed — changed teacher invalidates codec and flow, budget conservatively fresh. D finalist full training costs additional; if SSL resumes40k→80k historical 7.31h each. Compare 6 full legacy runs ≈232.7 GPUh just one method; proposed screening rough 49h before D (36.8+2.3+1.7+5.7+2.1 plus unknown probes; arithmetic known subtotal48.6). This is not a promise of 79% total savings: final confirmatory runs, new FPS and uncertainty change costs. Set budget cap and remeasure after first run. A shorter 4-config option cuts A cost by ~5h and B/C conditional. Actual GPU time report from logs, count stopped runs.

Reuse graph:

- B1=C1 exact same teacher checkpoint for Method B and C. Do not re-pretrain JEPA to evaluate both. B raw flow different, C compact flow different.
- A pretraining separate. Start MAE with clean-only/J/R/C0 and selected JEPA winner + one runner-up; if claim best MAE mask need own screening; no ranking guarantee transfer.
- Repo R1 same frame model distinct encoder from core; start R0N, J/R, C4, selected winner, C0 as budget allows. R2 import matching core checkpoint if pretrain scope/normalizer correct, no new SSL cost; train adapter+codec+flow from scratch. For mask effect compare R2-J vs R2-win. R0N/R1 masks require new frame pretraining; no silent swap latent space.
- Native duration head once per fixed text model/corpus. Repo text finetune requires joint duration/flow learning; don't share if text changes. Decoder-only refinement with identical Z can reuse flow for evaluation, no retrain. Cache reference FK once by protocol/asset/hash; cache latent stats train-only and latent cache by codec SHA. SOKE evaluation old full test ~392s from upload; cheap dev subset reduces cost but final full dev all. No test in search. Cache GT 133D normalized and FK on disk (IDs stable), vectorized DTW parity. Don't cache generated features across noise/ckpt changes. Use torch.inference_mode for frozen enc/GT; gradient teacher on B2 predicted path required. BF16, length bucket, CPU data cache, pinned memory, profiler. No changing microbatch/accum reduction mid-rung unless documented and parity verified.

## 10. Experiment registry and pseudocode

Recommended local manifest (proposed CLI not existing code):

```yaml
study: slp_native25_mask_search_v2
method: jepa_rae
split: dev
seed: 17
candidates: [J-only, R-only, C0, C4, C7, C5]
rungs:
  - {ssl_updates: 8000, probe_updates: 1000, keep: 4}
  - {ssl_updates: 20000, codec_updates: 4000, flow_updates: 8000, keep: 2}
  - {ssl_updates: 40000, codec_updates: 20000, flow_updates: 20000, keep: 2}
  - {ssl_updates: 80000, codec_updates: 50000, flow_updates: 40000}
protected: [J-only, C0]
score: E_geo
fps: soke_native
reference: J-only
selection_split: dev_screen
final_split: dev_confirm
```

```python
for rung in rungs:
    for c in active:
        resume_ssl(c, rung.ssl_updates) # same full planned schedule
        candidates = periodic_checkpoints(c)
        ckpt = choose_by_fixed_probes(candidates)
        result = probe(ckpt, fixed_train_ids, fixed_dev_ids)
        if rung.codec_updates:
            space = fit_codec_from_frozen(ckpt, rung.codec_updates)
            result |= oracle_eval(space, dev_ids)
            flow = train_pilot_flow(space, rung.flow_updates, same_seed)
            result |= evaluate(flow, dev_ids, predicted_duration=True)
            result |= evaluate_shuffle(flow, dev_ids, oracle_duration=True)
        write_record(c,rung,result,hashes,actual_gpu_seconds)
    active = promote_with_guards_and_diversity(active, protected, keep=rung.keep)
# locked finalists repeat seeds, full dev, test only once after frozen configs
```

Fields CSV/JSONL: `study,method,candidate,policy_hash,seed,phase,stage,ssl_step,ckpt_sha,codec_sha,flow_sha,fps_policy,data_scope,train_ids_hash,dev_ids_hash,actual_updates,valid_frames,target_slots,body_target_fraction,mask_fallback,elapsed_gpu_s,probe_finger,probe_wrist,probe_vel,probe_bimanual,rank,variance,shuffle_gap,oracle_hand,oracle_body,jpe_hand,jpe_body,pa_hand,pa_body_ua,pa_body_full,dtw_pathlen,bt_bleu_internal,bt_bleu_soke,bt_status,speed_ratio,accel_ratio,duration_mae_seconds,sampler,nfe,cfg,score,guards,decision,reason`. Per-clip records separate. Status `pending/running/stopped/promoted/failed/finalist/locked`, reason mandatory. Do not mark `failed` simply because score not yet measured. Save score reference and weights hash to avoid drift. Report per-corpus counts.

## 11. Practical first launch order

1. Repair FPS/schema, verify evaluator parity and run F1–F5 on retained dev artifacts. If codec bottleneck or weak text dominates, fix shared recipe before any mask search.
2. J-only + C0 + C4 with same native encoder and 8k checkpoints; add R-only, C7, C5 to core six. No full run at this point. Use probes and later cheap flow. Include legacy trajectory R0N as separate repo control.
3. Promote 4 at 20k; pilot codec+flow, compare true/shuffled captions and predicted/oracle length. Check ranking stability. Promote J and best structured to full dev; optional third if uncertainty. Run C1–3/C6/C8 only to resolve meaningful questions, not automatic exhaustive sweep.
4. Run MAE comparison with selected policies, reuse teacher for B. Run SSL_SLP R1 mask-only, then R2 encoder swap. Match generation protocol within family, do not claim same architecture for cross-family. Repeat seeds and union train finalists, test after lock.

No paper establishes that this specific selection algorithm is optimal for SLP. It reduces expected wasted compute under empirically validated proxies, not a guarantee. Any finding of single-mask superiority is scientifically valid. The critical outcome is robust **Text-to-Sign** generation, not winning SSL loss or a reconstruction-only leaderboard.
