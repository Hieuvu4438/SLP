# Multi-Mask JEPA + RAE v2 trên PHOENIX

Cấu hình chính dùng 7.092 clip train và 519 clip dev PHOENIX ở 25 fps native. SSL học từ 40 khớp quay, patch 2, crop 80/120/160/240 frame. CODEC, FLOW và LENGTH nhận clip đã áp dụng quy tắc 40–400 frame của SOKE. LENGTH dùng chung trong mỗi seed. Inference chỉ nhận văn bản và ngôn ngữ ký hiệu. [Thiết kế v2](03_MultiMask_JEPA_RAE_SLP_v2.md) · [Protocol chọn ứng viên](05_Fast_Candidate_Selection_Protocol.md)

## Chạy thí nghiệm

Chạy từ thư mục gốc repo. Mỗi thư mục study giữ một tiến trình, khoá cấu hình và kiểm SHA-256 khi resume. Một process chạy các candidate tuần tự.

```bash
# Kiểm dữ liệu, geometry và phân bố mask trên train
python -m methods.multimask_jepa_rae.v2 run \
  --output outputs/multimask_jepa_rae_v2_phoenix --until audit --device cuda

# Train sáu ứng viên đến 8k. Chạy lại với --until B, C hoặc D để tiếp tục.
python -m methods.multimask_jepa_rae.v2 run \
  --output outputs/multimask_jepa_rae_v2_phoenix --until A --device cuda

# Ước lượng cho cấu hình chuẩn
python -m methods.multimask_jepa_rae.v2 estimate \
  --profile outputs/multimask_v2_validation/profile_chunk1024/estimate_rates.json

# Chấm test với một seed/candidate đã được ghi trong final_lock.json
python -m methods.multimask_jepa_rae.v2 test \
  --output outputs/multimask_jepa_rae_v2_phoenix --seed 17 --candidate J-only
```

Giữ cùng device khi chuyển từ audit sang train. CLI kiểm dữ liệu PHOENIX dựa trên annotation release và file pose đã pack từ các fit theo frame. Sáu clip train/dev được đối chiếu giá trị từng frame với loader SOKE đã pin ở `5cbc55d`. SOKE PHOENIX release có 7.092 annotation train, còn dataset video RWTH công bố 7.096. Đối chiếu đầy đủ bốn ID chênh lệch cần manifest gốc RWTH theo cùng cách định danh.

Có thể chạy một study riêng bằng `--config local.yaml`. Đổi `candidates` để chạy C1/C2/C3/C6/C8, J95/T95, các baseline một mask hoặc tổ hợp mới. Với tổ hợp tự định nghĩa, khai báo tên trong `candidates` và tỷ trọng trong `custom_policies`, tổng đúng 100. J-only là chuẩn nội bộ cố định. C0 được ghi `C0_event` vì S/B hiện dùng mốc sự kiện từ tín hiệu cổ tay và ngón tay. C1–C3 giữ đối chứng vị trí ghép cặp. Báo cáo audit cho biết hiệu lực và tỷ lệ fallback theo họ.

| Rung | Công việc | Tiêu chí |
|---|---|---|
| A | 6 × 8k SSL, ridge trên 1.024 clip train, full-H 1k, dev-screen 128 | Probe bàn tay/cổ tay/vận tốc, kiểm collapse, giữ J và C0 nếu khoẻ |
| B | 4 × SSL đến 20k, compact codec 4k, flow 8k | Heun10 với predicted length và kiểm true/shuffled caption với oracle length |
| C | 2 ứng viên dự kiến, SSL đến 40k, codec/flow đến 20k | Dev 519, Heun10 rồi Heun25, bootstrap theo broadcast |
| D | J và finalist, cap 80k/50k/40k, seed 17/29/43 | Đánh giá dev đầy đủ và khoá từng checkpoint. Chỉ khoá ứng viên thắng J khi chênh lệch ghép cặp có lợi ở cả ba seed |
| Test | 642 clip trên PHOENIX cho từng model/seed trong lock | JPE, hai PA-body convention, PA-hand, chi tiết từng clip, neutral-reference track. B-T chỉ có khi có scorer xác minh |

Monitor `seed17/rung_A.json` đến `rung_D.json`, `updates.jsonl` từng stage và `final_lock.json`. Mỗi nhánh downstream ghi chọn teacher, checkpoint codec/flow, spectrum, trace thời lượng và score từng clip. Trạng thái test của seed 17 legacy được ghi là test đã quan sát. Với `holdout_confirm: true`, rung C dùng phần dev còn lại, còn rung D chấm full dev cho bảng cuối. Các ứng viên dùng cùng clip ID và sampling seed trong từng so sánh. Khi teacher đúng checkpoint được giữ, tiếp tục CODEC. FLOW chỉ tiếp tục khi cả codec và chuẩn hoá latent còn khớp. Mỗi rung cố định lịch đến cap cuối, nên có thể mở rộng budget mà không restart LR/EMA.

## Cách so với paper

| PHOENIX test công bố | JPE body / hand ↓ | PA body / hand ↓ | Chỉ số ngôn ngữ |
|---|---:|---:|---|
| SEEL | 4,45 / 6,19 | — | SiCLIP R@1 62,46, DTW-JPE All 8,47 |
| SignNMFlow mono | 4,37 / 5,57 | 3,85 / 1,07 | B-T BLEU-4 16,15 |

SEEL dùng R@1 của SiCLIP với pool theo lô và JPE All gồm các điểm mặt. SignNMFlow dùng BLEU-4 từ back-translator của SOKE. V2 báo JPE body/hand trực tiếp trên pose SOKE, kèm PA fit full và fit 12 điểm. Bảng paper là mốc mục tiêu. Cần chấm prediction của baseline và v2 trên cùng cohort, policy face, phép PA và scorer để kết luận vượt paper. Kết quả v2 chỉ sinh manual motion, với jaw/expression raw zero. [SEEL, bảng 1 và phụ lục A.2](https://arxiv.org/html/2611.33588v1#S4.SS1) · [SignNMFlow, bảng 1 và mục 4.1](https://arxiv.org/html/2609.33339v1#S4)

`score-soke-bt` kiểm ID, SHA archive và scorer trước khi tính BLEU-4 theo SOKE. Checkpoint back-translator PHOENIX chính thức vẫn chưa được xác minh. Khi thiếu checkpoint, pilot và finalist ghi geometry-only provisional. Repo có checkpoint SiCLIP release của MaDiS. Adapter dùng crop của SiCLIP, checkpoint MaDiS và batch 45 theo thứ tự annotation. SiCLIP có thể chấm trên thư mục output có `metrics.json` và `predictions_25fps.npz`.

```bash
repo="$PWD"
cd third_party/MaDiS
PYTHONPATH="$repo:$repo/src:$PWD" .venv/bin/python \
  -m methods.multimask_jepa_rae.v2.siclip \
  --evaluation "$repo/outputs/multimask_jepa_rae_v2_phoenix/test/seed17/J-only"
```

Corpus union là một study riêng với cấu hình `corpora: [phoenix, csl, how2sign]`. How2Sign dùng frame indices theo loader SOKE và timestamp nguồn để tính vận tốc. Với CSL-Daily, video gốc được thu ở 30 fps. Truyền `--csl-fps` khi đã đối chiếu packed poses giữ cadence đó. Cần kiểm full counts cho union trước khi chạy chính. Timing PHOENIX chỉ áp dụng cho study PHOENIX. [CSL-Daily, CVPR 2021, mục 4.1](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhou_Improving_Sign_Language_Translation_With_Monolingual_Data_by_Sign_Back-Translation_CVPR_2021_paper.pdf#page=5)

Đã kiểm index train/dev của hai corpus bổ sung. CSL-Daily có 18.399/1.077 clip, How2Sign có 30.938/1.722 clip. Archive ASL sinh ở 24 fps danh nghĩa, còn benchmark geometry giữ nguyên frame grid của reference từng clip. Phép đo dynamics vật lý bỏ các cặp có lưới khác cadence hoặc đã lặp frame. [Audit train/dev union](../../../outputs/multimask_v2_validation/union_train_dev_index.json)

## Rà soát code theo hợp đồng

| Code | Hàm và điều kiện đã rà |
|---|---|
| [masks.py](../v2/masks.py) | `rng_for` và `policy` định dạng khoá và thứ tự họ ổn định khi resume. `length_bin`, `select_bank` và `random_mask` lấy mức khó từ bank train, giữ giới hạn visible. `block`, `fractional_span`, `spatial` và `temporal` hoạt động theo patch. `segment_template`, `event_mask`, `legal`, `sample` kiểm số target, anchor và paired severity, ghi đúng fallback. `motion_metadata` xử lý timestamp nguồn và khớp không quan sát. `Mask.record` và `summarize` ghi hash và exposure. |
| [data.py](../v2/data.py) | `Clip.key`, `nominal_fps`, `paired_indices`, `manifest` gắn ID, cadence, crop và digest. `release_identity`, `index_splits`, `upstream_parity` kiểm loader gốc, ID trùng và dữ liệu hữu hạn. `cohort` cố định strata. `Source.__init__`, `raw`, `indices`, `item`, `sample`, `batches`, `update`, `sequential` giữ cùng order/crop theo draw, và cấp metadata-only cho FLOW/LENGTH. |
| [audit.py](../v2/audit.py) | `motion_tracks` lấy vận tốc ngón/cổ tay từ rot6d và validity, `observed_patches` gom quan sát, `metadata_window` lấy đúng crop, `calibrate` fit threshold và matched banks trên train. |
| [optimize.py](../v2/optimize.py) | `FullDecoder` chỉ giải mã từ H của frozen encoder. `initialize`, `frame_intervals`, `StudyTrainer.learner`, `autocast`, `masks`, `text_for`, `embed`, `latent_cache`, `objective_v2`, `optimize`, `pose_stats_for`, `fixed_bank` kiểm biên seed/gradient, cache, thời gian vật lý, accumulation, full horizon, và bank dev. EMA chỉ cập nhật sau optimizer. |
| [probe.py](../v2/probe.py) | `features`, `patch_targets`, `fit_ridge`, `physical_metrics`, `ridge_report` duy trì feature/target cùng lưới và fit train-only. `PositionStats.__init__`/`add`/`report` center từng joint/time trước eigenspectrum. `effective_rank`, `latent_report` kiểm rank và std-floor ở latent đã freeze. |
| [evaluate.py](../v2/evaluate.py) | `sampler` khôi phục bước suy luận sau phiếu chấm. `shuffled_captions` ghép trong ngôn ngữ và bin thời lượng. `DevelopmentEvaluator.__init__`, `tracks`, `oracle`, `generated`, `score` kiểm ánh xạ ID, độ dài, neutral/reference geometry, data split và native-timestamp dynamics. |
| [select.py](../v2/select.py) | `weighted_log`/ `macro_geo` yêu cầu mẫu số dương hữu hạn. `cluster`, `paired_delta` resample cùng broadcast ở cả hai arm. `representation_guards`, `generation_guards`, `promotion`, `rank_transfer` tách proxy, gate và điểm sinh pose. |
| [study.py](../v2/study.py) | `merge`, `config`, `hash_value`, `read_json`, `freeze`, `interval_grid`, `segmentation_label` pin recipe. `Study.__init__`, `prepare`, `probe`, `train_ssl`, `teacher`, `full_h`, `evaluator`, `duration`, `codec`, `optimized_checkpoints`, `flow`, `refine`, `branch`, `rung`, `execute`, `lock` quản lý stage, đúng dependency và khoá test. |
| [parity.py](../v2/parity.py) | `selected_functions` và `upstream_cost_fns` dùng đúng body của hàm release. `compare_pair` kiểm summed DTW hai tay, body và hai kiểu PA. `verify` kiểm FK và hand mean round-trip trên train/dev. |
| [CLI](../v2/__main__.py) · [Final test](../v2/final_test.py) · [SiCLIP](../v2/siclip.py) · [Budget](../v2/budget.py) · [Profile](../v2/profile.py) | `main`, `locked_test`, `evaluate_locked` kiểm lock và split trước khi đọc test. `align_archive`/ `evaluate` kiểm hash, crop riêng cho retrieval và order theo upstream. `estimate` tính chỉ số theo rung, `measure` đo batch và kiến trúc chuẩn. |
| [Code dùng chung](../training.py) · [Pose](../pose.py) · [Flow](../flow.py) | `Trainer.make_flow`, `Attention.forward`, `rotary`, `FlowBlock.forward`, `LatentFlow.__init__`/`forward`, `Duration.lengths` nhận RoPE và clamp v2. `ManualGeometry.loss`/`_loss` và `_hand_landmark_joint_ids` dùng dt vật lý và SOKE landmarks. `sample_latents` tạo noise không phụ thuộc caption trong v2. `save_inference` chấp nhận đường dẫn theo rung. `prediction_at_25fps`, `evaluate_phoenix` và `score_pair` giữ native output, kiểm lock và báo hai convention. |

Trong rà soát, test phát hiện họ S/S0 ban đầu nhận seed khác do `np.str_` và `str` có biểu diễn khác nhau. Đã chuẩn hoá kiểu và kiểm 40 draw cho từng cặp S/S0, B/B0 và T/E(T) trên availability đầy đủ. Một test khác so từng tensor của train liền mạch và train resume, có dropout và generator noise.

## Kết quả xác minh

- Smoke với dữ liệu thật đã qua A và B cho J-only và C0, gồm full-H, LENGTH, CODEC, FLOW, oracle và predicted-length evaluation. Budget smoke vài update chỉ dùng xác minh đường chạy. Hai nhánh chưa qua cổng dynamics và caption, nên job smoke dừng trước C.
- Parity chạy lại ở 25 fps native. Sai số tuyệt đối DTW lớn nhất **4,40×10⁻⁸** trên fixture thật, ngưỡng **10⁻⁵**. Sai số FK round-trip lớn nhất **2,09×10⁻⁷ m**. [Parity](../../../outputs/multimask_v2_validation/smoke3/shared/parity.json)
- Bộ kiểm thử gồm 38 test, trong đó có resume chính xác, flow checkpoint đổi hạng khi đổi sampler, promotion C/D, cả ba seed trong lock, và từ chối manifest BT có dev.
- C/D, repeat seed đầy đủ, union và test 642 clip của v2 thuộc lượt chạy thí nghiệm dài. Artefact test của v1 chỉ dùng chẩn đoán lịch sử. [Rung B của smoke](../../../outputs/multimask_v2_validation/smoke_final/seed17/rung_B.json) · [SOKE export từ checkpoint smoke](../../../outputs/multimask_v2_validation/smoke_v2_export/metrics.json)

## Thời gian và VRAM trên RTX 5880 Ada 48 GB

Profile đo 24 update sau 4 update warm-up cho mỗi stage, với kiến trúc chuẩn, BF16, batch hiệu dụng 32 và microbatch tối đa 8. Peak dưới đây là CUDA allocated của tiến trình đo. VRAM theo `nvidia-smi` còn tính CUDA context và bộ nhớ reserved. Clip dài nhất, batch inference Heun25 và chạy chung máy cần dự phòng thêm. [Profile](../../../outputs/multimask_v2_validation/profile_chunk1024/profile.json)

| Stage | Giây/update | Peak allocated (GiB) |
|---|---:|---:|
| SSL J-only | 0,636 | 3,27 |
| SSL C0_event | 0,875 | 3,28 |
| Full-H | 0,952 | 2,37 |
| CODEC | 1,064 | 2,58 |
| FLOW từ latent cache | 0,291 | 2,48 |
| LENGTH từ text cache | 0,050 | 1,60 |

CODEC chuyển từ FK chunk 128 lên 1.024 frame, giảm từ 1,74 xuống 1,06 giây/update trong các profile ngắn. Peak allocated của codec tăng khoảng 0,14 GiB. Fitting geometry vẫn chạy FP32. Training stage thực tế sẽ có thêm cache, snapshot, probe và evaluation.

| Mốc PHOENIX, một GPU | Khoảng giờ |
|---|---:|
| Audit + A, có bảng ranking frozen probe | 10,6–21,6 |
| A → B, có kết quả sinh thử đầu tiên (lũy kế) | 26,5–50,1 |
| A → C, chốt shortlist theo full dev (lũy kế) | **48–85** |
| Đến hết D seed 17 (lũy kế) | **95–159** |
| Hai seed xác nhận, seed 29 và 43 | 121–198 |
| Test cuối nếu có finalist được khoá | 0,7–2,4 |
| Tổng lịch 6→4→2, 3 seed finalist | **217–360 giờ, khoảng 9–15 ngày** |

Ước lượng dự phòng cho trường hợp teacher thay đổi giữa rungs và phải train downstream mới. Patience hoặc tái sử dụng đúng latent space có thể giảm giờ chạy. Nếu giữ 3 ứng viên xuyên C và D ở cả ba seed, ước lượng tăng đến **311–514 giờ**. Nhánh C1–C3/C6/C8, ablation về codec/flow và union có budget riêng. [Thông số ước lượng](../../../outputs/multimask_v2_validation/profile_chunk1024/estimate.json)

Audit chuẩn lấy 8 draw mỗi họ trên 1.024 clip train, tổng 106.496 mask. Mean target ratio H **6,7%**, Hs **4,8%**, F **15,1%**, J **25,0%**, C **10,2%**, W **1,7%**, T/E(T) **20,6%**, S/S0 **8,9%**, B/B0 **12,1%** và R **9,0%**. S/B fallback sang đối chứng khoảng **0,59%**. Đây là độ phủ hình học, chưa phải bằng chứng về mốc từ vựng hay chất lượng sinh. [Mask audit](../../../outputs/multimask_v2_validation/profile_chunk1024/shared/mask_audit.json)

### Khi có back-translator nội bộ đã fit trên train

Khai báo `internal_bt` cho mỗi corpus trong cấu hình riêng. Mỗi manifest có `training_split: train` và `train_ids` là ID gốc đã dùng để fit back-translator. CLI kiểm các ID là tập con train của study và pin SHA-256 của cả manifest và checkpoint. Checkpoint cần tương thích với `MBartBT` trong scripts của repo.

```yaml
internal_bt:
  phoenix:
    checkpoint: /absolute/path/best.pt
    checkpoint_sha256: <sha256>
    train_manifest: /absolute/path/scorer_train_ids.json
    train_manifest_sha256: <sha256>
    pose_format: normalized_soke_133_benchmark
    beams: 1
```

Adapter ghi GT ceiling, signature SacreBLEU, dự đoán theo ID và khoảng tin cậy từ corpus BLEU ghép cặp theo broadcast. Cổng loại nếu điểm nội bộ thấp hơn J quá 1 BLEU point trên bất kỳ corpus nào. `verify_specs`, `InternalBT.__init__`, `model`, `score`, `report` và `compare` kiểm provenance, độ bao phủ, đầu vào và pair order. Workspace hiện có log lịch sử của scorer nội bộ nhưng thiếu weights để kích hoạt cổng này trong study mặc định. [Adapter](../v2/back_translation.py)

SiCLIP đã chạy smoke thành công với checkpoint release trên hai dự đoán dev có sẵn. R@1 của pool hai clip là tín hiệu xác minh lệnh chấm. Bảng so SEEL cần pool đầy đủ theo annotation order. [Kết quả smoke SiCLIP](../../../outputs/multimask_v2_validation/siclip_smoke/siclip.json)
