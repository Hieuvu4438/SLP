# Chẩn đoán theo module trên PHOENIX dev

## Material Passport

- Origin Skill `academic-research-suite/experiment-agent`
- Origin Mode `run + validate`, can thiệp ghép cặp trên checkpoint đã train
- Origin Date `2026-12-07`, Asia/Ho_Chi_Minh
- Verification Status `ANALYZED` cho so sánh một seed và probe. Các kiểm tra số học của đường chấm SOKE được ghi phía dưới.
- Version `phoenix_seed17_paired_diagnostics_v1`

## Thiết kế phép đo

Dùng model PHOENIX seed 17, cùng 519 ID dev và cùng checkpoint codec/flow/duration đã lưu. Khi chẩn đoán causal, dùng reference **20 fps**, jaw/expression trung tính ở cả hai phía để cùng format với train. Toàn bộ nhánh dùng Heun 25 bước và CFG 1.0. Tráo caption theo phép gán một-một trên dev, loại mọi cặp caption có chữ giống hệt và tối thiểu hóa tổng chênh lệch độ dài pose tham chiếu. Trong nhánh tráo caption, độ dài cố định và noise key của từng clip vẫn giữ nguyên. Các nhánh fixed dùng số frame thật ở 20 fps. Các nhánh dùng latent sinh C4 giữ cùng noise key và cấu hình sampling. Đối chứng độ dài dùng cùng seed theo clip. Khi số token đổi, CUDA lấy mẫu noise theo shape mới, nên phép thử này giữ seed và thay chiều dài của toàn quỹ đạo. Chấm test theo đường SOKE là một protocol riêng, dùng reference gốc và cadence PHOENIX 25 fps. [Manifest phép chẩn đoán](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/manifest.json) · [Giao thức SOKE](SOKE_EVALUATION_PROTOCOL.md).

| Nhánh | Input của decoder | Thời lượng | Can thiệp |
|---|---|---|---|
| `codec_c2` | Latent encode từ pose thật | Thật | Decoder C2 best 46k |
| `codec_c3` | Cùng latent thật | Thật | Decoder C3 best 4k |
| `flow_best_predicted` | Sinh từ text với C4 best 26k | Dự đoán | Pipeline end-to-end |
| `flow_best_fixed` | Sinh từ text với C4 best 26k | Thật | Bỏ sai số duration khỏi phép phân tích |
| `flow_best_fixed_c2_decoder` | Cùng latent sinh như nhánh trên | Thật | Swap decoder C3 → C2 |
| `flow_best_swapped` | Sinh từ caption tráo với C4 best 26k | Thật | So độ nhạy với caption trên cùng noise/length |
| `flow_latest_fixed` | Sinh từ text với C4 cuối 100k | Thật | So 26k và 100k với cùng decoder C3 |

Manifest được đối chiếu với SHA-256 của run train. Mỗi archive chứa đúng 519 ID, và các nhánh fixed có đúng số frame của reference. Weight encoder và compressor của C2-best/C3-best được kiểm bằng `torch.equal` trước khi dùng chung latent. Probe C1 fit ridge trên cùng 24 clip train và chấm trên cùng 24 clip dev, với clean input, crop giữa tối đa 96 frame. Với probe, các đầu ra teacher đều được chấm bằng cùng code, pose stats và tiêu chí. Các cặp can thiệp sử dụng bootstrap theo broadcast nên khoảng tin cậy mô tả độ phân tán giữa broadcast trong **một seed**. [Code sinh](../diagnose_phoenix.py) · [Code probe](../diagnostics.py) · [Code chấm](../score_diagnostics.py).

## Chẩn đoán encoder C1 trên 24 clip

| Encoder | MSE rot6d thân | MSE rot6d trái | MSE rot6d phải | MPJPE đầu ngón trái, mm | MPJPE đầu ngón phải, mm | Effective rank |
|---|---:|---:|---:|---:|---:|---:|
| Khởi tạo ngẫu nhiên, đông cứng | 0,00520 | 0,00325 | 0,00283 | 1,300 | 1,329 | 15,64 |
| Teacher 4k đang dùng | 0,01946 | 0,01900 | 0,01786 | 3,657 | 3,863 | 19,92 |
| Teacher 80k | 0,34594 | 0,53938 | 0,55520 | 22,008 | 24,378 | 92,59 |

Với readout tuyến tính này, teacher 4k cho sai số đầu ngón khoảng 2,8–2,9 lần encoder khởi tạo. Teacher 80k phân bố phương sai trên nhiều chiều hơn nhưng cho đầu ra tuyến tính kém hơn rõ. Encoder residual khởi tạo có thể giữ lại tín hiệu rotation gần đầu vào, và JEPA có thể sắp xếp lại hoặc làm thông tin pose khó đọc tuyến tính. Kết quả này ủng hộ dùng probe pose để sàng lọc checkpoint C1 bên cạnh JEPA loss. Chưa có codec/flow cùng ngân sách cho ba encoder để xếp hạng đầu ra text-to-pose. [Probe JSON](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/encoder_probes.json) · [Kết quả full train](PHOENIX_SEED17_RESULTS.md).

## Kết quả ghép cặp trên 519 clip

DTW-JPE/PA trong bảng là cost tích lũy. Cột JPE tay/bước chia cost theo độ dài đường căn riêng của từng tay. MPJPE cổ tay đo vị trí tương đối pelvis. MPJPE đầu ngón đo offset tương đối cổ tay trong cùng hệ trục của pose, nên vẫn bao gồm sai hướng. Hai phép đo này dùng chung đường DTW của thân cho cả hai tay và tất cả vùng. Đây là chỉ số timing/hình học ở output, khác MPJPE trong hệ trục cổ tay của probe C1. Speed và Accel là trung bình low-pass wrist-relative prediction chia reference, cùng cadence 20 fps.

| Nhánh | JPE thân ↓ | JPE tay ↓ | PA thân ↓ | PA thân UA ↓ | PA tay ↓ | JPE tay/bước (mm) ↓ | Cổ tay (mm) ↓ | Đầu ngón (mm) ↓ | Speed tay / GT | Accel tay / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Codec C2, latent thật | 0,489 | 0,813 | 0,514 | 0,374 | 0,142 | 9,653 | 5,707 | 13,024 | 0,990 | 0,982 |
| Codec C3, latent thật | 0,481 | 0,796 | 0,504 | 0,368 | 0,140 | 9,434 | 5,501 | 12,725 | 0,990 | 0,982 |
| C4 26k, duration dự đoán | 4,690 | 6,034 | 5,327 | 4,153 | 1,156 | 57,103 | 126,375 | 106,920 | 0,982 | 0,958 |
| C4 26k, duration thật | 4,581 | 5,964 | 5,210 | 4,063 | 1,142 | 58,403 | 130,907 | 108,144 | 0,977 | 0,953 |
| C4 26k, duration thật, decoder C2 | 4,577 | 5,962 | 5,211 | 4,064 | 1,141 | 58,400 | 131,023 | 108,141 | 0,975 | 0,951 |
| C4 26k, duration thật, caption tráo | 5,062 | 6,685 | 5,796 | 4,556 | 1,252 | 65,777 | 149,767 | 120,436 | 0,980 | 0,955 |
| C4 100k, duration thật | 4,346 | 5,696 | 4,895 | 3,835 | 1,120 | 55,982 | 122,618 | 103,102 | 0,940 | 0,911 |

Bảng dưới lấy nhánh A trừ B, dùng khoảng percentile 95% với 4.000 bootstrap theo **315 broadcast**. Độ dài trong phép tráo caption khớp với chênh lệch tuyệt đối trung bình 0,177 frame, median 0, tối đa 20 frame. CI mô tả biến thiên clip/broadcast của một lần train và một noise draw mỗi clip. Đây là chẩn đoán dev trên mẫu đã dùng chọn checkpoint, nên không thay kết quả test.

| A − B | Δ JPE tay [CI 95%] | Δ PA tay [CI 95%] | Δ JPE tay mỗi bước, mm [CI 95%] |
|---|---:|---:|---:|
| C4 26k − codec C3, cùng độ dài thật | 5,1686 [4,9718 đến 5,3720] | 1,0022 [0,9641 đến 1,0408] | 48,9690 [48,0522 đến 49,8899] |
| Duration dự đoán − duration thật, C4 26k | 0,0703 [0,0141 đến 0,1271] | 0,0140 [0,0030 đến 0,0249] | -1,2996 [-1,8319 đến -0,7641] |
| Caption tráo − caption đúng, C4 26k | 0,7206 [0,6339 đến 0,8134] | 0,1096 [0,0965 đến 0,1228] | 7,3749 [6,2246 đến 8,5493] |
| C4 100k − C4 26k, cùng độ dài thật | -0,2681 [-0,3371 đến -0,2048] | -0,0215 [-0,0324 đến -0,0108] | -2,4207 [-3,2617 đến -1,6243] |
| Decoder C3 − decoder C2, latent thật | -0,0171 [-0,0196 đến -0,0145] | -0,0027 [-0,0029 đến -0,0025] | -0,2192 [-0,2495 đến -0,1875] |
| Decoder C3 − decoder C2, cùng latent sinh | 0,0018 [-0,0014 đến 0,0051] | 0,0010 [0,0008 đến 0,0013] | 0,0029 [-0,1058 đến 0,1145] |

[Kết quả JSON, gồm CI cổ tay/đầu ngón và số theo nhánh](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/diagnostic_metrics.json) · [Log sinh 519 clip × 7](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/generate.log) · [Log chấm](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/diagnostics_dev/scoring.log).

### Duration có sai lệch theo nhóm độ dài

MAE tổng của duration dự đoán là 12,38 frame, khoảng 0,62 giây. Baseline luôn dự đoán median train 87 frame cho MAE 28,36. Sai lệch signed tổng chỉ +1,13 frame vì nhóm ngắn bị kéo dài và nhóm dài bị rút ngắn.

| Khoảng reference @20 fps | Clip | MAE frame ↓ | Pred − ref, frame |
|---|---:|---:|---:|
| 0-63 | 151 | 12,48 | 10,13 |
| 64-95 | 186 | 9,96 | 0,87 |
| 96-127 | 119 | 12,08 | -3,08 |
| 128+ | 63 | 19,83 | -11,73 |

Cho flow độ dài thật giảm DTW-JPE tay tích lũy 0,070 điểm, nhưng lỗi tay trên mỗi bước tăng khoảng 1,30 mm và MPJPE cổ tay tăng khoảng 4,53 mm. Mô hình độ dài đáng cải thiện ở hai đuôi phân phối, còn lợi ích nhỏ theo cost tích lũy và đổi dấu khi chuẩn hóa theo bước cho thấy thay duration đơn lẻ khó xử lý khoảng cách lớn từ codec sang sinh.

## Kiểm chứng theo SOKE 25 fps với độ dài tự dự đoán

Chấm hai checkpoint C4 trên toàn bộ **519 clip dev**, giữ cùng text encoder, duration head, decoder C3, Heun 25 bước, CFG 1,0 và noise theo clip. Hai archive khớp ID và **số frame dự đoán giống nhau trên từng clip** sau nội suy 25 fps. Reference là pose gốc SOKE, gồm jaw/expression và quy tắc chiều dài của release.

| C4 checkpoint | JPE thân ↓ | JPE tay ↓ | PA thân ↓ | PA thân UA ↓ | PA tay ↓ | Thời gian sinh và chấm |
|---|---:|---:|---:|---:|---:|---:|
| 26k, chọn theo MSE latent | 5,822 | 7,510 | 6,636 | 5,155 | 1,444 | 276,1 giây |
| 100k, cuối lịch | 5,553 | 7,204 | 6,264 | 4,888 | 1,422 | 270,0 giây |

So với 26k, 100k giảm **0,306 điểm JPE tay (4,08%)**, **0,269 điểm JPE thân (4,63%)** và **0,022 điểm PA tay (1,52%)**. Lợi thế hình học vẫn xuất hiện khi dùng duration tự dự đoán. Các số này là trung bình trên dev. Khoảng tin cậy ghép cặp phía trên thuộc phép đo 20 fps với độ dài thật. Tỷ lệ tốc độ và gia tốc tay của 100k giảm trong phép đo 20 fps, nên cần xét động học và nội dung khi quyết định chọn checkpoint. Bảng test seed 17 đã lưu dùng C4 26k. [SOKE dev 26k](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_full_c4_best/metrics.json) · [SOKE dev 100k](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_full_c4_latest/metrics.json).

## Khoanh vùng lỗi và thứ tự sửa

1. **Ưu tiên latent flow và cách chọn checkpoint.** Khi cùng độ dài thật và cùng decoder, JPE tay tăng từ 0,796 ở tái dựng codec lên 5,964 ở pose sinh. Cổ tay tăng từ 5,50 lên 130,91 mm, đầu ngón wrist-relative tăng từ 12,73 lên 108,14 mm. Khoảng cách xuất hiện khi đổi latent thật thành latent từ flow. Nó gồm cả sai khác phân phối latent và độ nhạy decoder trên latent sinh. Caption tráo làm JPE tay tăng 0,721 điểm dù giữ noise/length, trong khi tỷ lệ tốc độ gần như giữ nguyên. Điều kiện text ảnh hưởng đến match hình học, nhưng chưa có bằng chứng về đúng ngữ nghĩa ký hiệu. Nên đánh giá checkpoint bằng rollouts dev có JPE theo bước, wrist/fingertip, dynamics và caption control, thêm scorer ngữ nghĩa khi có checkpoint phù hợp.
2. **Ưu tiên 100k nếu tiêu chí chọn là hình học dev.** 100k có JPE và PA thấp hơn trên cả hai giao thức dev đã kiểm. Ở 20 fps với độ dài thật, speed/accel tay xuống 0,940/0,911 so với 0,977/0,953 ở 26k. Một phần lợi ích DTW có thể liên quan đến chuyển động giảm biên độ. Lần train tiếp có thể dùng `method.stages.c4.snapshot_steps` để lưu nhiều mốc và chọn trên geometry/dynamics dev cùng protocol. Dùng `evaluate-soke --flow-checkpoint` để chấm snapshot và `generate --flow-checkpoint` để xem pose sinh.
3. **Thử kiểm soát bảo toàn pose ở C1.** Probe đặt encoder ngẫu nhiên trước teacher 4k và 80k về cả hai tay. Đây là lý do để chọn teacher bằng một probe pose cố định cùng JEPA loss và đưa random/short-C1 vào đối chứng cùng codec/flow. Các lựa chọn như giữ thông tin rotation trong một nhánh residual hoặc thêm mục tiêu tái dựng cục bộ cần đánh giá bằng ablation mới. Probe hiện tại chưa cho phép thay C1 mặc định.
4. **Giảm ưu tiên C3 clean refinement và duration trước mắt.** Đổi decoder C2→C3 giảm JPE tay tái dựng 0,017, còn trên chính latent sinh JPE tay chênh +0,002 với CI chứa 0. PA tay trên latent sinh tăng rất nhẹ khoảng 0,001. Khi chạy đối chứng tiết kiệm ngân sách, cấu hình `method.stages.c3.steps=0` đã có sẵn. Nếu chẩn đoán tiếp cho thấy latent sinh lệch lớn khỏi latent thật, có thể sau đó thử huấn luyện decoder với nhiễu hoặc perturbation lấy từ flow trên dev. Với duration, theo dõi thêm bias theo nhóm thay vì chỉ MAE tổng.

Đã thêm khả năng giữ snapshot theo các step chỉ định trong trainer và nạp flow cùng run qua CLI. Điều này cho phép kiểm chứng ứng viên theo metric downstream trên dev trước khi chốt cho test. Phân tích trên vẫn giữ kiến trúc, trọng số và cấu hình mặc định của lượt train gốc.

## Tái lập và chấm SOKE

Từ root repo với snapshot train đầy đủ và môi trường có PyTorch/CUDA, SMPL-X cùng mBART:

```bash
run=outputs/multimask_jepa_rae_phoenix_full_seed17
python -m methods.multimask_jepa_rae.diagnose_phoenix \
  --run "$run" --output "$run/diagnostics_dev_replay"
python -m methods.multimask_jepa_rae.score_diagnostics \
  --output "$run/diagnostics_dev_replay"

python -m methods.multimask_jepa_rae evaluate-soke \
  --checkpoint "$run/model.pt" --split val --output outputs/soke_phoenix_seed17_val
```

`evaluate-soke` dùng loader reference gốc, quy tắc độ dài 40–400 theo bội số 4 và SMPL-X FK theo tài sản SOKE. Đầu ra gồm DTW-JPE, DTW-PA-JPE thân/tay và cột PA thân fit trên thân trên. PHOENIX có cadence gốc 25 fps. Prediction hiện tại từ 20 fps được nội suy bằng SLERP rồi chuẩn hóa theo stats SOKE. Archive prediction có hash gắn với ID. CLI chấm toàn bộ test và ghi audit cùng metadata split, checkpoint, length, bước Heun và asset. [CLI](../__main__.py) · [Adapter](../soke_eval.py) · [Nguồn paper](https://arxiv.org/html/2411.17799v3#S4.SS1).

Smoke trên hai clip dev cho sai khác tuyệt đối tối đa **1,2 × 10⁻⁷** so với evaluator cũ, với cùng predictions và reference. Đã kiểm tra `score-soke-bt` trên fixture chép reference theo ID đảo thứ tự, cho BLEU-4 **100** trong dung sai dấu phẩy động. Fixture chỉ xác minh tính BLEU, khóa ID và hash của prediction; nó không đo độ bám nghĩa của pose. Checkpoint pose-to-text của paper SOKE chưa được xác minh. Khi có đúng scorer, dùng archive prediction và schema trong [giao thức SOKE](SOKE_EVALUATION_PROTOCOL.md#5-đường-chấm-chuẩn-trong-repo). [Artifact smoke](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_smoke/metrics.json) · [BLEU fixture](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_smoke/back_translation.json).
