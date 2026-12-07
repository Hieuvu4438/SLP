# Giao thức SOKE và job PHOENIX v2 seed 17

## Job PHOENIX đang chạy

Job `mmv2-phx17-soke` bắt đầu ngày 07/12/2026 lúc 21:00 giờ Việt Nam. Một worker chạy audit → A → B → C → D rồi chấm test cho những checkpoint đã khóa trên dev. Seed 17 là seed duy nhất. P0 có J-only, R-only, C0_event, C4, C7 và C5. Các tổ hợp P1/P2 thuộc lượt mở rộng dựa trên bảng P0. Nếu chỉ J-only qua cổng sàng lọc, job vẫn hoàn tất J-only ở các rung còn lại. Báo cáo test của các checkpoint D thuộc phân tích mô tả một seed và không dùng để chọn winner. [Config](../v2/phoenix_seed17_soke.yaml) · [Worker log](../../../outputs/multimask_v2_phoenix_seed17_soke_p0/job.log) · [Lệnh khởi chạy và resume](../../../outputs/multimask_v2_phoenix_seed17_soke_p0/run.sh)

Chạy BF16, batch hiệu dụng 32, microbatch tối đa 24, bucket theo độ dài, token budget 115.200, FK chunk 1.024 và AdamW fused trên CUDA. So với microbatch 8 trong lượt đo ngắn, microbatch 24 giảm thời gian **0,537 → 0,477 giây/update SSL** và **0,959 → 0,809 giây/update CODEC**. Hai phép đo dùng cùng effective batch và cùng tập draw. Giá trị là timing ngắn trong điều kiện GPU dùng chung. Checkpoint SSL đầu tiên tại update 1, sau đó ghi mỗi 1.000 update trong lịch production. Job chạy từ snapshot có checksum và dùng khoá file chống chạy trùng. [Timing](../../../outputs/multimask_v2_validation/phoenix_launch_profile/bench.log)

## Cohort và bảng geometry

| Dataset | Train | Dev | Test |
|---|---:|---:|---:|
| PHOENIX-2014T | 7.092 | 519 | 642 |
| CSL-Daily | 18.399 | 1.077 | 1.176 |
| How2Sign | 30.684 | 1.717 | 2.308 |

V2 khóa order và ID theo annotation release. How2Sign áp blacklist của SOKE và điều kiện đoạn dưới 30 giây ở cả ba split. Frame selection dùng SOKE. CSL cần truyền cadence với `--csl-fps`; 30 fps là nhịp quay của corpus gốc. Kiểm metadata test và index train/dev đã thực hiện trên dữ liệu cục bộ. PHOENIX là job training duy nhất trong lượt này. [SOKE loader](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/data/humanml/dataset_t2m.py#L56-L71) · [V2 cohort](../v2/data.py) · [Xác minh cohort](../../../outputs/multimask_v2_validation/soke_bundle_fixture/verification.json)

Mỗi checkpoint D có kết quả dev đầy đủ. Sau khi khóa, đường `test` kiểm SHA của recipe, manifest và checkpoint, đồng thời xác minh test IDs và pose digest không trùng train/dev. Output là `metrics.json`, `predictions_native.npz` và `soke_table1.json` theo từng corpus. Báo DTW-JPE thân/tay, DTW-PA-JPE tay, PA thân khi fit toàn skeleton và khi fit 12 điểm upper body, cùng metric theo từng clip. V2 dùng predicted duration và pose 133D với jaw/expression trung tính, reference giữ kênh mặt gốc. [Khóa và chấm test](../v2/final_test.py) · [Schema bảng](../v2/paper_eval.py)

## Phạm vi tái lập Table 1

Code release tính DTW-JPE bằng dịch gốc ngay cả ở các biến mang hậu tố `_PA`. V2 cung cấp phép tính Procrustes riêng, với hai phạm vi fit thân được ghi rõ. Convention PA thân của bản dùng để báo Table 1 còn cần đối chiếu checkpoint hoặc predictions tác giả. Paper báo B-T BLEU-4, còn tài sản public đã kiểm chưa xác minh checkpoint pose-to-text và decode settings của tác giả. Cột `soke_bt_bleu4` giữ `null` trong bảng chờ xác minh. [Table 1](https://arxiv.org/html/2411.17799v3#S4.SS1) · [Code metric SOKE](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/metrics/t2m.py#L145-L172) · [Tài sản tác giả công bố](https://github.com/2000ZRL/SOKE#models)

Archive đã lưu đủ key và SHA để chấm BLEU sau mà không train hoặc sinh lại. Từ worktree, dùng `python -m methods.multimask_jepa_rae.v2 score-bt --evaluation DIR --hypotheses HYPOTHESES.json --corpus phoenix|csl|how2sign`. JSON hypothesis gồm `predictions_sha256`, `scorer_checkpoint_sha256`, `scorer`, `decode` và map `hypotheses` từ key archive sang chuỗi. Scorer dùng đúng các nhánh word/char của code release. Mặc định CSL dùng char do reference tiếng Trung không có dấu cách tách từ, hai corpus còn lại dùng word. Tham số `--level` cho phép áp đúng mức tokenization khi có protocol scorer. Kết quả kèm provenance và chưa tự động gắn nhãn điểm B-T chính thức. [CLI](../v2/__main__.py) · [Fixture schema cho cả ba corpus](../../../outputs/multimask_v2_validation/soke_bundle_fixture/soke_table1.json)
