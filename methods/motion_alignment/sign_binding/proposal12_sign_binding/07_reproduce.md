# 7. Tái lập, nguồn gốc và từ điển số liệu

Đây là script phân tích trong hồ sơ nghiên cứu. Chưa tích hợp thành benchmark hay thay đổi evaluator chính. [Manifest](manifest.json) lưu commit, phần cứng, hash checkpoint, dự đoán và thứ tự ID. Phiên chạy dùng repo SLP f73eb44 khớp origin/main, MaDiS 071828e và SOKE 5cbc55d. Workspace có tài liệu đề xuất cũ và MotionBERT chưa track. Không dùng chúng làm dữ liệu chấm. Không cần test. [Quy định khi chuyển sang paper](../../../../docs/experiment_protocol.md) yêu cầu thêm script dưới configs/experiments và aggregate.

## Lệnh tái tạo

Chạy ở gốc repo, với GPU CUDA, Python của workspace và venv MaDiS đã cài. Cần data SOKE đã pack, SMPL-X neutral, stats, Qwen, codec và checkpoint nêu trong manifest. Cần các archive A4/Planner validation có sẵn. Lệnh dưới tạo lại **các tệp phân tích của proposal12**. Sao lưu thư mục này trước nếu cần giữ một phiên bản bất biến. Cache riêng trong `outputs/motion_alignment/proposal12_val/`, khoảng 4–5 GiB, chứa dữ liệu trung gian hạn chế phân phối. Không đưa archive vào repo công khai.

~~~bash
set -euo pipefail
export PYTHONPATH=.:src OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
d=methods/motion_alignment/sign_binding/proposal12_sign_binding
python "$d/mask_minimal.py"
python "$d/donors.py"
python "$d/generate_val.py"
python "$d/controls.py"
python "$d/geometry.py"
python "$d/binding.py"
python "$d/quality.py"
python "$d/stress.py"
python "$d/transfer.py"
python "$d/transfer2.py"
python "$d/objective.py"
python "$d/figures.py"
for probe in direction mask_audit null shuffle
do
  third_party/MaDiS/.venv/bin/python "$d/$probe.py"
done
python "$d/verify.py"
ruff check "$d"/*.py
~~~

- [generate_val.py](generate_val.py) đóng gói tạm codec + checkpoint, ghi đè bundle tạm khi đổi corpus. Draw 0, batch 32, 4 bước, CFG 1, predicted duration. Chỉ lấy `inputs` để generate. `split` giới hạn train và val.
- [controls.py](controls.py) gọi `eval_frozen.py --score-archives` cho các biến thể trên val. Tên `TEST` trong config của scorer release chỉ cấu hình checkpoint và batch, danh sách pose/câu thực chấm là manifest val. `_mean` đưa ngón về 0 chuẩn hóa, `_face` tương tự jaw và expression, `_freeze` dùng mean theo clip, `_shrink` nhân 0,7 cả 133 kênh, `_delay` trễ ngón phải 8 frame.
- [geometry.py](geometry.py) lưu 12 joint trên + 2×21 điểm tay tương đối pelvis. Dùng `slp.evaluation` cho FK và DTW. Tăng tốc cost bằng cdist double, đối chiếu frame-pair cost trong hai mẫu đầu mỗi arm/corpus. [verify.py](verify.py) so điểm mean với các file `*_s4_cfg10_val_metrics.json` đã có của BiDiFlow. Sai khác Body/Hand tối đa 1,05×10⁻⁷ và R@1 khớp. Không có phép đo All mới cho can thiệp. A4/P5 khớp ID, có thể khác config và lịch train với BiDiFlow.
- [binding.py](binding.py) dùng Gram SciPy, [transfer.py](transfer.py) dùng PyTorch kernel kiểm tra trùng đến 2×10⁻⁴ theo thang S trên cặp đầu mỗi corpus. Bootstrap bằng multinomial có thay thế 4.000 lần, seed 42. Chưa account cho nhiều seed huấn luyện, nhiều ngưỡng và phụ thuộc do nguồn lặp ở batch khác.
- [mask_minimal.py](mask_minimal.py) là phản ví dụ không cần model. Với độ dài [2,5,3], sai lệch cực đại 1,00023 cho squeeze(0), bằng 0 cho squeeze(2). Với [3,3,3] cả hai bằng 0. [direction.py](direction.py) kiểm tra với model thật và đối chiếu R@k với release. [mask_audit.py](mask_audit.py) dùng source đã import của đúng bản tin cậy trong repo và thay một dòng duy nhất trong memory. Không dùng cho code không tin cậy. [null.py](null.py) và [shuffle.py](shuffle.py) là hai phép xoay khác nhau. Một cái phá cặp, cái kia giữ cặp nhưng đổi negatives.

## Tệp số

Mỗi khoảng dạng [ước lượng, percentile 2,5%, percentile 97,5%]. Trong [phoenix.json](phoenix.json), [csl.json](csl.json), [how2sign.json](how2sign.json), `arms.*.mean` là vector theo thứ tự sau. `vs_B` là arm trừ BiDiFlow, bao gồm cả arm can thiệp. Cột prefix GT_delay so B trong trường đó không dùng để suy causal. `R1_pp_delta` đã so đúng arm gốc GT hoặc B.

| Index từ 0 | Đại lượng |
|---|---|
| 0–3 | Tỉ lệ W, O, H, R riêng |
| 4,5,6,7 | Rời, Cùng, Cùng ×0,8 ngưỡng, Cùng ×1,25 |
| 8 | Trung bình min theo frame của max lỗi chuẩn hóa |
| 9,10 | Tỉ lệ wrist trái thấp và hai đầu ngón khác tay dưới 6 cm |
| 11,12 | Căn tổng variance qua thời gian của hai wrist tương đối cổ và căn trung bình variance của 30 khoảng cách nội tại, m |
| 13,14 | WOH cùng frame chỉ trái và chỉ phải |
| 15–20 | Body, L, R, Hand, chênh đường DTW, số frame. GT tự so chỉ có index 0–14 |

`repeats.<scale>` dùng ba kênh theo thứ tự (W,O)↔H, W↔O, W trái↔W phải. [stress.json](stress.json) dùng S, mean K, mean L, mean K·L và S sau xoay H. [quality.json](quality.json) ghi lặp vector trước crop và xác suất có điều kiện sau crop. [donors.json](donors.json) là train.

[direction.json](direction.json) và [mask_audit.json](mask_audit.json) lưu R@1 theo hàng index, hàng exact text, cột index, cột exact text. `reverse_motion_maxdiff` theo hai giả thiết đổi cột, đổi hàng. [null.json](null.json) chứa tỉ lệ trúng index cũ và index sau xoay chữ. [retrieval.json](retrieval.json) và [shuffle.json](shuffle.json) cho R@1/5/10 theo %.

[transfer.json](transfer.json) có D, S và mean độ dịch chuyển giữa các mốc của 6 điểm tương đối wrist mỗi tay (cm, gồm điểm gốc). [v2_csl.json](v2_csl.json) và [v2_how2sign.json](v2_how2sign.json) thêm **ba cột ở đầu** là PIP MAE khi ghép W/O, độ lệch chuẩn góc qua thời gian rồi trung bình ngón, PIP MAE theo tiến độ tuyến tính. Sau đó lần lượt D, S và dịch chuyển. `d_align` là hướng chính. `d_null` là DTW + liên kết xoay, `d_contrast` dùng hiệu dương trừ xoay. `vs_null` so với d_null. Chỉ repurpose các oracle như probe cơ chế. Không dùng làm hàng benchmark.

## Đường kiểm tra lại kết quả cũ

- [A4 + Planner báo cáo đã có](../../../../outputs/motion_alignment/a4p5_csl_h2s_20261217/report.md), [PHOENIX](../../docs/04_phoenix_test.md).
- [Ordered Path Field](../../../../outputs/motion_alignment/ordered_v1/exact_dev.json) trên PHOENIX val đạt 4,796 / 6,487 so với Planner 4,792 / 6,689. Chênh Hand −0,202 [−0,256, −0,149]. [Ablation cũ](../../../../outputs/motion_alignment/ordered_v1/order_effect.json) cho signed risk 4,868 / 6,518, symmetric risk 4,835 / 6,488. Giữ kết quả âm này khi cân nhắc ý tưởng liên quan lag. Không quy lợi ích cho hướng trễ.
- [Báo cáo các model gần nhất](../../docs/07_unipropflow_lexipropflow_bidiflow_research.md). Khi đọc chú ý khác biệt giữa ratio từ subset vật lý và full val, số release và ý nghĩa của R@1. Đã giữ nguyên các hồ sơ trước đó.
