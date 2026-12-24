# 06 · Tái lập audit ngày 22/12/2026

Chạy từ gốc SLP. Đã chạy 11 unit test CAF thành công, có hai cảnh báo deprecation SWIG trong báo cáo pytest. Ruff đạt cho 10 script. Đã giải mã lại toàn bộ 11 MP4 bằng FFmpeg và tái tạo đúng từng byte của report.log từ CSV đã lưu. Đây là bộ script nghiên cứu, không sửa phương pháp, evaluator chính hay bảng results. Các phép thử có sử dụng GT được tách khỏi free inference. Chưa chạy frozen test. Cần quyền sử dụng các dữ liệu và mô hình sẵn trong workspace, CUDA cho hai script sinh, RAM cho bundle tạm và FFmpeg có libx264.

## Dữ liệu và truy vết

- [Commit, môi trường, SHA-256, kiểm tra số, video](evidence/verify.log). Mã CAF tại f172f1a2b7dd83f2b6d4f5506b6ef8389216b1fe. Workspace có sẵn tệp chưa track, gồm các nghiên cứu nội bộ được dẫn trong review. Không xem đây là cây sạch để công bố. Các checkpoint V23 dùng chung V20 CA-GET và Qwen tại third_party/MaDiS/deps/Qwen3-0.6B-Base-en-zh-de. Cần cả train cache V20 cho mô hình tuyến tính. Hash xác nhận đúng tệp cục bộ, không khôi phục toàn bộ lịch sử tối ưu.
- [Loader](../../src/slp/data/sign_smplx.py) và cấu hình [PHOENIX](../../configs/data/phoenix_smplx.yaml), [CSL](../../configs/data/csl_smplx.yaml), [How2Sign](../../configs/data/how2sign_smplx_soke.yaml). Chỉ gọi load_sign_smplx_split cho val. How2Sign dùng danh sách loại fitting lỗi và chỉ số floor khi lấy mẫu xuống 24 fps. Hai tập kia dùng 25 fps để render. T sau crop giữa theo bội 4 hoặc resample ngoài [40,400]. Phép đo thiếu độ dài so với T đã tiền xử lý, chưa kiểm tra video thô.
- [Số lịch sử](evidence/history.csv) lấy từ JSON trong outputs/chereme_anchor_flow/v2*/stage4. [Số mới](evidence/report.log), [probe văn bản](evidence/probe.log), [cặp CSL](evidence/repeat.log), [unit test CAF](evidence/tests.log). Các CSV theo ID nằm tại [outputs/caf_audit14/probes](../../outputs/caf_audit14/probes/). Video và manifest nằm ở [thư mục gallery](../../outputs/caf_audit14/). outputs không được git theo dõi. Không có checkpoint hoặc pose GT trong bộ tài liệu.
- Quá trình nghiên cứu dùng hỗ trợ AI cho truy vấn tài liệu, đọc mã, chạy thí nghiệm và soạn thảo. Không gửi pose, text corpus, checkpoint hoặc PDF nội bộ lên dịch vụ tìm kiếm. Không có phản biện viên độc lập hay người ký tham gia audit.

## Lệnh

Chọn thư mục mới để giữ nguyên kết quả trước. Khi chạy lần này, script phân tích dùng thư mục tạm trên /dev/shm, CSV và video cuối lưu dưới outputs. Quy trình dưới ghi mọi tệp tái lập vào một thư mục riêng.

~~~bash
set -euo pipefail
export PYTHONPATH=.:src OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
a=docs/proposal14_caf/audit
out=$(mktemp -d outputs/caf14_replay.XXXXXX)
mkdir -p "$out/probes" "$out/evidence"
p="$out/probes"

python "$a/infer.py" "$p" csl phoenix how2sign
python "$a/stage2.py" "$p"
for c in phoenix csl how2sign; do
  python "$a/probes.py" "$p" "$c"
  python "$a/interaction.py" "$p" "$c"
  python "$a/elevated.py" "$p" "$c"
done
python "$a/text_probe.py" "$p" > "$out/evidence/probe.log"
python "$a/repeat.py" "$p" > "$out/evidence/repeat.log"
python "$a/report.py" "$p" > "$out/evidence/report.log"
python "$a/gallery.py" "$p" "$out/videos"
CUDA_VISIBLE_DEVICES='' python "$a/verify.py" "$p" "$out/videos" "$out/evidence" > "$out/evidence/verify.log"
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/chereme_anchor_flow
ruff check "$a"
~~~

Có thể tính lại bảng và khoảng tin cậy mà không cần chạy lại GPU bằng lệnh sau, nếu còn CSV và metadata val.

~~~bash
PYTHONPATH=.:src python docs/proposal14_caf/audit/report.py outputs/caf_audit14/probes
~~~

## Cách đọc bằng chứng

| Script | Đầu ra và kiểm tra |
|---|---|
| [infer.py](audit/infer.py) | Tạo bundle bằng cmd_pack_bundle. Batch 32, autocast BF16, giới hạn allocator PyTorch 20% GPU, round và clamp như eval-val. free là toàn tập. Sau đó mới đọc GT mẫu con. matched là suy luận lại batch con, oracle cấp T, swap tráo câu giữ P của free, codec là GT qua AE. |
| [stage2.py](audit/stage2.py) | So S2b cùng độ dài, ID và seed với matched. Không báo S2b này như baseline duration tự do. |
| [probes.py](audit/probes.py) | FK thưa FP32. DTW body trên 12 khớp trừ pelvis, hand trên 21 điểm trừ wrist từng tay, lấy trung bình L/R. Kiểm tra path và cost với code dùng chung. cut, fast, shrink là đối chứng phá hỏng trên matched. |
| [interaction.py](audit/interaction.py), [elevated.py](audit/elevated.py) | Phân rã lỗi đầu ngón, cửa sổ gần, thời điểm, loại vùng thấp và khuyết tay. Giá trị inf trong CSV biểu thị không có cửa sổ hợp lệ, không thay bằng 0. |
| [report.py](audit/report.py) | Trong từng block, dòng mode lần lượt là P, Body, Hand, cm/bước Body, cm/bước Hand, wrist cm, SO(3) độ, tip cm, rel cm, RMS wrist, RMS hình ngón và [GT+, sinh+, TP]. Dòng CI là mode, chỉ số, N, Δ, cận dưới, cận trên. subset là các dòng free cùng ID với matched. |
| [verify.py](audit/verify.py) | Tính SOKE cả hai kiểu chuẩn hóa bằng evaluator chuẩn trên #189, #339, #1347 và xác minh độ lệch trung bình toàn tập với JSON. Kiểm tra số frame MP4 bằng ffprobe. [gallery.py](audit/gallery.py) còn đối chiếu d₃ từ FK mesh với phép đo thưa trong 0,01 cm. |

## Những giới hạn ảnh hưởng kết luận

1. Chênh lệch Body/Hand giữa lượt mới và JSON từ 0,000033 tới 0,000445. Không khẳng định trùng bit. Ở 150 ID lấy lại theo batch con, P thay đổi trên 5/3/7 clip theo thứ tự PHOENIX/CSL/How2Sign. Không quy nguyên nhân cho BF16 khi chưa kiểm tra FP32, padding và phần thập phân trước round. So swap với subset cùng P đã kiểm tra bằng assert. Vẫn còn nhiễu do thay batch. Nên tái chạy đối chứng đúng chữ cùng batch và ép cùng P trước khi công bố.
2. Căn theo thân vẫn ưu ái vị trí cổ tay vì body chứa wrist. Đường dùng chung phạt lệch pha ngón, còn căn riêng dễ che lỗi này. So sánh thêm căn không có wrist, timeline gốc, pha chuẩn hóa và gán sự kiện một-một khi xác nhận. Không gộp hand_step và hand_shared làm cùng một đại lượng.
3. Mẫu cách đều phụ thuộc thứ tự dataset. Bootstrap theo text không xử lý hết tương quan người ký hoặc video. Kết quả một checkpoint chỉ là bằng chứng thăm dò. Cần tách nhóm câu lặp, chạy nhiều seed, và xác minh độ nhạy trên nguồn dữ liệu độc lập.
4. Chưa có chấm ngôn ngữ, mô hình tiếp xúc bề mặt, sai số xuyên tay hoặc so với RGB gốc. Hình học của SMPL-X đơn góc, đặc biệt chiều sâu, đầu ngón và mặt, có sai số. Không dùng ngưỡng 15 cm làm nhãn contact hoặc tiêu chí tối ưu duy nhất.
