# 5. Kế hoạch thực nghiệm, kiểm chứng và tái tạo

## Thứ tự để ra quyết định

**RQ1.** Sai lệch tay xuất hiện từ đâu? Bằng chứng hiện tại khoanh vùng S1→S2. Kiểm định bằng ablation trên cùng init, cùng sampler. **RQ2.** Thống kê có dấu sau FK có sửa lệch tay mà vẫn giữ hình học, độ rõ ngón và đúng nội dung? **RQ3.** Độ thay đổi theo câu có thể cải thiện thật ở How2Sign dù các bản cùng câu có thể khác nhau?

### Thí nghiệm chính

Giữ [protocol của repo](../../../../docs/experiment_protocol.md). Bảng pilot chỉ seed 0. Full val dùng predicted duration, 1 draw cố định cho từng seed. Đo thêm 3 draw trên subset xác định trước để kiểm tra độ nhạy mà không dùng best-of-K. Không fit calibrator, chốt threshold, so learning rate hay chọn seed bằng test.

| Thứ tự | Cặp so sánh cùng budget | Kết quả có thể bác bỏ giả thuyết |
|---|---|---|
| G0 | Parity S1, codec, stats và λ=0. So input-packing batch 1/16/32 và noise đã pad với noise theo true valid length. Theo dõi clip ngắn và đầu/cuối chuỗi | Nếu đổi batch thay đổi mạnh score hoặc length, xử lý trước. Chênh max từng kênh đã thấy trong controls, phải báo cả RMS theo clip |
| G1 | How2Sign từ cùng S1, 4 arm 2×2 bật/tắt envelope và repulsion. Giữ dynamics. Cùng GP, cùng dữ liệu, optimizer và thứ tự batch. Thêm arm bỏ dynamics nếu cả bốn đều lệch | Nếu không tái lập sai lệch, kiểm tra nhánh warm start S2 thực tế và frame weighting. Không gán nguyên nhân cho từng loss dựa trên so checkpoint |
| G2 | Từ cùng S1 và cùng sampler theo cặp. A = S2 chuẩn. B = L/R riêng, giữ cost liên tay chuẩn. C = kernel log tổng + phía, bỏ đồng hướng. D = kernel đủ. Mọi arm cùng số rollout | Nếu B ngang D về mặt hình học, phân bổ, gần nhau và đánh giá độc lập, ưu tiên B, rút claim matrix |
| G3 | CSL trước, rồi PHOENIX. D vs D + contrast theo cặp cùng noise vs noise độc lập vs tráo hiệu target. Dữ liệu, số lần forward giữ bằng nhau | Nếu gain đến từ noise coupling hoặc đổi sampler, không nhận là semantic improvement |
| G4 | D vs thêm hướng thế giới, so với normal-only. Ablate distill IK có/không giữ world rotation và đối chứng naive. Thử reader riêng cho How2Sign nếu qua kiểm tra độc lập | Không qua khi cải thiện nhờ chậm, tăng rung hoặc đẩy mọi người về cùng vai trò. Không cộng tất cả module một lượt |
| G5 | Cấu hình sống sót, baseline mạnh nhất cùng nguồn. 3 seed 0,17,42 rồi 5 seed thêm 73,101. So tiếp với S2 frozen, A4/P5 và CAF nếu có thể tái chấm | Chỉ chốt sau khi công bố chi phí, negative controls, bootstrap và đánh giá người ký |

**Chạy tiết kiệm.** Pilot 600 update, val tối đa mỗi 150 update, chấm chính checkpoint cuối. Dừng sớm vì NaN/OOM hoặc hơn 95% clip cùng chiều nhanh trong hai lần đánh giá liên tiếp **và** Body, Hand, vận động đều kém mốc step 0. Báo mọi trường hợp dừng. Run xác nhận 1.200 update, tối đa hai mức role weight cho mỗi variant, baseline cùng số lần search LR. Chi phí đo lại sau 100 step, log peak memory, giờ GPU, throughput và mọi process đồng thời. Không suy throughput từ số NFE. Một GPU chạy lần lượt, ưu tiên G1 và D trên How2Sign vì rủi ro lớn nhất.

### Chọn checkpoint và các ngưỡng thăm dò

Những ngưỡng sau là quyết định thiết kế cho thí nghiệm tương lai. Chúng không phải chuẩn ngôn ngữ đã xác nhận. Báo cả bảng gốc và calibration. Không dùng một weighted sum để che cột xấu.

1. **Phân bổ.** Tại scale σ=2, yêu cầu giảm ít nhất một nửa khoảng cách tỉ lệ L nhanh hơn R so với GT của chính corpus khi so với baseline cùng init. Nếu baseline lệch ít hơn 5 điểm %, không làm tệ quá 2 điểm. Mean và phân vị 10/50/90 của năng lượng trái, độ tương quan hai bên và số lần đổi phía trên cửa sổ đều cần báo. Đo cả đoạn GT một tay thấp và vùng hai tay gần nhau. Không đặt quota ép L và R cân bằng 50/50.
2. **Thật sự vận động.** Báo tốc độ, biên độ, HF, jerk theo bên, độ cao trên cổ, gần mũi, tỉ lệ cách <10/15/20 cm. Trước confirm, từng bên phải gần GT hơn hoặc trong dải 0,85–1,15 lần về tốc độ và RMS, không hy sinh đầu ngón. Không dùng gain MSE của ma trận thay cho kết quả motion. Kiểm tra hold, sign lặp và collapse sang một phía khác.
3. **Geometry.** Pilot yêu cầu Δ Body và Δ Hand tương đối đều không xấu hơn 1% so với matched baseline và ít nhất một cột cải thiện ≥1%, báo cả hai tay riêng. Nếu chỉ role tốt hơn, ghi nhận là nghiên cứu realism và dừng claim SOTA. Với confirm, cần cải thiện đồng thời hai cột so baseline, CI theo seed và cụm không chứa 0. Báo wrist/face, PA riêng và world R. Nếu cần chọn giữa hai model qua gate, ưu tiên mean log-ratio Body và Hand thấp hơn trên val, dùng checkpoint cuối nếu hòa.
4. **Ngữ nghĩa.** Full val có SiCLIP release để đối chiếu lịch sử, không dùng riêng cho selection vì [mask](../../sign_binding/proposal12_sign_binding/01_evaluator.md). Đo theo trục, permutation và caption tương đương. Đánh giá trên scorer chưa train cùng candidate và đối chứng caption tráo, đúng length, noise mới. Muốn chứng minh tăng phụ thuộc nội dung cần giảm lỗi với đúng câu, tăng khoảng cách đúng–sai và cải thiện hiểu đúng, không chỉ làm output khác nhiều hơn. Đặc biệt so với chỉ duration, GT và GT bị trễ ngón.
5. **Đánh giá người ký.** Tối thiểu pilot 30 câu/corpus để ước lượng power, không tính pilot là confirm. Cùng avatar, fps, góc quan sát, ẩn tên method, random thứ tự, có GT fit và distractor. Người sử dụng ngôn ngữ tương ứng mô tả lại khi chưa thấy câu, rồi đánh giá locus, ngón, hướng, phối hợp, biểu cảm, nhịp, câu số và phủ định. Cho phép nhiều cách dịch và “không rõ”. Đồng thiết kế, thù lao, consent và phê duyệt thích hợp trước triển khai. Báo agreement và mô hình mixed effects theo item/rater. Chưa có đánh giá người tham gia.
6. **Final.** Freeze config và commit sạch, kiểm tra đúng corpus và ID, version scorer, time resampling, stats, joint mapping, split, NFE và dữ liệu ngoài. Tách bảng release và kiểm định độc lập. Mọi test theo log và quyết định riêng. Nếu chỉ dùng số SEEL công bố, nêu rõ chưa paired trực tiếp. Không so test paper với val của mình.

## Tái lập phần đã chạy

Môi trường local, repo SLP `cf751e51343f9fc51c92768f2619fcc46f10ccd2` cộng code Sign Binding trong workspace chưa commit. [validation.json](../../sign_binding/validation.json) chứa SHA-256 các checkpoint. Các file trung gian, csv và video ở [audit13](../../../../outputs/motion_alignment/bind/audit13/). Phải có SOKE đã pack, SMPL-X assets local của repo, Qwen, codec, S1, S2, ba checkpoint Bind, cache train, prediction validation CSL và archive A4/P5/BiDiFlow của Proposal 12. Không cần download teacher. Không tải dữ liệu riêng lên API. Dữ liệu và mô hình giữ theo điều khoản chủ sở hữu. Video chỉ để kiểm tra nội bộ, không dùng như bản dịch đã xác nhận.

**Lệnh chạy lại từ gốc repo**. Các lệnh ghi lại kết quả proposal13. Chỉ dùng nếu muốn tái tạo bằng đúng bộ file hiện có. Không dọn output cũ nếu chưa lưu bản sao. `gallery.py` tiếp tục từ manifest nếu đã render.

~~~bash
set -euo pipefail
d=methods/motion_alignment/bimanual_transport/proposal13
export PYTHONPATH=.:src:methods/motion_alignment/sign_binding/proposal12_sign_binding
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
python "$d/prepare.py"
python "$d/diagnose.py" csl phoenix how2sign
python "$d/gallery.py"
python "$d/sheet.py" csl phoenix how2sign
python "$d/viewer.py"
python "$d/intervene.py"
python "$d/stages.py"
python "$d/roles.py"
python "$d/sensitivity.py"
python "$d/pair_loss.py"
python "$d/replicas.py"
python "$d/transport.py" how2sign phoenix csl
python "$d/smooth.py"
python "$d/charts.py"
python "$d/summary.py"
ruff check "$d"/*.py
~~~

**Không có lệnh train end-to-end mới**. [pair_loss.py](pair_loss.py) là module PyTorch có thể import, chưa nối trainer. Khi implement, tạo method con tách biệt và driver dưới `configs/experiments/motion_alignment`, dùng `slp.evaluation` cho bảng chính, thêm test vào `tests/motion_alignment`, đăng ký aggregate theo protocol. Đừng gọi lại launcher S2 cũ với cùng tên output.

## Đọc số liệu máy

- `{ds}.json` ghi [mean, CI low, CI high] trừ nhóm độ dài và ID video. `*_mass` là phần tích lũy. `Lstep`, `Rstep` và `body_step` là cm/bước trên đường riêng. `Lbody_clock` và `Rbody_clock` dùng đường Body. `palm_deg` trong code là world rotation của khớp wrist, không phải chỉ normal. `w_amp` là biên độ wrist, `c_amp` là trung bình RMS của 5 tip trong hệ wrist, `p/g` là prediction/GT. CSV giữ index theo loader.
- `{ds}_roles.json` phân tích toàn bộ, `sensitivity.json` kiểm tra độ bền. `stages.json` ghi [mean, median] của nhóm 192. `{ds}_controls.json` gồm ID, negative, baseline, thay đổi caption/draw/T/CFG. `{ds}_pilot.json` là fit Ridge full val và kết quả intervention 192. `smooth.json` là phần còn lại của ASL. `replicas.json` và `smoke.json` đối chứng descriptor và unit check.
- Paired bootstrap 4.000 lần seed 42 theo text CSL (797), broadcast proxy PHOENIX (315) và VIDEO_ID ASL (115) cho full val. CI thăm dò theo clip, không gộp ngẫu nhiên huấn luyện, không đủ cho khẳng định SOTA. Khi confirm dùng 10.000 bootstrap trên seed và nguồn, cùng negative và draw, Holm cho primary, kiểm tra leave-one-source-out khi ít cụm.
- Đã kiểm tra 9 output cũ trên cùng batch generation và đối chiếu full Body/Hand ở sai số <10⁻⁴. So recurrence DTW với code chung trên hai clip đầu mỗi tập. Đã kiểm tra đếm frame MP4 qua ffprobe và mở thử trang local bằng Chromium. Dữ liệu động tác gốc/GT không được cung cấp cho generator.

Báo cáo do Codex hỗ trợ đọc literature, tạo code, phân tích và soạn. Vòng phản biện là nội bộ một mô hình, chưa được tái lập bởi nhóm độc lập. Không coi chẩn đoán hình học là thẩm định ngôn ngữ.
