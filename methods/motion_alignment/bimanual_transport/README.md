# Bimanual Transport — Proposal 13

[Chẩn đoán](proposal13/README.md) · [Đặc tả](proposal13/04_method.md) · [Gates](proposal13/05_protocol.md)

Chạy từ gốc SLP. Dữ liệu train/val trong outputs/motion_alignment/bind/{corpus} từ sign_binding/cache.py, S1 đa ngữ và uni_codec_cget đóng băng ở phần codec. Dùng CUDA, môi trường hiện tại của repo. Không dùng CLI test.

~~~bash
export PYTHONPATH=.:src
python -m pytest -q tests/motion_alignment/test_bimanual_transport.py
mkdir -p outputs/motion_alignment/bimanual
bash methods/motion_alignment/bimanual_transport/run.sh how2sign role 600 0
~~~

Output folder mới dùng tên corpus_arm_steps_seed. Không ghi đè thư mục đã có. Để chạy lại sau khi train xong nhưng eval gặp lỗi, gọi python -m methods.motion_alignment.bimanual_transport.evaluate how2sign outputs/motion_alignment/bimanual/how2sign_role_600_0.

- base tiếp tục S1 với objective S2. noenv, norep, neither lần lượt bỏ envelope, repulsion hoặc cả hai.
- role thêm kernel score cho tổng, độ lệch L/R và tích chéo. pair thêm contrast đúng cặp khi cùng T. independent dùng noise riêng. Mặc định How2Sign chỉ dùng role vì bằng chứng weak caption. Các lượt đều dùng sampler cặp, cùng noise trong cặp trừ independent, hai draw độc lập, không dùng dropout và duration lấy batch riêng. Không so như thể cùng recipe với run Sign Binding cũ.
- Trainer tính FK mỗi frame trước khi gộp từng cặp như cache GT. Theo dõi 48 val clip theo chiều dài thật chỉ để debug. Chấm chính bằng predicted duration, draw 0, CFG 1, 4 bước ở checkpoint cuối. Đơn vị amp là m, speed là m/frame. left_faster và close là tỷ lệ từ 0 tới 1. Metrics dùng slp.evaluation.
- Các nhánh nâng cao trong đề xuất (teacher, IK, duration quantile) là ablation sau gate, không bật ở pilot.

[Kết quả pilot và quyết định](RESULTS.md)
