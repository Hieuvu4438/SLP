# Sign binding — kết quả validation ngày 20/12/2026

**Đã hoàn tất cả 8 lượt ở bước 600.** Hai nhánh base và bind cùng được chấm trên 3.318 clip validation thuộc ba corpus. Hai nhánh shift và self dùng lại 1.077 clip CSL-Daily. Cả tám log cuối đều ghi bước 600, không có traceback. Các giá trị metrics đều hữu hạn và khớp [bản lưu](validation.json).

**Quyết định giữ baseline.** How2Sign là tập duy nhất mà bind giảm cả Hand và All, nhưng Body tăng nhẹ. Trên CSL-Daily, self đạt sai số PIP gần như bind. Chưa có bằng chứng cho thấy ghép khác người ký đem lại lợi ích riêng. Xem [đối chiếu ba corpus](#đối-chiếu-trạng-thái-và-chênh-lệch-validation).


[Proposal và tiêu chí đã đặt](proposal12_sign_binding/06_lab_plan.md) · [Dữ liệu chạy](../../../outputs/motion_alignment/bind/csl/)

## CSL-Daily

1.077 clip, seed 0, 600 update mỗi arm, init BiDiFlow S2-v2, batch 4 × 2, hai draw train, CFG 1 và 4 bước khi sinh, checkpoint cuối. Giữ nguyên dữ liệu cũ. R@1 theo release chịu [lỗi mask đã xác minh](proposal12_sign_binding/01_evaluator.md).

| Arm | Body ↓ | Hand ↓ | All ↓ | R@1 % ↑ | ΔS đúng trừ sai ↑ | Cùng frame % ↑ | PIP MAE ° ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 5,4756 | 7,3312 | 7,3512 | 46,33 | 6,130 | 20,45 | 18,255 |
| bind | 5,4764 | 7,3511 | 7,3548 | 45,59 | 6,626 | 20,38 | 18,078 |
| shift | 5,4801 | 7,3227 | 7,3583 | 45,87 | 5,607 | 20,30 | 18,575 |
| self | 5,4740 | 7,3506 | 7,3483 | 45,22 | 6,606 | 20,60 | 18,074 |

[ΔS](../../../outputs/motion_alignment/bind/csl/pilot_binding.json) được tính trên 560 cặp có hướng như proposal. Bind trừ base +0,4963 [0,3783, 0,6157], thấp hơn ngưỡng 0,5 đã định. Bind trừ shift +1,0196 [0,8605, 1,1931]. Self cũng tăng +0,4756 so với base. Chưa chứng minh lợi ích riêng của khác người ký. Hand kém base 0,27% và R@1 thấp hơn 0,74 điểm.

[PIP](../../../outputs/motion_alignment/bind/csl/pip.json) ghép theo W/O của base trong ±6 mốc trên lưới 48 và khóa correspondence cho các arm. Góc gập PIP bốn ngón mỗi tay, toàn bộ validation. Bind giảm 0,177° [0,114, 0,240], self giảm 0,181° [0,117, 0,248]. Thay đổi nhỏ và chưa có xác nhận người ký. Giữ nghiên cứu liên kết nhưng không chọn model để test. Chạy đối chứng ngắn cùng ngân sách trên hai corpus còn lại nhằm xác minh giới hạn khi nhóm câu lặp hiếm, không mở chiến dịch nhiều seed.

Kiểm tra bằng pytest tests/motion_alignment/test_sign_binding.py, Ruff và smoke 2 bước qua FK thật. [Mã audit](../../../configs/experiments/motion_alignment/sign_binding_audit.py) và [PIP](../../../configs/experiments/motion_alignment/sign_binding_pip.py) chạy từ gốc với PYTHONPATH=.:src:methods/motion_alignment/sign_binding/proposal12_sign_binding.

## Hai corpus ít cặp lặp

Đã kiểm tra ID validation theo thứ tự và xác nhận checkpoint step 600 cả tám lượt. [Metrics đầy đủ và SHA-256](validation.json).

| Tập | Arm | Body | Hand | All | R@1 release | Tốc độ tay / GT |
|---|---|---:|---:|---:|---:|---:|
| PHOENIX, 519 | base | 4,74369 | 6,34694 | 6,27160 | 61,46% | 0,690 |
| PHOENIX | bind | 4,74410 | 6,34799 | 6,27392 | 61,85% | 0,691 |
| How2Sign, 1.722 | base | 6,21480 | 9,10903 | 8,24611 | 36,35% | 0,753 |
| How2Sign | bind | 6,21759 | 9,10421 | 8,24202 | 36,88% | 0,753 |

Lượt PHOENIX đầu hết VRAM sau bước 150. Đã khởi động lại từ S2 gốc, dùng microbatch 2 × tích lũy 4 và gradient checkpointing cho cả hai nhánh trên PHOENIX và How2Sign. CSL dùng 4 × 2. Mỗi nhánh có 4.800 lượt mẫu. [Phát lại sampler](exposure.py) cho [số lượt có donor và đủ frame quan sát](../../../outputs/motion_alignment/bind/exposure.json) lần lượt 4.560 CSL, 145 PHOENIX và 67 How2Sign, trước lọc gradient norm. Hai tập sau chỉ có 107 và 59 clip đích duy nhất đủ điều kiện được lấy mẫu.

**Kết luận.** Chưa xác lập SOTA. Chênh Body bất lợi cho bind trên cả ba tập. Hand chỉ cải thiện 0,00481 trên How2Sign, chưa có bằng chứng ổn định qua seed. Tốc độ tay còn thấp. Không dùng validation để so trực tiếp với số test công bố. Dừng trước test và mở rộng nhiều seed theo gate của proposal. Không thay checkpoint chính. Nếu tiếp tục nghiên cứu, ưu tiên kiểm tra self so với cross-signer ở cùng số lần kích hoạt, và giải quyết vị trí tay so với thân độc lập. Các ablation quan hệ thân, transfer S1 và đánh giá người ký chưa chạy.

## Đối chiếu trạng thái và chênh lệch validation

Ngày 20/12/2026, giờ Việt Nam. Pilot CSL kết thúc lúc 03:28:14 với [mã 0](../../../outputs/motion_alignment/bind/exit_code). Lần đầu kiểm chứng hai corpus còn lại dừng lúc 03:46:20 với [mã 1](../../../outputs/motion_alignment/bind/replicate_oom_exit) do [CUDA hết bộ nhớ](../../../outputs/motion_alignment/bind/phoenix_bind_oom.log). Lượt chạy lại hoàn tất lúc 11:02:57 với [mã 0](../../../outputs/motion_alignment/bind/replicate_exit). Đã đối chiếu lại cả 8 file metrics và SHA-256 của 8 checkpoint cuối với validation.json. Không tính lượt bị gián đoạn.

Các số dưới đây là bind trừ base, tính trước khi làm tròn. Giá trị âm tốt hơn ở ba cột lỗi, dương tốt hơn ở R@1. Một seed, không dùng test để chọn mô hình.

| Corpus | N | Δ Body | Δ Hand | Δ All | Δ R@1 (điểm %) |
|---|---:|---:|---:|---:|---:|
| csl | 1077 | +0,00087 | +0,01984 | +0,00363 | -0,74280 |
| phoenix | 519 | +0,00041 | +0,00106 | +0,00232 | +0,38536 |
| how2sign | 1722 | +0,00279 | -0,00481 | -0,00409 | +0,52265 |
