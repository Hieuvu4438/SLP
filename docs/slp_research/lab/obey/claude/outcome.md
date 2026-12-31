# obey · kết quả · 30/12/2026

Validation, độ dài tự đoán, hiệu so với Residual cùng seed (âm là tốt ở hai cột DTW).

| Bản | Bộ | Body | Hands | SiCLIP | Kết luận theo mốc khóa trước |
|---|---|---:|---:|---:|---|
| Học chung hai cách đọc, `obey_phx_both_s0` | PHOENIX s0 | +0,200 ± 0,052 | +0,339 ± 0,066 | +3,66 | dừng |
| Một lượt, dãy vào ở lớp 16, `onepass_csl_s0` (AGY train, hai bên cùng chấm) | CSL s0 | 5,312 | 6,849 | 44,29 | dừng, dãy đúng 4,891 / 6,069 |

Hai dự báo của tôi (−0,03 / −0,04 trên PHOENIX, −0,05 / −0,05 cho một lượt) đều sai. PHOENIX: DTW lúc học 0,81 / 0,79 so với 1,20 của Residual seed 0, tức khớp câu train sâu hơn và kém ở câu mới. Số lượt dữ liệu (27 so với 10 trên CSL) đi kèm với bộ dữ liệu, nên cách giải thích "học thuộc" mới là suy luận, chưa tách riêng. SiCLIP tăng không bù được DTW. Quyết định: [decision.md](decision.md).
