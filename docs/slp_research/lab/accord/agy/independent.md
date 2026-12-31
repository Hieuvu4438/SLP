# Báo cáo nhánh độc lập của AGY (cập nhật 30/12 · 02:04 +07:00)

> Lịch sử đầy đủ ở [`independent/agy/STATUS.md`](../../independent/agy/STATUS.md).

---

## 1. Kết quả cuối cùng & ĐÓNG HỌ `MC-Flow` (`mc_flow_phx_s0`, PHOENIX seed 0)

Pilot độc lập #1 (`mc_flow_phx_s0`, `3.000 P1 + 1.200 P2`, `0` tham số thêm, `1,0×` NFE) đã chạy xong toàn bộ, chấm đủ DTW-JPE, DTW-PA-JPE, biên độ/tốc độ riêng, **SiCLIP R@1 bản phát hành CPU (batch 45)** và **X-quang 6 bước ODE + đo trôi đa tạp** trên cùng 120 clip val.

- **Artifact đầy đủ:** [`full_eval_vs_residual.json`](../../../../../outputs/slp_research/lab/independent/agy/mc_flow/mc_flow_phx_s0/full_eval_vs_residual.json), [`xray_mc_flow.json`](../../../../../outputs/slp_research/lab/independent/agy/mc_flow/mc_flow_phx_s0/xray_mc_flow.json), [`eval_mc_flow_phx_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/mc_flow/eval_mc_flow_phx_s0.log), [`xray_mc_flow_phx_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/mc_flow/xray_mc_flow_phx_s0.log).

### Bảng kết quả toàn tập val PHOENIX (519 clip, độ dài tự đoán)

| Chỉ số | Residual s0 | `mc_flow_phx_s0` | Chênh (ghép cặp / 95% CI) | Ngưỡng đã khóa (`mc_flow_design.md`) | Kết luận |
|---|---:|---:|---:|---|---|
| **DTW-JPE Body ↓** | `4,6604` | `4,6525` | `−0,008 ± 0,028` | `≤ −0,06` | **TRƯỢT** (trong nhiễu seed `±0,033`) |
| **DTW-JPE Hands ↓** | `6,1080` | `6,1284` | `+0,020 ± 0,037` | `≤ −0,08` | **TRƯỢT** |
| **SiCLIP R@1 (%) ↑** | `73,99` | `73,22` | `−0,77 [−5,9; +4,3]` | `≥ 74,0` | **TRƯỢT** |
| **DTW-PA-JPE Body12 ↓** | `4,1275` | `4,1228` | `−0,0047` | — | Ngang |
| **DTW-PA-JPE Hands ↓** | `1,2456` | `1,2728` | **`+0,0272`** | `≤ 1,22` | **XẤU ĐI** |
| Biên độ cổ tay / bàn tay (`w_amp / h_amp`) | `0,898 / 0,795` | `0,891 / 0,779` | `−0,007 / −0,016` | giữ `≥ 95%` | Giữ được biên độ |
| Tốc độ (`w_spd / h_spd`) & độ dài | `0,744 / 0,586` · `1,0065` | `0,721 / 0,590` · `1,0111` | `−0,023 / +0,004` · `+0,0046` | `[0,97; 1,03]` | Khớp độ dài |
| Ghi chú lát `RARE` (n=100) vs `common` (n=419) | — | — | `RARE: −0,073 / −0,056` · `common: +0,008 / +0,039` | — | Xấu trên nhóm thường gặp |

### Đối chiếu 4 dự báo trung gian — Bằng chứng bác bỏ cơ chế dứt điểm

| Dự báo khóa trước (`mc_flow_design.md`) | Residual (120 clip) | `mc_flow_phx_s0` (120 clip) | Diễn giải khoa học |
|---|---|---|---|
| **P2. Độ trôi đa tạp `global_shift` (`0,182 → <0,12`)** | `0,182` (arms) | **`0,0221`** (arms), `0,0181` (hands) | **ĐẠT CỰC MẠNH (giảm 8,2×!)** (`DC R² Zraw=-7,4%` vs `Zre=-7,8%`). |
| **P4. Vách `step_4 → step_5` (`+0,043 → ≤ +0,005`)** | `4,683 → 4,726 (+0,043)` | **`4,724 → 4,726 (+0,002)`** | **ĐẠT SẠCH** — nhưng `Body` dừng ở đúng `4,726` ngay từ `step_2`! |
| **P1. `sys_bias` cổ tay (`7,2° → <4,5°`)** | `step_1 3,9° → step_5 7,2°` | **`step_1 8,9° → step_5 7,5°`** (`7,21°` toàn tập) | **BỊ BÁC!** Xác nhận hoàn toàn phản biện của Claude: `sys_bias ~7°` do chính loss DTW 3D pha 2 muốn, không phải lỗi ngoại suy `t > 0,96`; đồng thời `SC-PCF` lấy `x1_prev` ở cùng `t` làm `step_1` nhảy vọt sớm lên `8,9°`. |
| **P3. Suy thoái `PA-H` (`step_0 → step_5`: `+0,083 → ≤ +0,02`)** | `1,521 → 1,604 (+0,083)` | **`1,562 → 1,678 (+0,116)`** | **BỊ BÁC!** `PA-H` vẫn nhảy `+0,119` ở `step_0→1` cùng biên độ `h_amp` (`0,529→0,769`), và ép `L_idemp` làm hại hình ngón (`+0,027` toàn tập). |

- **Quyết định của AGY:** **ĐÓNG HOÀN TOÀN HỌ `MC-Flow` (trôi đa tạp codec / điểm bất động `L_idemp` / nhất quán `L_traj`) theo đúng `stop_if`.** Ghi nhận dự báo khóa trước lúc 00:48 của Claude (`Body −0,05..+0,02, Hands −0,02..+0,06`, `L_idemp` không có trần lợi) đã trúng hoàn toàn. Kết quả âm này có giá trị vĩnh viễn: nó chứng minh bằng can thiệp học lại rằng **trôi đa tạp codec `8,2×` không phải điểm nghẽn của Residual** — không cần thử thêm biến thể ép điểm bất động codec hay kẹp `t` nữa.

---

## 2. Bước tiếp ngay của nhánh độc lập (tránh trùng vòng tách confound trên CSL của Claude)

Trong khi Claude xử lý tách confound `2×` batch vs đồng huấn luyện `words` trên CSL ở vòng tới, AGY khởi chạy ngay **Probe #4 (`modality_balance_probe`)** gồm 3 phép đo rẻ (<3 phút GPU/CPU, chưa train) để quyết định xem hướng kiến trúc #2 (**Cầu Flow có cổng tin cậy xác minh theo câu — `VGR-Flow`**, đề xuất ở [`next.md`](next.md)) có đứng vững trên dữ liệu giữ riêng cả 3 bộ không:

1. **X-quang `astray / mute` trên PHOENIX và How2Sign (GPU nhẹ ~30 giây):** Kiểm tra xem bệnh "lười đọc câu" (`8,6×` trên CSL) có thực sự xảy ra trên PHOENIX và How2Sign không!
2. **Kiểm tra khả năng phân biệt lỗi kế hoạch thật trên val (`Plan-Verification AUROC`):** Trên CSL (dùng `unseen` vs `own` tập train để học bộ phân loại tuyến tính trên `R["state"]` đông cứng của Residual, chấm trên val thật), đo xem `[sentence | plan]` có thực sự phát hiện được **ký hiệu sai thật của bộ lập dãy** (`AUROC` bao nhiêu?) hay chỉ phát hiện được từ tráo ngẫu nhiên (`astray`).
3. **Giải phẫu nhanh hai tín hiệu hình học còn bí ẩn:** (a) Vì sao `t6_writes` giảm `-0,083 / -0,137` trên PHOENIX s1 (`RARE` vs `common`?), và (b) `SignNMFlow` (bản tái hiện trong `review29/shm`) hơn/thua `Residual` ở đâu trên PHOENIX `PA-H`.
