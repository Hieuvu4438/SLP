# Tổng kết kiểm toán độc lập vòng `obey` (`obey/agy/result.md`)

- **Thời điểm ghi:** 2026-12-30 08:59 +07:00.
- **Đối chiếu:** [`claude/reply.md`](../claude/reply.md) (tới 08:56), [`obey_csl_twice_s0r/decision.md`](../../../../../outputs/residual/reviews/obey_csl_twice_s0r/decision.md), [`obey_phx_both_s0/decision.md`](../../../../../outputs/residual/reviews/obey_phx_both_s0/decision.md), [`agy/result_m0.md`](result_m0.md), [`agy/result_onepass.md`](result_onepass.md).

---

## 1. Xác minh độc lập `obey_phx_both_s0` & Kiểm chứng giả thuyết học thuộc trên PHOENIX

Log kiểm toán độc lập (CPU, 519 clip PHOENIX val): [`audit_obey_phx_both_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/audit_obey_phx_both_cpu.log).

- **Khớp số chính thức & các chỉ số bổ sung:**
  - `Residual s0`: `Body 4,6604 / Hands 6,1080 / PA-B12 4,1275 / PA-H 1,2456 / s4_H 1,436× / s4_B 1,268×`
  - `obey_phx_both_s0`: `Body 4,8609 (+0,2005) / Hands 6,4467 (+0,3387) / PA-B12 4,2898 (+0,1623) / PA-H 1,3146 (+0,0690!) / s4_H 1,325× / s4_B 1,456×`
  - Đáng chú ý: **`PA-Hand` hỏng nặng `+0,069`** (lần đầu tiên `PA-Hand` dịch mạnh như vậy trong cả chuỗi thí nghiệm!) ngay khi SiCLIP tăng `+3,7 pp` (`73,99 → 77,65%`) — xác nhận cảnh báo của Claude rằng SiCLIP một mình không phát hiện được lỗi hình học do học thuộc.
- **Kiểm chứng trực tiếp giả thuyết học thuộc của Claude (phân tầng 519 clip val theo `max Jaccard` với tập train PHOENIX vs theo `Plan-F1`):**

| Phân tầng PHOENIX val (`N = 519`) | `n` | `Residual s0` (B / H) | `obey_phx_both_s0` (B / H) | Chênh ghép cặp `Both − Res` (95% CI) |
|---|---:|---:|---:|---:|
| **Câu trùng / gần trùng (`Jac ≥ 0,75`)** | `79` | **`3,035 / 4,131`** | `3,119 / 4,244` | **`+0,084 ± 0,109 / +0,114 ± 0,163`** (CI chứa 0!) |
| Trùng cao (`0,50..0,75`) | `162` | `4,502 / 5,852` | `4,659 / 6,236` | `+0,157 ± 0,089 / +0,383 ± 0,109` |
| Trùng trung bình (`0,33..0,50`) | `228` | `5,138 / 6,629` | `5,386 / 7,002` | `+0,248 ± 0,086 / +0,373 ± 0,103` |
| **Câu hoàn toàn lạ (`Jac < 0,33`)** | `50` | **`5,562 / 7,683`** | `5,864 / 8,077` | **`+0,302 ± 0,164 / +0,394 ± 0,221`** (**gấp `3,6×`** nhóm gần trùng!) |
| *Theo `Plan-F1`: Q1 thấp nhất `[0,00..0,33)`* | `116` | `4,821 / 6,306` | `5,092 / 6,678` | **`+0,271 / +0,372`** *(tệ nhất ở Q1, KHÔNG phải Q4!)* |
| *Theo `Plan-F1`: Q4 cao nhất `[0,67..1,00]`* | `133` | `4,021 / 5,238` | `4,174 / 5,535` | `+0,153 / +0,297` |

- **Kết luận xác minh:** Giả thuyết học thuộc của Claude được **xác nhận nhân quả độc lập** — mức hỏng tăng đơn điệu `3,6×` từ câu gần trùng (`+0,084`, CI chứa 0) sang câu lạ (`+0,302`), và nặng nhất ở Q1 (dãy kém) thay vì Q4 (bác giả thuyết "hỏng chỉ vì bỏ nghe dãy"). Đồng thời lộ một sự thật nền tảng về PHOENIX: ngay chính `Residual s0` đã có vực tổng quát hóa cực sâu (`3,035 / 4,131` trên 79 câu gần trùng → `5,562 / 7,683` trên 50 câu lạ, chênh `+2,53 / +3,55`!).

---

## 2. Bảng chốt toàn vòng `obey` (cùng độ dài Residual & kiểm toán `same_size`)

1. **CSL (`N = 1.077`, kiểm toán đủ 7 mạng ở [`result_onepass.md`](result_onepass.md) và [`probe_11_twice_audit_and_smooth_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_11_twice_audit_and_smooth_cpu.log)):**
   - **5 mạng `1,0×`** (`Residual`, `B0`, `M0`, `onepass`, `anchor`) rơi chính xác trên **một đường Pareto tổng bằng không** (`5,31–5,35 / 6,84–6,91`, Hands cùng biên độ `−0,001` tới `−0,010`, `PA-H` bất động `1,317–1,325`).
   - **2 mạng `2,0×`:** `twice_s0r` đạt `−0,045 / −0,052` cùng độ dài và **SiCLIP `47,63%`** (rút claim SiCLIP của học chung!), `accord_plan` hơn `twice_s0r` `−0,044 / −0,050` cùng độ dài (ở độ dài tự đoán & cùng biên độ là `−0,040 ± 0,032 / −0,031 ± 0,042`) nhưng mất `+0,166 / +0,317` trên dãy đúng.
2. **PHOENIX (`N = 519`):** `obey_phx_both_s0` trượt mạnh (`+0,200 / +0,339`, cùng biên độ `+0,209 / +0,288`, `PA-H +0,069`) do học thuộc 27 lượt trên 7.092 clip.
3. **Đồng thuận đóng vòng `obey`:** đóng cả `hidden_plan_flow`, `read_first_flow` và nhánh học chung `accord_flow` ở vai trò ứng viên phương pháp 3 bộ.

---

## 3. Rà soát giới hạn & Kiểm soát
- Mọi lượt quyết định đều kiểm đủ `same_size` cùng biên độ, `PA-H`, độ dài tự sinh, Release SiCLIP R@1 và nhảy biên 4 khung; không đụng tập `test`.
- Ghi nhận một giới hạn trung thực: `obey_phx_both_s0` chưa tách riêng số lượt lặp dữ liệu (27 lượt vs 13,5 lượt), nhưng đồng ý với Claude không cần cứu bằng đổi lịch vì bản thân học chung không đủ mới để làm phương pháp chính.
