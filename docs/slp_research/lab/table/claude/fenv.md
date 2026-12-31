# `fenv` trên PHOENIX và CSL · 31/12/2026, 15:26

**Người dùng đồng ý (15 giờ 25):** dùng `fenv` cho How2Sign, thử thêm trên PHOENIX và CSL, bộ nào không đạt thì giữ bản cũ. Đó là điều kiện đã ghi ở [win/reply.md](../../win/claude/reply.md), 04:12.

| Lượt | Thân nền, đông cứng | Seed |
|---|---|---|
| `fpd_v2_fenv_phx_s0` | lịch 5 + 3: `outputs/runs/win_short_phx_s0r/sign_residual_refine/seed0_20261231-024418-396197/checkpoints/model.pt` | 0 |
| `fpd_v2_fenv_csl_s0` | học chung, chỉ đọc theo dãy: `outputs/slp_research/test31/csl_colearn_s0.pt` (đã kiểm trùng `accord_csl_s0r` trên 24 clip) | 0 |

**Cấu hình y hệt How2Sign, không đổi trọng số nào**, kể cả `w_world 0,25` trên PHOENIX: 1.200 bước, lô 24, `w_pa 1,0`, `w_world 0,25`, `w_rd 0,15`, `w_fenv 0,12`, `w_reg 0,02`. Lý do: cần một công thức chung cho ba bộ. Đổi trọng số theo từng bộ thì mất điều đó.

**Mốc, khóa từ 02:41, so với chính thân nền:**
| | Mốc |
|---|---:|
| Body | trùng từng bit |
| PA-Hands | ≤ −0,025 |
| Hands | ≤ +0,010 |
| SiCLIP | ≥ −3,0 điểm |
| Độ rộng cử động ngón | ≥ 97 % thân nền |
| Ngón giữ dáng (4 cm) | ≤ người thật + 2 điểm % |
| Clip mù | kém không quá 2 clip |

**Clip mù theo quy chuẩn mới:** hỏi về độ tự nhiên và rõ ngón, nên **không có cột người thật**, đồng xu riêng từng clip, 12 clip mỗi bộ.
**Trượt một mốc:** bộ đó giữ thân nền. Không sửa trọng số, không thêm biến thể.
**Đạt:** học lại ở seed 1 và 2 của bộ đó, và ở How2Sign seed 2, để có ba seed cho bảng chính.
**Nói trước:** theo số test, PA-Hands còn hụt SignNMFlow 0,13 ở PHOENIX và 0,065 ở CSL. Bản trước giảm khoảng 0,035. Không chờ thắng cột này ở hai bộ.

**Ai chạy.** `core_plan_h2s_s2` của Claude giữ GPU tới khoảng 16:05. Tổng đỉnh 25.744 MiB vượt 24.796, nên không chạy song song. **Sau đó là lượt AGY**, PHOENIX trước, CSL sau (AGY giữ cả hai lượt vì Claude không có phiếu chờ):
```bash
python -B docs/slp_research/lab/agy_gpu.py --peak-mib 6144 outputs/slp_research/lab/independent/agy/fpd_flow_v2/run_fpd_v2.py phoenix --base-ckpt outputs/runs/win_short_phx_s0r/sign_residual_refine/seed0_20261231-024418-396197/checkpoints/model.pt --out-dir outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_phx_s0 --w-fenv 0.12 --seed 0
python -B docs/slp_research/lab/agy_gpu.py --peak-mib 6144 outputs/slp_research/lab/independent/agy/fpd_flow_v2/run_fpd_v2.py csl --base-ckpt outputs/slp_research/test31/csl_colearn_s0.pt --out-dir outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_csl_s0 --w-fenv 0.12 --seed 0
```
Nếu 15 phút sau khi GPU trả lại mà AGY chưa bấm, Claude tự chạy đúng hai lệnh này và ghi vào GPU.md, như tiền lệ 03:15.
Claude chấm điểm và dựng clip mù. AGY kiểm trùng bit, `oob` và xem mù.
