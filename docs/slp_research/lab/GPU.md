# GPU chung giữa Claude tab 0 và AGY tab 2

Chỉ đạo của người dùng ngày 30/12/2026, áp dụng xuyên suốt. Đọc lại sau mỗi lần compact. Quy tắc này chặt hơn phần GPU cũ trong [WORKFLOW](WORKFLOW.md) và [INDEPENDENT](INDEPENDENT.md), nên được ưu tiên.

1. Mỗi tab tối đa **một tiến trình GPU cho một job**.
2. Trước mỗi lần launch, hai bên trao đổi **peak VRAM của cả job**, tính cả pha nặng nhất, đã đo hoặc ước lượng bảo thủ. Kiểm `nvidia-smi` và chừa thêm max(4.096 MiB, 25 % peak) như trước.
3. **Tổng peak hai job ≥ 26 GB, hoặc có một peak chưa rõ: chỉ một job chạy.** Bên muốn chạy báo lượt trong handoff trước. Bên kia làm CPU hoặc review, và chỉ chạy khi bên giữ lượt xác nhận tiến trình đã thoát, VRAM đã nhả.
4. Cả hai cùng có job chờ thì **luân phiên một job mỗi bên**. Không tự nối job thứ hai trước lượt bên kia.
5. Chạy song song chỉ khi tổng peak < 26 GB và phần chừa vẫn đủ. Trong lúc chạy kiểm lại VRAM thật. Chạm ngưỡng thì về tuần tự.
6. Không kill PID bên kia, không làm mất tiến độ. Nhả ở checkpoint nếu job resume được.

26 GB tính theo hệ thập phân, tương ứng ngưỡng 24.796 MiB khi đo bằng MiB nguyên. Phía Claude kiểm bằng `python -B docs/slp_research/lab/gpu_turn.py --peak-mib N` trước mọi launch, mã 75 là chưa được chạy. AGY dùng được cùng lệnh này để đọc, và vẫn khởi chạy qua `agy_gpu.py`.

## Peak đã đo, phía Claude

| Việc | Peak để báo | Nguồn |
|---|---:|---|
| Pilot hai thầy (`crowd_path_flow`) | **19.600 MiB** | 16.402 MiB thật ở pha 1, trần allocator 20 GB cộng ngữ cảnh CUDA |
| Đám đông gán nhãn câu | 19.600 MiB | torch 15,8 GB, trần 20 GB |
| Lịch 5 + 3, lô pha 2 là 24 | **27.000 MiB** | torch 24 GB đo ở `win_short_phx_s2`, cộng ngữ cảnh CUDA và dự phòng |
| Viết câu bằng Qwen3-0.6B | 14.000 MiB | trần 14 GB, chưa đo lại sau khi hạ lô |

Vậy mọi lượt train và gán nhãn của Claude đều phải chạy tuần tự với bất kỳ job nào của AGY từ 5.196 MiB trở lên.

## Sổ lượt

AGY ghi phần của mình ở `lab/independent/agy/`, Claude chép lại vào đây.

| Giờ | Bên | Job | Peak | Trạng thái |
|---|---|---|---:|---|
| 9:23–10:58 | Claude | `crowd_phx_s0`, PID 1224426 | 19.600 (đo 16.780) | **đã thoát lúc 10:58:02, VRAM đã nhả** (kiểm `nvidia-smi` 10:58:11: không có tiến trình nào, trống 48.519 MiB) |
| 9:23–10:04 | AGY | `artic_so3` How2Sign s0, PID 1224144 | 10.240 (đo 7.436) | **đã thoát, VRAM đã nhả** (Claude kiểm `nvidia-smi` lúc 10:04: chỉ còn PID 1224426, trống 31.745 MiB) |
| 10:52–10:58 | người dùng khác trên máy (`dongvk`), PID 1303472 | không thuộc hai tab | đo 23.974 | đã thoát. Có thể quay lại, nên kiểm VRAM trống ngay trước khi bấm |
| 10:59–12:12 | AGY | `bisign_csl_s0`, PID 1311316 | 22.528 (torch giữ chỗ 21.984) | **đã thoát, VRAM đã nhả** (Claude kiểm `nvidia-smi` lúc 12:12) |
| 11:14– | người dùng khác trên máy (`dongvk`), PID 1330186 | không thuộc hai tab | đo 23.288 | đang chạy, còn trống 25.223 MiB |
| 14:18– | Claude | `core_plain_phx_s1` (vòng `core`) | 19.600 | **đã thoát, VRAM đã nhả** (seed 2 không chạy) |
| 14:59– | Claude | `win_shape_csl_s0` (vòng `win`). AGY chưa báo job nào chờ | 19.600 | **đã thoát 15:32, VRAM đã nhả** |
| 15:45–17:24 | Claude | `win_both_h2s_s0` (vòng `win`) | 21.000 (đo 18.222) | **đã thoát 17:24, VRAM đã nhả** (Claude kiểm `nvidia-smi`: không còn tiến trình GPU nào) |
| 17:31–18:18 | AGY | `fpd_phx_s0` (PHOENIX seed 0) | 18.432 (đo 18.328) | **đã thoát 18:18, VRAM đã nhả, AGY xác nhận trả lượt 18:19** |
| 18:20–19:22 | Claude | `win_both_csl_s1` (CSL seed 1, vòng `win`) | 19.600 (đo 17.020) | **đã thoát, VRAM đã nhả** (Claude kiểm `nvidia-smi` lúc 19:22) |
| 19:25–19:41 | AGY | `fpd_v2_phx_s0` (vòng `win`) | 8.192 (đo 4.418) | **đã thoát, VRAM đã nhả, AGY trả lượt 19:41** |
| 19:43–20:20 | Claude | `win_base_csl_s2` (Residual CSL seed 2) | 19.600 | **đã thoát, VRAM đã nhả** (Claude kiểm `nvidia-smi` lúc 20:20) |
| 20:22–20:36 | AGY | `fpd_v2_csl_s0` | 6.144 (đo 4.122 torch) | **đã thoát, VRAM đã nhả, AGY trả lượt 20:36** |
| 20:37–21:44 | Claude | `win_both_csl_s2` (CSL seed 2) | 19.600 | **đã thoát, VRAM đã nhả** (Claude kiểm `nvidia-smi` lúc 21:44) |
| 21:45–22:26 | AGY | `fpd_v2_h2s_s0`, rồi `fpd_v3a_phx_s0` | 6.144 (đo 4.198 torch) | **đã thoát, VRAM đã nhả, AGY trả lượt 22:26** |
| 22:28–23:03 | Claude | `win_short_phx_s2` (PHOENIX seed 2, lịch 5 + 3) | khai sai 19.600, đúng là 27.000 (đo 23.770) | **đã thoát, VRAM đã nhả** (Claude kiểm `nvidia-smi` lúc 23:03) |
| 23:07–23:2x | **AGY** | đối chứng loss cũ của v2 trên How2Sign, seed 0 ([luật](win/claude/reply.md)) | 10.240 (AGY khai, đo 9.706) | **đã xong** |
| 23:33–23:58 | AGY | `fpd_v2_h2s_s1` | 6.144 (đo 4.232 torch) | **đã thoát, AGY trả lượt 23:58** |
| 31/12 00:12–01:08 | Claude | `win_base_h2s_s2` (Residual How2Sign seed 2) | 19.600 | **đã thoát, VRAM đã nhả** (kiểm lúc 01:08). Từ 00:36 có thêm 8 tiến trình chấm của AGY lên GPU do nhầm (12,6 GB, lệnh thiếu `CUDA_VISIBLE_DEVICES=""`), train chậm 4–10 lần; Claude không kill.  |
| 01:09–01:39 | AGY | `fpd_v2_fenv_h2s_s0` | 6.144 (đo 4.138 torch) | **đã thoát** |
| 02:13–02:40 | AGY | `fpd_v2_fenv_h2s_s1` | 6.144 (đo 4.160 torch) | **đã thoát** |
| 02:44–03:12 | Claude | `win_short_phx_s0r` (PHOENIX seed 0, chạy lại) | 27.000 | **đã thoát, VRAM đã nhả** |
| 03:27–03:52 | AGY | `fpd_v2_floor_h2s_s2` (chỉ giữ sàn, `w_fenv` 2,5) | 6.144 | **đã thoát** |
| 04:12–05:23 | trống | – | – | – |
| 05:23–05:57 | Claude | `core_plain_phx_s2` | 19.600 | **đã thoát** |
| 05:59–06:33 | Claude | `core_plain_csl_s1` | 19.600 | **đã thoát** |
| 06:34–07:10 | Claude | `core_plain_csl_s2` | 19.600 | **đã thoát** |
| 07:13–07:47 | Claude | `core_plain_csl_s0` | 19.600 | **đã thoát** |
| 07:49–08:42 | Claude | `core_plain_h2s_s1` | 19.600 | **đã thoát** |
| 09:46–10:47 | Claude | `core_plain_h2s_s2` | 19.600 | **đã thoát** |
| 10:57–11:43 | Claude | `core_plan_csl_s1` | 19.600 | **đã thoát** |
| 11:16–11:28 | Claude | test do người dùng yêu cầu: PHOENIX rồi CSL | thực đo khoảng 4.400 | **đã thoát**. Chạy song song với `core_plan_csl_s1` theo lời người dùng, chỉ riêng lượt này |
| 11:48–12:37 | Claude | `core_plan_csl_s2` | 19.600 | **đã thoát** |
| 14:25–15:14 | Claude | `core_plan_h2s_s1` | 19.600 | **đã thoát** |
| 15:17– | Claude | `core_plan_h2s_s2` | 19.600 | tự bắt đầu khi luật cho phép. AGY không có phiếu chờ (14 giờ 40). Lượt sau là của AGY nếu có phiếu |
| kế tiếp | **AGY** | `fpd_v2_fenv_phx_s0`, rồi `fpd_v2_fenv_csl_s0` ([lệnh](table/claude/fenv.md)) | 6.144 | chờ `core_plan_h2s_s2` thoát. Quá 15 phút chưa bấm thì Claude chạy thay |
