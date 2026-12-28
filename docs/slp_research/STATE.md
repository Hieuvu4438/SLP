# Trạng thái nghiên cứu SLP

## Chỉ đạo hiện hành của người dùng · 28/12/2026 từ 22 giờ Việt Nam · tab slp 0

**Residual là hướng chính duy nhất để phát triển và viết paper.** Đọc [quy trình Residual](RESIDUAL.md) và [skill](../../.claude/skills/slp-research/SKILL.md) sau mỗi lần tiếp quản. Tạm dừng DAT, CT, các chuỗi chấm và kế hoạch seed/ablation cũ. Không tự nối lại. Bảo toàn bản gốc `methods/sign_residual_flow` và mọi đầu vào cần để tái lập. Phát triển bản kế thừa trong folder method mới. Chưa có quyền mở test mới.

### Chuyển việc, 28/12 từ 22 giờ 02 đến 22 giờ 06 (đã xong)

- **Đã dừng** theo PID chính xác: runner CAF 2946445, `dat_v2_how2sign` (đang học nếp gấp 2, chưa có checkpoint, mất ~2 giờ GPU), `v2c_chain`, `seeds_eval`, `abl_eval`, `matrix_csl` (đang ở hàng `fingers`). Đã kiểm: không còn tiến trình tự nối, không có cron hay timer nào của nhánh. Tiến trình của tab khác giữ nguyên.
- **Lượt dở:** `outputs/runs/dat_v2/decide_average_transport/seed0_20261228-200125-717418` và `outputs/runs/v2m_fingers/decide_average_transport/seed0_20261228-215835-423203`, có `INCOMPLETE.txt`, không dùng làm bằng chứng.
- **Sao lưu và cách khôi phục:** `outputs/slp_research/pause_dat_20261228/` (hàng đợi, con trỏ dòng 359, script, tiến trình, commit). Chỉ khôi phục khi người dùng yêu cầu.
- **Dọn ổ:** 24 tệp, **thực thu 8,94 GiB** (trống 117,20 → 126,14 GiB; `outputs/runs` 59 → 52 G, `outputs/caf_improve` 42 → 41 G). Danh mục có mã băm, lý do, bản được giữ: `pause_dat_20261228/removed.json`. Giữ `dat_v1`, `dat_v2` (`model.pt`), mọi dự đoán, số liệu, video; mọi checkpoint Residual, V23, `anchor`, `plain`, `told*`, `sure`, `alone_s1`, `draft53*`.
- **Bản chốt** có checkpoint và dãy ký hiệu của `outputs/sign_residual_flow/` khớp mã băm. [Kiểm tra validation](../../.claude/skills/slp-research/scripts/check_val.py) xác nhận đủ 519 / 1.077 / 1.722 clip PHOENIX / CSL-Daily / How2Sign. Hai thư mục PHOENIX ở [mục 1](RESIDUAL.md) có cùng dự đoán, chỉ tính một lần.

### Residual

- Kiểm tra hàng đợi riêng bằng `python -B outputs/residual/runner.py show`, đối chiếu PID, `outputs/residual/{jobs.jsonl,state.jsonl,logs/}` khi có. Runner Python thay cặp script cũ. Một job một seed, tên riêng, ghi `corpus` cho run val và `need` hoặc `make` khi có phụ thuộc. Dùng `same_is_fine` chỉ khi chủ đích tái hiện cùng đầu ra. Dừng sau job hiện hành bằng `outputs/residual/STOP`. Hàng đợi CAF cũ vẫn tạm dừng.
- Đã dựng lại cache latent train/val PHOENIX và How2Sign (`v20/cache_caget`), log `outputs/residual/logs/cache_phoenix_how2sign.log` kết thúc 22 giờ 07 ngày 28/12, `exit 0`.
- Mốc phát triển (val, tự sinh độ dài): PHOENIX 4,6604 / 6,1080; CSL 5,3540 / 6,8786; How2Sign 6,3792 / 8,9687. Bảng cố định theo V23 chỉ để chẩn đoán.
- **Folder phát triển:** [`methods/sign_residual_refine`](../../methods/sign_residual_refine/README.md) (28/12, commit 59790e1). Flow của mã mới học trùng từng bit với bản chốt. [Bảng quyết định từng khối](../../methods/sign_residual_refine/docs/01_bang_module.md), [nhật ký và phiếu](../../methods/sign_residual_refine/docs/02_nhat_ky.md).
- **Quyết định 1 (28/12, 23 giờ 35, CSL, một hạt giống): bỏ flow matching, giữ hai lượt mạng.** Hồi quy lặp học lại ngang flow ở mọi cột (Body −0,006 [−0,033; 0,020], Hand +0,016 [−0,016; 0,049], nội dung +0,3 điểm, FGD 43 so với 46), train nhanh gấp đôi. Một lượt mạng kém +0,059 Hand; lượt 3 đến 6 không thêm gì. Đang lặp lại trên PHOENIX hạt 1 (`refine_phoenix_s1`); đối chứng `residual_s1` ở độ dài tự đoán là 4,724 / 6,221.
- **Đang chạy sau đó, phiếu 2** (công thức train, không phải đóng góp): `recipe_phoenix_s1`, `recipe_how2sign_s0`.
- **Quyết định kế tiếp:** công thức mới có thành nền chung không. Rồi mới tới phiếu 3: mạng tự viết dáng ký hiệu và được báo từ nào thật sự được ký.

## Lưu trữ

[Bằng chứng DAT và CT trước khi đổi hướng](ARCHIVE_DAT_20261228.md) được giữ để đối chiếu. Các lệnh cũ ở đó, trong `HANDOFF_4.md` và `RETURN_TO_CLAUDE_0.md` đã hết hiệu lực.
