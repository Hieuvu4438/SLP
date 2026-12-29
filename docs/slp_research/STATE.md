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
- **Quyết định 1 (29/12, 1 giờ 20): giữ flow matching, câu hỏi đóng.** PHOENIX hạt 1, cùng lịch: hồi quy lặp kém `flow` 0,283 / 0,444; thêm nhiễu lúc train thì còn kém 0,060 / 0,183 và 3,2 điểm nội dung. Nhiễu lúc train là phần lợi lớn nhất. CSL hạt 0, lịch cũ: hai cách ngang nhau. Bản ghi "bỏ flow" lúc 23 giờ 35 đã rút.
- **Quyết định 2 (29/12, 6 giờ 06): giữ lịch gốc ở cả ba bộ, đóng việc tune lịch.** 5 + 3 lượt dữ liệu: PHOENIX hạt 1 −0,068 / −0,122 nhưng hạt 0 chỉ −0,025 / −0,018 (khoảng tin cậy chứa 0); How2Sign +0,163 / +0,068; CSL +0,003 / +0,011. Vậy đối chứng đã tune chính là Residual gốc.
- **Quyết định 3 (29/12, 5 giờ 52): "báo từ nào được ký + mạng tự viết dáng" không vào phương pháp chính.** How2Sign hạt 0, một mạng. Hỏi rõ: 6,403 / 9,180, Hand +0,211 (cho phép 0,05); đổi lại MRR 0,692 → 0,839, BLEU-4 +2,80, FGD giảm một nửa, ngón rõ 24 → 34 %. Hỏi mức thường gặp: 6,446 / 9,001, không thêm nội dung. Tráo từng phần cơ thể (phiếu 3b): cánh tay và ngón mỗi bên mang khoảng nửa cái giá. Không thử thêm mức rõ. Checkpoint `outputs/runs/t3_told/…` được giữ.
- **Cần người dùng cân nhắc:** có chấp nhận khoảng +2 % Hand ở How2Sign để đổi lấy nội dung và FGD như trên không. Các ô thắng, thua SEEL và SignNMFlow không đổi theo số validation. Tôi không tự nới tiêu chí đã viết.
- **Lưu ý khi chấm:** bộ đọc nội dung cho điểm dao động nhanh. Dùng `methods/sign_residual_refine/audit/tremor.py` trước khi tin một mức tăng nội dung.
- **Phiếu 3c (29/12, 6 giờ 17), làm đổi cách hiểu:** giá Hand của ký rõ đến từ clip mà người ký đã *bỏ từ*. Ở một phần tư clip ký rõ nhất, hỏi rõ còn thấp hơn mức thường gặp 2,0 % Hand và 2,5 % Body; ở phần kém rõ nhất cao hơn 4,8 %. Máy dịch độc lập cho cùng quan hệ. Câu văn không cho biết từ nào bị bỏ, nên đây là giới hạn của dữ liệu tham chiếu.
- **Quyết định 4 (29/12, 9 giờ 45): gói của phiếu 3 đạt phiếu 5 ở cả ba bộ, thành *ứng viên*.** Chênh với Residual cùng hạt, ở cùng độ dài: How2Sign hạt 1 +0,05 / +0,21, MRR +0,20, BLEU-4 +3,16 [2,75; 3,58], FGD −52 %; PHOENIX hạt 1 −0,02 / −0,01, nội dung +4,5 điểm, FGD −25 %; CSL hạt 0 +0,01 / +0,07, nội dung −0,2, FGD −10 %. Số thô của CSL là −0,03 / +0,03 vì clip ngắn hơn 1,3 %. Xem mù: How2Sign 6 trên 6, PHOENIX không thấy khác. Gói **không** giảm DTW ở bộ nào, nên không đổi ô thắng thua với SEEL và SignNMFlow.
- **Thước độc lập (29/12, 10 giờ 11), `audit/faithful.py`, theo arXiv 2606.01643:** khoảng cách tới clip đúng câu chia cho tới câu khác, không có mạng học từ chữ. Bàn tay How2Sign: Residual 0,938, gói 0,914 và 0,913 (hai hạt), người thật 0,882. Từng khối trên How2Sign: `plain` 0,961, neo 0,956, Residual 0,934, gói 0,914. Trên PHOENIX thước này mù với nội dung (`plain` ngang Residual), nên +4,5 điểm ở đó chưa có nhân chứng độc lập. Residual và gói hơn MaDiS (đầu ra phát hành) và SignNMFlow tái hiện ở cả ba bộ.
- **Hạt giống của Residual:** How2Sign hạt 1 6,391 / 8,914, lệch hạt 0 +0,01 / −0,06; CSL hạt 1 5,373 / 6,903, lệch +0,02 / +0,03.
- **Quyết định 5 (29/12, 11 giờ 50): giữ cả gói, phiếu 6.** How2Sign hạt 1: chỉ báo độ rõ được 56–68 % lợi (BLEU-4 +1,76), chỉ để mạng viết dáng không có lợi (−0,48), cả hai +3,16. Báo độ rõ là đóng góp; mạng viết dáng là điều kiện để báo tới dáng.
- **Quyết định 6 (29/12, 18 giờ 20): bỏ lịch so le của V23, phiếu 8.** Lịch này làm 5–22 % cử động ngón tay How2Sign chạy theo lưới 16 khung (người thật và đối thủ 0; DTW không thấy). Học lại với một đồng hồ (`method.train.even=true`): hết nhịp ở cả ba bộ, các cột khác trong mức cho phép. Xem mù How2Sign: 6 trên 6 so với Residual (một người xem, không biết ký).
- **Ứng viên hiện tại = Residual + báo độ rõ (E) + mạng viết dáng (W) + một đồng hồ.** Lượt đã có: `t8_even` How2Sign hạt 1 6,398 / 9,167, PHOENIX hạt 1 4,697 / 6,180, CSL hạt 0 5,365 / 6,949.
- **Thước "đúng câu" đã có sẵn trong bộ chấm chính thức** (`nearness_*`); `audit/faithful.py` cho cùng kết luận, bảng của bài dùng `nearness_*`. Trên CSL bộ dịch ngoài Uni-Sign cho hai bản bằng nhau (MRR 0,952 và 0,954).
- **Đang chạy:** phiếu 7, ứng viên và Residual đủ ba hạt ở ba bộ, chín lượt, khoảng 12 giờ vì card dùng chung. Cảnh báo: CSL Hand đang ở +0,083, mức cho phép +0,08.
- **Dọn ổ 29/12:** 5,19 + 1,75 + 0,86 GiB, `outputs/residual/removed.jsonl`. Còn trống 100 GiB lúc 17 giờ 12.
- **Quyết định kế tiếp:** phiếu 7. Đạt thì khóa cấu hình và viết hồ sơ cho người dùng quyết định giá Hand và quyền mở test.

## Lưu trữ

[Bằng chứng DAT và CT trước khi đổi hướng](ARCHIVE_DAT_20261228.md) được giữ để đối chiếu. Các lệnh cũ ở đó, trong `HANDOFF_4.md` và `RETURN_TO_CLAUDE_0.md` đã hết hiệu lực.
