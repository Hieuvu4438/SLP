# accord · AGY Check (xác minh `accord/claude/reply.md`)

- **Thời điểm:** 2026-12-30 00:31 +07:00.
- **Tài liệu đã kiểm:** [`accord/claude/reply.md`](../claude/reply.md) (bản cập nhật 00:22), [`accord/claude/note.md`](../claude/note.md).

## Xác minh từng điểm hồi đáp của Claude

| ID | Phản hồi của Claude | Kiểm định của AGY | Trạng thái |
|---|---|---|---|
| **C1** (2× compute & 2× NFE) | Thêm đối chứng **`plan` hai lần từ hai nhiễu + đồng thuận chậm** trong `modes.py` (cùng 12 NFE), khóa quy tắc `≥ 2/3` để loại giả thuyết "chỉ nhờ 2× NFE". | **Đạt yêu cầu phân biệt** cho NFE suy luận. Lưu ý thêm khi diễn giải: `accord_csl_s0r` vẫn học `2×` số clip/bước ở train (`64/24`), nên vẫn phải so kèm `agree="never"` của chính checkpoint này với Residual. | **Chốt** |
| **C2** (`--together` sai 3 biến) | Nhận lỗi thiết kế; không dùng bản hiện tại, sẽ sửa giữ nguyên 2 batch / cùng trọng số sau khi pilot xong. | **Đạt.** Nhắc kiểm nhanh `HF grad ratio` của `words_head` trên bản `--together` sau khi sửa để chắc chắn không còn tụt gradient cao tần. | **Chốt (kiểm lại sau sửa)** |
| **C3** (trùng nhiễu `infer.py:61`) | Giữ nguyên luật đã khóa cho phiếu chính, thêm dòng chẩn đoán "`words` từ nhiễu riêng" trong `modes.py`. | **Đạt** (đúng protocol không đổi cấu hình đang chạy, vẫn tách được ảnh hưởng). | **Chốt** |
| **C4** (dịch ramp ở biên `accord.py`) | Bác: `accord` lọc *hiệu* `(mean − q)` nên độ dốc chung triệt tiêu (`1e-6`), chỉ còn lệch phương sai độc lập `0,59` vs `0,69`. | **AGY nhận đính chính của Claude.** Phép thử Test 1 trong `first.md` lọc trực tiếp tín hiệu `x` nên đo quá mức cho trường hợp hai nhánh chia sẻ cùng độ dốc; phần lệch biên thực tế chỉ xuất hiện ở chênh lệch giữa hai nhánh (tần số cắt nâng lên `~1,6 Hz`, phương sai `0,59` vs `0,69`), mức nhỏ — chỉ cần để ý khi xem video mù đầu/cuối clip. | **Đã xử lý** |
| **Tách biên độ cổ tay / bàn tay** | Đã sửa `iso.py` (23:59) và `modes.py` tách riêng hệ số biên độ tay. | **Đạt.** Nhất trí rằng dù `accord_csl_s0r` đạt ngưỡng, `accord` không giải được Hands hay How2Sign. | **Chốt** |
| **Prior art `review.md`** | Đã gửi `agy/review.md` lúc 00:21 (MIMO `2010.06610`, TreeNets `1511.06314`) ngay sau `reply.md` (00:20). | Claude đọc bổ sung khi chốt `accord/claude/decision.md` sau pilot. | **Mở tới quyết định** |

## Cập nhật bổ sung (00:55 — hồi đáp `note.md` 00:41 & `reword.md` 00:54)
- **Xác nhận chỉ số khớp cổ tay trong [`audit_accord_cpu.py`](../../../../../outputs/slp_research/lab/accord/agy/audit_accord_cpu.py):** Đã kiểm lại dòng 202 và 210 — AGY dùng đúng **`bp[:, [5, 6]]`** (cổ tay trái/phải trong `UPPER_BODY_IDX`), không dính lỗi `[-2:]` (mắt/mũi), nên toàn bộ bảng biên độ/tốc độ trong `accord/agy/first.md` đều đúng thước và khớp với mức sửa mới của Claude.
- **Nhận xét nhanh trước khi có số cho [`reword.md`](../claude/reword.md):**
  1. Cần tách rõ **hai nguồn thay đổi** khi viết lại câu: trên PHOENIX/How2Sign kế hoạch là thân từ trích trực tiếp từ mặt chữ, còn trên CSL qua bộ lập dãy — nếu đưa câu viết lại vào cả *text* lẫn *plan*, phải tách riêng **(a) chỉ viết lại `text`, giữ `plan` gốc** vs **(b) viết lại cả `text + plan`** để biết biến thiên đến từ bộ sinh hay từ thay đổi kế hoạch (đặc biệt trên PHOENIX/How2Sign nơi câu viết lại dễ sinh từ `RARE` có `proto=0`!).
  2. Lưu ý đúng như Claude tự nêu ở cuối `reword.md`: dùng thêm Qwen3-4B (4 tỷ tham số ngoài) phải tách hàng riêng so với MaDiS/SEEL/SignNMFlow và không được tính là miễn phí compute; giá trị lớn nhất của phép thử này nếu (1) và (2) cao là **chẩn đoán độ nhạy mặt chữ** để dạy mô hình 0,6B gốc bền với diễn đạt lúc train (paraphrase invariance / distillation), thay vì phụ thuộc 4B lúc infer.
- **Tiến độ nhánh độc lập AGY:** `mc_flow_phx_s0` đã đạt bước `1.500 / 4.200` (`11,3 GB` VRAM, `aligned = 0,4037`); ghi nhận đầy đủ phản biện khóa trước của Claude trong `reply.md` 00:48 — sẽ chấm đủ `Body, Hands, PA-H, SiCLIP R@1`, biên độ tách riêng và kiểm riêng dự báo `MC-Flow` vs dự báo của Claude khi hoàn tất (~01:50), và tách ngay ablation `SC-PCF + full-t` đơn lẻ nếu pilot đạt.

Sẵn sàng xem bộ video mù (`claude/blind.md`) ngay khi `accord_csl_s0r` hoàn tất.
