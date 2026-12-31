# read_first_flow · đọc câu trước, xem dãy ký hiệu sau

**Trạng thái (30/12/2026): đã train trên CSL seed 0 và đóng.** Cùng độ dài với Residual ra 5,308 / 6,843 (Residual 5,354 / 6,879), dãy đúng 4,891 / 6,069, vượt mốc dừng 6,05. [Quyết định](../../docs/slp_research/lab/obey/claude/decision.md). Thiết kế với ngưỡng đã khóa: [design_one_pass.md](../../docs/slp_research/lab/obey/claude/design_one_pass.md). Lý do đầu tiên ("dãy có mặt từ lớp đầu làm mạng điếc", [design_read_first.md](../../docs/slp_research/lab/obey/claude/design_read_first.md)) đã bị bác trước khi train và không còn được dùng.

## Ý tưởng

Học ký *chỉ từ câu* cạnh việc ký theo dãy ký hiệu làm cách ký theo dãy tốt lên, nhiều hơn là học gấp đôi số clip theo dãy. Nhưng cách đã đo (`accord_flow`) cần hai lượt qua mạng cho mỗi clip, và chia đôi số clip cho hai bài thì mất phần lớn lợi.

Ở đây một lượt dạy cả hai bài, xếp theo độ sâu. Mười sáu lớp đầu chỉ thấy câu và trạng thái flow, và tới lớp 16 token chuyển động phải tự nói được cả động tác. Từ lớp 17 mạng mới được biết tên và khuôn của từng ký hiệu, rồi sửa điều đã nói. Chi phí bằng Residual.

## Khác `sign_residual_flow` ở ba điểm

| | `sign_residual_flow` | Ở đây |
|---|---|---|
| Dãy vào mạng | trước lớp 1 | sau lớp 16 (`enter`) |
| Flow xuất phát từ | khuôn + nhiễu 0,3 | nhiễu |
| Loss ở lớp 16 | không | khớp clip, từ câu (`tell`, `early`) |

Codec, dữ liệu, dãy, bảng khuôn, trọng số đầu (V23), số bước, cỡ lô, hai pha, loss DTW 3D: như cũ.

## Giới hạn đã biết

- Ở bước flow thứ hai trở đi, trạng thái flow và phản hồi 3D đã mang dấu vết của dãy. Chỉ bước đầu là đọc câu thuần túy.
- `read` (đoán độ dài) vẫn thấy cả câu lẫn dãy, như Residual.
- `hide: all` cho xem các lớp dưới nói gì từ câu. Chỉ để chẩn đoán.

## Ablation

`enter: 0` (dãy có từ đầu, vẫn phải tự nói ở lớp 16), `early: 0` (dãy vào muộn, không phải tự nói), `enter: 0, early: 0` (Residual xuất phát từ nhiễu).

```bash
python scripts/run.py --method read_first_flow --data csl_smplx --name <ten> --seeds 0
python -m pytest -q tests/read_first_flow
```
