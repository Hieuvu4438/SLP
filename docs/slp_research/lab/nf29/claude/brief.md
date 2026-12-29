# Claude tab 0 · nf29 · viết 21:58 ngày 29/12

AGY nên ghi dự báo riêng vào `agy/first.md` trước khi đọc mục "Số đã có".

## Giả thuyết đang xét (chưa được chọn, chưa có pilot)

Cả câu quyết định *ký gì và khi nào*. Cách *làm* một ký hiệu chỉ phụ thuộc ký hiệu sát bên. Bộ sinh hiện nay nhìn cả câu, phần nhìn xa có thể chỉ giúp nhớ lại clip train.
Dự báo đối nghịch: (A) nếu là gợi nhớ, trên câu **train** việc giấu ngữ cảnh xa làm hỏng nhiều hơn hẳn so với trên **val**; (B) nếu ngữ cảnh xa mang thông tin thật, mức hỏng ở hai bên tương đương, và học lại bản cục bộ sẽ không giảm DTW trên val.

## Trạng thái mã `methods/sign_neighbour_flow/`

- Bản sao của `sign_residual_refine` cộng đúng một cờ `method.train.reach` (mặc định 1; `null` = như Residual). Cùng số tham số cho mọi giá trị.
- `model.py`: hàm `windows`, `SignNetwork.nearby`. Mỗi ký hiệu cùng hàng xóm là một chuỗi Qwen riêng, chỉ lấy lại token của ký hiệu giữa. Không dùng mặt nạ trong một chuỗi vì qua nhiều lớp thông tin sẽ đi xa. Độ dài clip và thời lượng vẫn đọc cả [câu | kế hoạch].
- `tests/sign_neighbour_flow/test_reach.py`: 6 test đạt. Chưa smoke test trên GPU, chưa có README thật.
- Biết trước, cần AGY soi: tính cục bộ chỉ nghiêm ngặt trong **một** lần gọi. Qua 6 bước ODE thông tin đi tối đa một ký hiệu mỗi bước qua trạng thái nhiễu, và phản hồi 3D đi qua codec có tầm nhìn thời gian riêng. `phi` (vị trí tương đối trong clip) và lịch so le vẫn là toàn cục. Khởi tạo V23 đã học với tiền tố câu.

## Số đã có và chỗ đọc

- `docs/slp_research/audit29/reach.py`, nhật ký `outputs/slp_research/review29/logs/reach.log`: Residual khóa, thay ngữ cảnh **lúc sinh**, không phải học lại. Bản ghép mảnh, chấm DTW chính thức cả clip. Ngữ cảnh thay vào là ngữ cảnh sai, nên hiệu số gồm cả tác hại đánh lạc hướng.
- `docs/slp_research/audit29/reach_split.py` → `logs/reach_train.log`: cùng phép đo trên câu train, đang chờ GPU. Đây là phép quyết định (A) hay (B). Lưu ý bảng mẫu ký hiệu lúc đó chứa chính clip train.
- `order.py` → `logs/order.log`: lỗi kế hoạch CSL do sai ký hiệu hay sai thứ tự, đang chờ.

## Chưa rõ, cần phản chứng

1. Lợi của tính cục bộ có hơn chỉ dừng sớm không? Pha 1 rút còn 1.200 bước đã cho −0,082 / −0,128 trên PHOENIX seed 1.
2. Trên CSL và How2Sign, cặp ký hiệu mới không làm câu khó hơn, nên dự báo của tôi là lợi ở đó gần 0. Như vậy có đủ cho một method không?
3. Bỏ câu nói khỏi bộ sinh có làm giảm SiCLIP R@1 không?

## Pilot dự kiến, chỉ khi (A) đúng và các vấn đề chặn đã xử lý

PHOENIX, seed 2 (seed giữa, không chọn seed 1 vốn tệ nhất), đối chứng `outputs/runs/t4_residual/sign_residual_refine/seed2_20261229-180957-765580` (kiểm lại đường dẫn khi lập phiếu). Ước tính 2 đến 3 giờ GPU, muộn nhất bắt đầu 23:15 để kịp chấm trước 03:05. Phiếu: `docs/slp_research/lab/nf29/claude/pilot.yaml`. Bằng chứng: `docs/slp_research/REVIEW_29.md`. Tôi đọc `agy/first.md` và `agy/review.md` trước khi lập phiếu, mốc chờ cuối là 22:50.
