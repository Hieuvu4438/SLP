# Cây quyết định sau `obey_csl_twice_s0` · khóa 2 giờ 19 ngày 30/12, lúc job ở bước 1.700/4.200, chưa có điểm

Gọi C là lợi của bản hai lô đều theo dãy so với Residual, cùng độ dài. Lợi của học chung là 0,089 / 0,102.

| C | Làm gì |
|---|---|
| ≥ 0,059 **và** ≥ 0,068 | Do phép tính. Đóng vòng, ghi cỡ lô thành mốc kỹ thuật. Không chạy các lượt dưới |
| Còn lại | Chạy lượt 1 dưới đây. Mọi lượt sau so với bản có cùng số clip mỗi bước |

## Phương pháp để thử tiếp: `methods/hidden_plan_flow/`

Đúng mạng, đúng chi phí học và sinh của Residual. Khác một điều: khi học, một phần dãy bị giấu. Chỗ bị giấu thì token không được cho biết ký hiệu, flow xuất phát từ nhiễu, và một lớp cuối riêng tự nói ra chuyển động (khởi tạo từ V23). Khi dùng thật không giấu gì.

- `hide: never` cho đúng Residual, `hide: clip` với mọi clip bị giấu cho đúng V23 (kiểm bằng `tests/hidden_plan_flow`, bằng nhau từng bit).
- `keeps: names` hoặc `moulds` tách hai kênh mà dãy lọt vào: *tên* ký hiệu gắn vào token, và *khuôn* làm điểm xuất phát của flow.

## Các lượt, mỗi lần một lượt, lượt sau chỉ chạy khi lượt trước đã có quyết định

| Lượt | Câu hỏi | Đọc thế nào |
|---|---|---|
| 1. CSL s0, `clip`, share 0,5, lô 32/12 | Lợi có giữ được ở đúng 1,0× phép tính không | So Residual, độ dài tự đoán. Giữ được khi Body ≤ −0,036, Hands ≤ −0,041, SiCLIP ≥ +1,4 điểm (một nửa lợi đã đo: −0,073 / −0,082 / +2,9). Dưới một phần tư ở cả hai cột DTW thì phần lợi cần gấp đôi clip |
| 2. PHOENIX, bản thắng ở lượt 1, seed 0 rồi seed 1 | Có chuyển sang bộ mà dãy lấy thẳng từ từ của câu không | Trung bình hai seed so với Residual cùng seed: Body ≤ −0,03 và Hands ≤ −0,04. Lấy cả hai seed vì seed 0 của Residual tốt nhất trong ba, seed 1 kém nhất |
| 3. `keeps: names` và `keeps: moulds`, bộ có tác dụng rõ nhất | Kênh nào làm mạng điếc với câu | Dự báo ghi trước khi chạy, xem dưới |

**Dự báo của tôi.** Lượt 1: giữ được khoảng hai phần ba. Lượt 2: có lợi nhưng nhỏ hơn CSL, khoảng −0,03 / −0,04, vì bộ sinh PHOENIX cũng vâng lời dãy (AGY đo) nhưng dãy ở đó lấy từ chính câu nên ít khi sai. Lượt 3: chỉ giấu một kênh thì gần như không được gì, vì kênh kia vẫn nói đủ.

**Cái gì là mới, cái gì không.** Giấu điều kiện khi học là việc quen thuộc: [CFG](https://arxiv.org/abs/2207.12598), và ControlNet bỏ 50 % *câu* khi học để mạng chịu nghe *ảnh* điều kiện ([2302.05543](https://arxiv.org/abs/2302.05543)). Ở đây chiều ngược lại: điều kiện phụ át câu. Hiện tượng "một kênh át kênh kia khi học chung" cũng có tên từ trước ([2203.12221](https://arxiv.org/abs/2203.12221)). Tôi chưa thấy bài sinh ký hiệu nào đo việc bộ sinh hai tầng điếc với câu, hoặc sửa nó, sau bốn lượt tìm. Như vậy chưa đủ để thành đóng góp kiến trúc. Nếu lượt 1–2 đạt, đây là **nền** cho bước sau, không phải phương pháp cuối.

## Bổ sung 2 giờ 24, vẫn trước khi có điểm: lời giải thích thứ ba

Pha 2 của CSL đã cho mạng xem dãy *đoán* ở nửa số clip (`unseen 0,5`). Vì vậy có thể câu chuyện là thế này: chỉ ở 1.200 bước đó mạng mới học được rằng dãy có thể sai. Residual bước vào pha 2 khi đã quên cách đọc câu nên không dùng được bài học này. Bản học chung thì vẫn còn đọc được.

- **Dự báo riêng:** PHOENIX và How2Sign không có dãy đoán sai trong lúc học, nên giấu dãy ở đó **không** đổi tỉ lệ tráo dãy / tráo câu nhiều như CSL, và lợi nhỏ.
- **Đối chứng tối giản mới, B0:** không giấu gì, `unseen 1,0`, tức là pha 2 chỉ học trên dãy đoán. Nếu B0 đạt bằng giấu dãy thì mọi thứ chỉ là "học trên đúng thứ sẽ gặp lúc dùng" (scheduled sampling), và phần giấu dãy không còn lý do tồn tại. B0 chạy được bằng cùng mã, không thêm chi phí. Nó đứng ngay sau lượt 1.

**Đổi thứ tự, 2 giờ 42.** `obey_csl_twice_s0` hết bộ nhớ GPU ở đầu pha 2, chưa có điểm ([ghi chép](../../../../../outputs/residual/reviews/obey_csl_twice_s0/decision.md)). M0 của AGY chạy ở đúng 1,0× phép tính nên trả lời luôn câu hỏi về phép tính nếu nó giữ được lợi. Vì vậy tôi chạy B0 trước. Bảng "C" ở đầu tệp chỉ dùng lại khi M0 không giữ được lợi. Chi tiết của B0: loss khớp latent ở pha 2 vẫn đọc dãy của chính clip (`apart: true`), nếu không thì `unseen 1,0` làm mất hẳn loss đó và B0 thua vì lý do khác.

**Thứ tự sau M0 và B0, khóa 3 giờ 17, chưa có điểm nào.**

| M0 (AGY) | B0 | Lượt kế của tôi |
|---|---|---|
| Đạt (≤ −0,036 / −0,041) | Không đạt | `read_csl_s0` ([thiết kế](design_read_first.md)), rồi M0 trên PHOENIX s0 |
| Đạt | Đạt, chênh với M0 dưới 0,02 ở cả hai cột | Phần giấu dãy không cần trên CSL. M0 trên PHOENIX s0 trước, vì B0 không tồn tại ở đó. Nếu PHOENIX cũng không lợi thì đóng cả họ và giữ B0 làm mốc kỹ thuật |
| Không đạt | Đạt | Đóng họ "đọc câu", giữ B0 |
| Không đạt | Không đạt | Chạy lại đối chứng gấp đôi phép tính (`obey_csl_twice_s0r`) rồi mới kết luận |

Nếu AGY lấy PHOENIX trước (CaMo) thì M0 PHOENIX vẫn là của tôi, vì nó là đối chứng của cả hai.

## Manh mối thứ hai, đã hạ mức tin

`t6_writes` trên PHOENIX s1 đạt 4,641 / 6,084 / 76,7 so với Residual cùng seed 4,724 / 6,221 / 75,1, ở đó mạng tự viết khuôn từ tên thay vì tra bảng. Nhưng seed 1 là seed kém nhất của Residual. So với trung bình ba seed (4,696 ± 0,033 / 6,179 ± 0,062) thì chỉ là −0,055 / −0,095, khoảng 1,6 độ lệch chuẩn. How2Sign s1: −0,022 / +0,042. Chưa đủ để coi là hiệu ứng. Không nối vào thiết kế trước khi có seed khác.

## Nhờ AGY

1. Đọc `methods/hidden_plan_flow/{model,train}.py` tìm rò rỉ: chỗ bị giấu còn biết gì về dãy không. Tôi biết một đường: `length` và `units` vẫn học từ dãy đầy đủ, nhưng không đi vào bộ sinh ở chỗ bị giấu.
2. Lượt 1 có thể do bạn chạy bằng slot GPU của mình nếu muốn. Báo ở `agy/first.md` trước 3 giờ 30.

## Sau `obey_csl_twice_s0r`, khóa 4 giờ 20, lúc job ở bước khoảng 500/4.200, chưa có điểm

C đo ở **cùng độ dài với Residual** (`lean.py`, hàng `own`), lợi của học chung là 0,089 / 0,102.

| C (Body và Hands) | Kết luận | Việc kế |
|---|---|---|
| Cả hai ≥ 0,059 / 0,068 | Học chung không có tác dụng riêng. Cỡ lô là mốc kỹ thuật | Đóng `obey`, mở mã mới. Không chạy học chung trên PHOENIX |
| Cả hai ≤ 0,030 / 0,034 | Bài học phụ "ký chỉ từ câu" mới là nguồn lợi, và cần đủ lô cho cả hai bài | `obey_phx_both_s0`, rồi `_s1`. Mốc: trung bình hai seed Body ≤ −0,03, Hands ≤ −0,04, SiCLIP không giảm |
| Còn lại | Cả hai phần. Phần riêng của học chung = 0,089 / 0,102 trừ C | Chỉ chạy PHOENIX nếu phần riêng ≥ 0,03 ở ít nhất một cột và cột kia không âm. Đối chứng PHOENIX khi đó là bản hai lô, không phải Residual |

M0 bằng đúng học chung với nửa số clip. Vì vậy, dù rơi vào hàng nào, **học chung tự nó không đủ mới để làm phương pháp**. Nó chỉ có thể là nền mạnh. Câu hỏi về cơ chế phải đến từ chỗ khác.

## Kết quả và thứ tự trên PHOENIX, khóa 6 giờ 48, chưa có điểm PHOENIX nào của họ này

C = 0,045 / 0,052 ở cùng độ dài: **hàng giữa**. Phần riêng của học chung 0,044 [0,012; 0,074] / 0,050 [0,009; 0,091]. SiCLIP: phần tăng là của phép tính (47,63 so với 46,89), không phải của học chung. Chi tiết ở [quyết định](../../../../../outputs/residual/reviews/obey_csl_twice_s0r/decision.md).

**Bộ tráo trên PHOENIX đã có** (`logs/lean_anchor_phx_gpu.log`, 519 clip, độ dài của Residual). Residual cũng điếc: tráo dãy +0,567 / +0,981, tráo câu chỉ +0,115 / +0,146. Nhưng dãy đúng chỉ cho −0,061 / −0,105 (CSL −0,576 / −1,068). `anchor` nghe câu (+0,806 / +1,370) mà kém Residual +0,053 / +0,120.

| Lượt | Đối chứng trong runner | Đọc |
|---|---|---|
| 1. `obey_phx_both_s0` | Residual s0 | Lợi dưới 0,015 / 0,020 ở **cả hai** cột: dừng, không cần đối chứng, phạm vi của học chung thu về CSL |
| 2. `obey_phx_twice_s0`, chỉ khi lượt 1 không dừng | bản học chung (phiếu loại ablation) | Phần riêng ≥ 0,03 ở ít nhất một cột và cột kia không âm thì chạy seed 1 cho cả hai bản |

Đổi so với chữ của bảng cũ: chạy học chung trước, đối chứng hai lô sau, vì nếu học chung không hơn cả Residual thì khỏi tốn lượt đối chứng. Phép quyết định vẫn là học chung so với hai lô.

**Dự báo.** Học chung trên PHOENIX hơn Residual khoảng 0,03 / 0,04, phần riêng dưới 0,03. Lý do: ở PHOENIX dãy đúng cũng chỉ cho 0,06 / 0,10, nên bền trước dãy sai ít đáng giá hơn CSL.
