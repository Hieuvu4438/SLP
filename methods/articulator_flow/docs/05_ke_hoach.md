# 5. Kế hoạch

Cập nhật 27/12/2026, 18:00. Mỗi lúc một tiến trình GPU, chạy lần lượt (máy đang chia với người khác). Quy tắc đầy đủ và giờ viết: `docs/caf_sign_improve/01_vong_nghien_cuu.md`.

## 5.1 Đích của đợt này

Một phương pháp, **một công thức train cho cả ba bộ**, không có phần nào phải biện hộ, và không thắng nhờ clip ngắn, động tác nhỏ hay ngón tay co lại. Công thức hiện tại là "ước lượng rồi vận chuyển", docs/02, mục 2.9.

| Hiện có trong `residual` | Vấn đề | Thay bằng | Vòng |
|---|---|---|---|
| Kho mẫu ký hiệu (bảng trung bình latent, ngưỡng 5 clip, bỏ clip đang học) | Dễ bị coi là truy hồi | Mạng tự viết dáng từ tên ký hiệu và độ chắc là từ đó được ký | 50, 51 |
| Qwen chạy sáu lần, lịch thô-đến-mịn, phản hồi 3D | Tốn, và nhiều phần thừa | Qwen ước lượng **một lần**, không có flow bên trong | 53, 71 |
| Chuyển động là trung bình: đúng nhưng xa người thật nhất trong mọi hệ | DTW không thấy, mắt thấy | Flow vận chuyển không được biết câu; giữ phần chậm của thân và tay | 70, 71 |
| Loss pha 2 của V23, khoảng 25 hệ số đặt tay | Không ai kiểm được từng hệ số | Một số hạng: sai số của bài toán, mỗi bàn tay chấm hai lần | 48c–48e, 66 |
| Khởi tạo từ V23 riêng từng bộ (sáu chặng train) | Khó giải thích | Checkpoint chung ba bộ, chỉ học flow matching | 49a |
| Loss độ dài 5 hệ số, rồi nhân hệ số riêng từng bộ | Độ dài bị ngắn khi train tiếp | Loss Poisson, không hệ số | 52b |
| Số bước cố định: 13,5 / 5,2 / 3,1 lượt qua dữ liệu | PHOENIX học quá, CSL và How2Sign học thiếu | 5 + 3 lượt cho mọi bộ, giữ trọng số tốt nhất trên câu train để riêng | 43, 72 |

## 5.2 Đã quyết định trong đợt này

| Câu hỏi | Trả lời | Vòng |
|---|---|---|
| Loss pha 2 | Chỉ sai số của bài toán, mỗi bàn tay chấm hai lần | 48e, 66 |
| Che bớt từ lúc học, dropout Qwen, dáng theo ký hiệu bên cạnh | Bỏ cả ba | 57–59 |
| Đích học không bị nhoè (`speed 0`) | **Nhận** | 65 |
| Số hạng giữ biên độ | Bỏ: mạng lách bằng cách buông tay ở hai đầu clip | 66 |
| Mạng phê bình | Bỏ: flow vận chuyển giống người hơn ở cùng giá DTW, và không phải học đối kháng | 64–71 |
| Báo ai ký lúc train | Không vào công thức chính (lợi 0,7 % loss trên PHOENIX, chưa thấy ở DTW) | 69 |
| Flow bên trong mạng ước lượng | Bỏ: cả hệ như nhau | 71 |
| Mức xin rõ `signed` | **Nhận**: nội dung +2 đến +5 điểm, DTW +0,02 đến +0,03 | 71 |
| Giữ phần chậm trên cả đường, mốc 0,7 Hz | **Nhận** | 71 |
| Cho mạng viết dáng học một mình trước (pha 0) | Bỏ: nội dung +2 đến +4,6 nhưng Body +0,11 đến +0,15 | 72 |

## 5.3 Đang chạy và trong hàng đợi

| Lượt | Để trả lời |
|---|---|
| Công thức trên How2Sign (5 + 3 lượt), rồi vận chuyển, rồi Uni-Sign | Công thức có dùng được khi 69 % số từ gần như không được ký không |
| Vận chuyển học tới nơi: tốc độ học giảm dần, 12.000 bước; chỉnh thẳng lần hai (PHOENIX) | Có gần người hơn ở cùng DTW không (vòng 73) |
| Công thức trên CSL (5 + 3 lượt, học từ đầu) | Phép so thứ hai của lịch học mới (vòng 72) |

## 5.4 Còn thiếu trước khi viết paper

1. Công thức chốt trên cả ba bộ, 3 seed mỗi bộ, học từ đầu; báo trung bình và độ lệch.
2. Ablation trên công thức chốt: không vận chuyển; flow được thấy bản ước lượng; vận chuyển hết (không giữ phần chậm); trộn ở cuối thay vì giữ; flow bên trong mạng ước lượng; mạng phê bình thay flow; không dáng ký hiệu (`anchor`), không neo (`plain`), không độ rõ; loss 25 hệ số của V23; không dùng checkpoint chung; đường cong theo mốc Hz.
3. Bảng chính: Body, Hand, **tỉ lệ độ dài**, nội dung (hình học, bộ đọc, SiCLIP, Uni-Sign), **FGD theo ba bộ chấm**, biên độ. Có các hàng: người ký khác, tư thế đứng yên, clip train.
4. Bảng "cùng độ dài, cùng biên độ" cho mọi hệ có đầu ra (`audit/fair.py`).
5. All (nói rõ định nghĩa), ρdiv và ρfaith của SEEL.
6. Video và ảnh theo phân vị cho cả ba bộ, chọn bằng quy tắc, không chọn tay.
7. Thời gian sinh (`audit/pace_of_use.py`, chạy khi GPU rảnh).
8. **Xin phép người dùng** trước khi chạy test, mỗi bộ một lần.

## 5.5 Điều không làm

- Không rút khung, không chỉnh độ dài theo DTW, không thu nhỏ động tác để hạ DTW.
- Không chọn seed trên test. Tinh chỉnh tham số để sau khi công thức đã chốt.
- Không quay lại các ý đã bác bỏ ở docs/03 nếu không có bằng chứng mới.
