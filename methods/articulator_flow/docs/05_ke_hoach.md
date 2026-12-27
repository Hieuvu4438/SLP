# 5. Kế hoạch

Cập nhật 27/12/2026, 09:35. Mỗi lúc một tiến trình GPU, chạy lần lượt. Quy tắc đầy đủ và giờ viết: `docs/caf_sign_improve/01_vong_nghien_cuu.md`.

## 5.1 Đích của đợt này

Một phương pháp, **một công thức train cho cả ba bộ**, không có phần nào phải biện hộ, và không thắng nhờ clip ngắn, động tác nhỏ hay ngón tay co lại. Bản đủ là `form1`, mô tả ở docs/02, mục 2.8.

| Hiện có trong `residual` | Vấn đề | Thay bằng | Vòng |
|---|---|---|---|
| Kho mẫu ký hiệu (bảng trung bình latent, ngưỡng 5 clip, bỏ clip đang học) | Dễ bị coi là truy hồi | Mạng tự viết dáng từ tên ký hiệu và độ chắc là từ đó được ký, `--writes --tell-evidence` | 50, 51 |
| Qwen chạy sáu lần, lịch thô-đến-mịn | Lịch này thừa trên CSL (vòng 40); Qwen sáu lần tốn thời gian | Qwen phác một lần, flow bốn luồng hoàn thiện, `--cascade together` | 53, 55 |
| Loss pha 2 của V23, khoảng 25 hệ số đặt tay | Không ai kiểm được từng hệ số | Hai số hạng: sai số của bài toán với mỗi bàn tay chấm hai lần, và cỡ của động tác, `--loss shape --size 1` | 48c–48e |
| Khởi tạo từ V23 riêng từng bộ (sáu chặng train) | Khó giải thích | Checkpoint chung ba bộ, chỉ học flow matching | 49a |
| Loss độ dài 5 hệ số, rồi nhân hệ số riêng từng bộ | Độ dài bị ngắn khi train tiếp | Loss Poisson, không hệ số, `--clip-length poisson` | 52b |
| Số bước cố định: 13,5 / 5,2 / 3,1 lượt qua dữ liệu | PHOENIX học quá, CSL và How2Sign học thiếu | Theo lượt, tự dừng bằng loss trên câu train để riêng, `--passes --watch --keep-best` | 43, 53, 54 |

## 5.2 Đã quyết định trong đợt này

| Câu hỏi | Trả lời | Vòng |
|---|---|---|
| Loss pha 2 | Hai số hạng (sai số bài toán + cỡ) ngang bằng 25 hệ số của V23, biên độ tay phải tốt hơn. **Giữ hai số hạng** | 48e |
| `form1` trên CSL | 5,274 / 6,830: ngang `residual` về DTW, kém 1,8 điểm nội dung theo bộ đọc của ta, SiCLIP và chạm tay tốt hơn. Trượt sát vòng 55 | 55 |
| Dáng viết theo ký hiệu bên cạnh (`--beside`) | Bỏ: dáng đúng hơn nhưng bản phác không khá hơn | 58 |
| Che bớt từ lúc học (`--hide-words`), dropout Qwen (`--loose`) | Bỏ cả hai | 59, 57 |
| Đích học không bị nhoè (`--speed 0`) | Loss flow trên câu để riêng 0,371 → 0,364. **Nhận** | 65 |
| Mạng phê bình ở pha cuối (`--critic`) | Lực 0,5 trượt quy tắc (Body +0,15, Hand +0,29) nhưng nửa phần của nó giảm FGD 38,9 → 25,3 gần như không mất điểm. Đang có đối chứng | 64, 64b |

## 5.3 Đang chạy và trong hàng đợi

| Lượt | Để trả lời |
|---|---|
| `form1_more`, CSL: thêm 500 bước, không phê bình | Phần tăng nội dung và FGD có phải nhờ mạng phê bình không |
| `form1_critic2`, CSL: lực 2 | Có điểm nào của ta hơn SignNMFlow ở cả sai số lẫn độ giống người không |
| Pha 1 của `form1` trên PHOENIX (seed 1), rồi một mạng chung ba bộ | Học chung có lợi cho bộ nhỏ không (vòng 63); nếu có thì cả ba bộ dùng chung pha 1 |
| Pha 2 trên cả ba bộ, có mạng phê bình ở lực chọn được trên CSL | Công thức cuối, seed 0 |
| Tắt từng phần của `residual` trên PHOENIX và How2Sign; `residual_more`; `residual_short` | Chỉ để hiểu bản đã báo cáo; chạy sau cùng |

## 5.4 Còn thiếu trước khi viết paper

1. Công thức cuối trên cả ba bộ, ít nhất 3 seed, báo trung bình và độ lệch.
2. Bảng ablation bỏ từng phần của **công thức cuối**, gồm hàng không có dáng ký hiệu (`anchor`) và hàng không có neo (`plain`).
3. Tỉ lệ độ dài clip và biên độ cạnh mọi số DTW; bảng "cùng độ dài tự nhiên" cho các hệ có đầu ra; sai số trên mỗi cặp khung; sai số từng bộ phận; thước gần/xa. Các thước đi kèm nay có trong bộ chấm chính thức (`src/slp/evaluation/metrics.py`).
4. All (nói rõ định nghĩa), SiCLIP, dịch ngược, ρdiv và ρfaith. **FGD vào bảng chính**, kèm hình sai số – giống người của mọi hệ (docs/03, 3.12): đây là chỗ ta đang thua SignNMFlow và MaDiS.
5. Video và ảnh theo phân vị cho cả ba bộ, chọn bằng quy tắc, không chọn tay.
6. Bộ lập dãy chuyển vào `src/slp/` kèm test, để sinh được cho câu mới.
7. **Xin phép người dùng** trước khi chạy test.

## 5.5 Điều không làm

- Không rút khung, không chỉnh độ dài theo DTW, không thu nhỏ động tác để hạ DTW.
- Không chọn seed trên test. Tinh chỉnh tham số để sau khi công thức đã chốt.
- Không quay lại các ý đã bác bỏ ở docs/03 nếu không có bằng chứng mới.
