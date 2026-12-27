# 5. Kế hoạch

Cập nhật 27/12/2026, 13:10. Mỗi lúc một tiến trình GPU, chạy lần lượt (máy đang chia ba với hai người khác, nên mỗi lượt lâu gấp 2–3 lần). Quy tắc đầy đủ và giờ viết: `docs/caf_sign_improve/01_vong_nghien_cuu.md`.

## 5.1 Đích của đợt này

Một phương pháp, **một công thức train cho cả ba bộ**, không có phần nào phải biện hộ, và không thắng nhờ clip ngắn, động tác nhỏ hay ngón tay co lại. Bản đủ là `form1`, mô tả ở docs/02, mục 2.8.

| Hiện có trong `residual` | Vấn đề | Thay bằng | Vòng |
|---|---|---|---|
| Kho mẫu ký hiệu (bảng trung bình latent, ngưỡng 5 clip, bỏ clip đang học) | Dễ bị coi là truy hồi | Mạng tự viết dáng từ tên ký hiệu và độ chắc là từ đó được ký, `--writes --tell-evidence` | 50, 51 |
| Qwen chạy sáu lần, lịch thô-đến-mịn | Lịch này thừa trên CSL (vòng 40); Qwen sáu lần tốn thời gian | Qwen phác một lần, flow bốn luồng hoàn thiện, `--cascade together` | 53, 55 |
| Loss pha 2 của V23, khoảng 25 hệ số đặt tay | Không ai kiểm được từng hệ số | Hai số hạng: sai số của bài toán với mỗi bàn tay chấm hai lần, và một mạng phê bình "có giống người không", `--loss shape --critic s` | 48c–48e, 64–68 |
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
| Mạng phê bình ở pha cuối (`--critic`) | Trên CSL: FGD 38,9 → 19,6, nội dung không mất, giá là DTW. Bản đơn giản nhất là đủ; học nhiều bước hơn, nhìn chuyển động làm mượt, lực 2 đều không hơn. **Giữ** | 64–64c |
| Số hạng cỡ (`--size 1`) | **Bỏ**: mạng lách bằng cách buông tay ở hai đầu clip (92 % clip PHOENIX) | 66 |
| Trộn trọng số hai mạng làm "núm chỉnh" | Chỉ được giữa một mạng và bản tinh chỉnh của nó; trộn hai mạng train riêng thì hỏng (PHOENIX, Body 4,80) | 66 |
| Chỉ học theo sai số, không phê bình | Không dùng: PHOENIX 4,478 / 6,136 nhưng tay cử động một nửa người thật, nội dung −5 điểm. Để làm hàng ablation | 68 |

## 5.3 Đang chạy và trong hàng đợi

| Lượt | Để trả lời |
|---|---|
| Pha 1 trên PHOENIX, mạng được báo ai ký (`--signers`) | Có học được bản phác tốt hơn không (vòng 69). Nếu có thì làm pha 2, rồi How2Sign |
| Pha 2 trên PHOENIX, phê bình lực 0,25 | Lực nào cho cả ba bộ (vòng 68) |
| Pha 1 rồi pha 2 trên How2Sign; pha 2 trên CSL với lực đã chọn | Công thức cuối trên cả ba bộ, 1 seed |
| Một mạng chung ba bộ, pha 1 | Học chung có lợi cho bộ nhỏ không (vòng 63) |
| Tắt từng phần của `residual`; `residual_more`; `residual_short` | Chỉ để hiểu bản đã báo cáo; chạy sau cùng |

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
