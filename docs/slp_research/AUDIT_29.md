# Kiểm tra chuyển hướng ngày 29/12/2026

**Quyết định** — dừng mở rộng gói W + E + even. Không có bằng chứng thắng ổn định trên ba đích. Giữ phát hiện nhịp 16 khung làm kiểm tra render. Không lấy ứng viên cũ hoặc mốc paper trên test làm tiêu chí tuning.

## Truy nguyên vòng lặp

- Phiếu 7 đặt BLEU-4 và FGD vào điều kiện quyết định, cho phép Hand trên How2Sign tăng 0,25 ở bảng cân bằng độ dài. Sau khi thấy ngưỡng 0,5% nhịp giả ở ngón trượt với 0,8%, phiếu 8 tách thêm chu kỳ 4. Phân tích này có ích để tìm nguồn lỗi, nhưng không thay thế kết luận ban đầu. Xem [nhật ký gốc, phiếu 7 và 8](../../methods/sign_residual_refine/docs/02_nhat_ky.md#L486).
- Phiếu 8 đổi cả lịch, nhãn bậc và tỷ lệ mẫu t=0 từ 40% xuống 35%. Thiết kế này chưa cô lập tác dụng của từng thay đổi. Với W, E, dùng 00, 10, 01, 11 ở cùng seed và lịch đã có trước khi quy công. Với `even`, nếu cần kết luận nhân quả, giữ xác suất t=0 và các biến gây nhiễu còn lại cố định. Không phát lại toàn bộ ma trận thí nghiệm.
- Runner cũ kiểm tra tiến trình thành công và đúng artifact, sau đó tự lấy job khác. Chín job sau CSL s1 chưa chạy được lưu tại `outputs/slp_research/review_20261229_205901/deferred.jsonl`. Đã đóng vòng cũ. [Runner mới](QUEUE.md) chạy một pilot có điều kiện và lưu phiếu trước train.
- Chỉ dẫn cũ và bộ nhớ còn đặt trọng tâm vào nội dung, thiếu SiCLIP trong `read_seed.sh`. Kiểm tra này dùng chính các dự đoán của run, tránh lẫn bảng độ dài cố định với tự sinh.

## Bảng ghép cặp trên validation

Số DTW lấy từ `metrics.json` của từng run. SiCLIP được chấm lại bằng [bộ chấm release trên CPU](BENCHMARKS.md), batch 45, cố định thứ tự. Tỷ lệ dài bằng tổng khung sinh chia tổng khung tham chiếu. PA-B fit toàn bộ khớp, PA-B12 fit 12 điểm thân trên. PA-H là Hands. Mỗi ô thứ hai trên CSL dùng cùng công thức ứng viên và cùng seed với đối chứng tương ứng.

| Bộ / seed | Hệ | Body ↓ | Hands ↓ | R@1 % ↑ | PA-B ↓ | PA-B12 ↓ | PA-H ↓ | Tỷ lệ dài |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PHOENIX / 1 | Residual | 4,724 | 6,221 | 75,14 | 5,315 | 4,185 | 1,266 | 1,003 |
| PHOENIX / 1 | t8_even | 4,697 | 6,180 | 77,07 | 5,282 | 4,152 | 1,277 | 1,004 |
| PHOENIX / 1 | t6_writes | 4,641 | 6,084 | 76,69 | 5,236 | 4,107 | 1,243 | 0,997 |
| CSL / 0 | Residual | 5,354 | 6,879 | 44,01 | 6,086 | 4,772 | 1,319 | 1,000 |
| CSL / 0 | t8_even | 5,366 | 6,949 | 45,40 | 6,122 | 4,792 | 1,330 | 0,996 |
| CSL / 1 | Residual | 5,373 | 6,903 | 44,85 | 6,104 | 4,790 | 1,325 | 1,008 |
| CSL / 1 | t7_cand | 5,434 | 7,010 | 44,75 | 6,187 | 4,850 | 1,337 | 1,014 |
| How2Sign / 1 | Residual | 6,391 | 8,914 | 34,79 | 7,134 | 5,695 | 2,112 | 0,991 |
| How2Sign / 1 | t8_even | 6,398 | 9,167 | 36,12 | 7,201 | 5,745 | 2,149 | 0,993 |

- **PHOENIX** có tín hiệu hình học mạnh nhất ở W đơn lẻ. Giảm 0,083 Body và 0,137 Hands so với seed 1. Tín hiệu này cần kiểm tra bằng seed mới và đối chứng độ dài. Chênh R@1 của W là +1,54 điểm, CI 95% [−2,22, +5,56]. Với gói t8 là +1,93 [−1,89, +5,39]. Không suy ra W luôn tốt hơn. How2Sign s1 W có Hands 8,956 so với 8,914.
- **CSL** có hai cặp seed. Gói mới làm Hands xấu đi ở cả hai, +0,071 và +0,107. R@1 thay đổi lần lượt +1,39 [−0,37, +3,07] và −0,09 [−2,59, +2,41]. Bản mới chưa đáng mở rộng.
- **How2Sign** tăng 0,253 Hands trong khi R@1 +1,34 [−1,39, +4,12]. Mức tăng nội dung trên bộ đọc khác không giải quyết được sự suy giảm hình học.
- Mọi CI nêu trên là bootstrap ghép cặp 5.000 lần theo nhóm truy hồi cố định. Chúng chưa bao gồm bất định do seed huấn luyện. Khoảng chứa 0 không chứng minh hai hệ tương đương. Seed PHOENIX s1 nạp lại checkpoint, nên xác nhận nguồn train khi tổng hợp nhiều seed. Chưa có kết luận mới về test hoặc SOTA.

Dữ liệu kiểm chứng đầy đủ ở `outputs/slp_research/review_20261229_205901/{phoenix,csl,csl_s1,how2sign}.json`. Mỗi file ghi lệnh, ID, đường dẫn run, hash scorer và dự đoán, số khung, kết quả truy hồi từng ID. PHOENIX 519, CSL 1.077, How2Sign 1.722 clip. [Phân biệt giao thức bài báo](BENCHMARKS.md).

## Kiểm tra chéo đầu và cuối clip

Dùng lại dữ liệu khớp của [kin.py](audit29/kin.py) cho cùng 383 clip PHOENIX val dài hơn 72 khung. So bốn khung đầu hoặc cuối với vùng giữa sau khi loại 32 khung mỗi đầu. Tách chi phí trên mỗi khung tham chiếu, số bước DTW trên khung và sai số trên mỗi cặp khung theo đường DTW. Lấy trung bình theo clip và hai tay rồi tính tỷ số so với vùng giữa.

| Residual s1 so với giữa clip | Chi phí / khung tham chiếu | Số bước / khung tham chiếu | Sai số / cặp khung |
|---|---:|---:|---:|
| Body, đầu | 1,41× | 1,26× | 1,17× |
| Body, cuối | 1,26× | 1,12× | 1,18× |
| Hands, đầu | 1,67× | 1,26× | 1,45× |
| Hands, cuối | 1,51× | 1,20× | 1,37× |

Hai thành phần đều thay đổi. Không nhân tỷ số của các trung bình để dựng lại tổng. Đây là quan sát hậu nghiệm trên một seed. Chưa biết lỗi do biên cắt, chuyển động trước/sau câu, codec, dãy ký hiệu hay khả năng suy ra từ text. Kiểm tra bằng can thiệp rẻ và ước lượng mức ảnh hưởng toàn clip trước khi thiết kế module. Tuyệt đối không cắt đầu/cuối để lấy điểm. Mã và số đầy đủ ở `outputs/slp_research/review_20261229_205901/boundary_check.py` và `boundary.json`.
