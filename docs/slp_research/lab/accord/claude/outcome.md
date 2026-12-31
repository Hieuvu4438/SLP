# Kết quả `accord_csl_s0r` (CSL, seed 0, validation)

30/12/2026, 1 giờ 53. Viết sau khi `agy/blind.md` đã ghi xong (1 giờ 48) và khóa đã mở.

**Tệp:** run `outputs/runs/accord_csl_s0r/accord_flow/seed0_20261230-001615-554910`; so ba cột `outputs/residual/reviews/accord_csl_s0r/comparison.json`; đo từng cách đọc `outputs/slp_research/review29/logs/after_accord_csl_s0r.modes.log`; khóa video `outputs/slp_review/accord_csl_s0r/key.json` (`verify_panel.py` khớp).

## 1. Ba cột chính, độ dài tự đoán

| | Body ↓ | Hands ↓ | SiCLIP R@1 ↑ | PA Body ↓ | PA Hands ↓ | Tỉ lệ độ dài |
|---|---:|---:|---:|---:|---:|---:|
| Residual s0 | 5,354 | 6,879 | 44,01 | 6,086 | 1,319 | 1,000 |
| `accord_csl_s0r` | **5,265** | **6,820** | **47,35** | **5,990** | 1,327 | 1,010 |
| Chênh | −0,089 | −0,059 | +3,34 [0,84; 5,83] | −0,096 | +0,008 | |
| Ngưỡng đã khóa | ≤ −0,06 | ≤ −0,04 | ≥ −1,5 | | | |

Công thức Residual chạy lại trên CSL cho 5,348 tới 5,373 Body và 6,879 tới 6,903 Hands (bốn lượt, hai seed). Mức giảm lớn hơn nhiều so với dao động đó, nhưng mới có một seed của mạng mới. PA Hands không tốt lên.

## 2. Bên trong mạng, cùng độ dài với Residual

| | Body | Hands | Biên độ cổ tay | Nhịp cổ tay | Cùng biên độ với Residual |
|---|---:|---:|---:|---:|---:|
| Residual | 5,354 | 6,879 | 0,951 | 0,73 | |
| `plan` một mình | 5,266 | **6,776** | 0,931 | 0,75 | **−0,079 / −0,096** (± 0,028 / 0,037) |
| `words` một mình | 5,286 | 6,895 | 0,923 | 0,71 | −0,052 / +0,032 |
| Đồng thuận phần chậm, mỗi bước (bản chính) | 5,249 | 6,789 | 0,928 | 0,74 | −0,091 / −0,072 |
| Đồng thuận mọi tần số | 5,240 | 6,786 | 0,917 | 0,72 | −0,093 / −0,063 |
| Đồng thuận ở cuối | 5,255 | 6,819 | 0,901 | 0,70 | −0,061 / +0,014 |
| `words` từ nhiễu riêng | 5,251 | 6,792 | 0,928 | 0,74 | −0,089 / −0,070 |
| `plan` hai lần, hai nhiễu | 5,265 | 6,776 | 0,931 | 0,75 | −0,080 / −0,096 |

**Đồng thuận thêm được −0,016 ± 0,012 Body và làm Hands xấu +0,013 ± 0,017 so với `plan` một mình.** Mốc bác bỏ đã khóa là Body yếu hơn −0,03. Vậy **claim "một mạng giữ hai cách đọc độc lập rồi đồng thuận" bị bác**.

Phần lợi nằm ở chỗ khác. Chỉ vì học *cạnh* cách đọc `words`, cách đọc `plan` tốt lên −0,089 / −0,102, gần như không ký nhỏ đi. `words` cũng hơn hẳn V23 (5,286 / 6,895 so với 5,368 / 7,088).

Nhiễu ban đầu không đổi gì ở cách đọc `plan`: hai nhiễu cho chênh 0,001. Mạng này thực chất cho một đáp án duy nhất với mỗi câu.

## 3. Clip mù (AGY, chín câu)

Sau khi mở khóa: Residual thắng 3 (clip 2, 3, 8), bản mới thắng 2 (4, 9), hòa 4 (1, 5, 6, 7), trong đó nghiêng nhẹ về Residual ở 1, 5, 7 và về bản mới ở 6. **Không có bằng chứng bản mới đẹp hơn.** Không thấy lỗi ở khung đầu, khung cuối, không đâm xuyên thân. Chưa ai xem được chuyển động liên tục 25 khung/giây.

## 4. Điều chưa biết

1. Mỗi bước học dùng gấp đôi số clip và gấp đôi phép tính. Lợi có thể chỉ đến từ đó. Loss train của `plan` cũng thấp hơn Residual (0,327 so với 0,348 ở bước 3.000).
2. Một seed, một bộ.
3. Vì sao SiCLIP tăng: chưa tách theo cách đọc.

## 5. Bổ sung 2 giờ 15

**`plan` một mình, độ dài tự đoán, đúng chi phí của Residual:** Body 5,281 (−0,073), Hands 6,797 (−0,082), SiCLIP 46,89 (+2,88 điểm), tỉ lệ độ dài 1,010. Điểm 3 ở mục trên đã rõ: phần lớn mức tăng SiCLIP cũng đến từ học chung.

**Lợi nằm ở câu nào** (`gain_where.py`, bốn nhóm theo phần ký hiệu đúng trong dãy, Body / Hands so với Residual):

| Phần đúng | 0,28 | 0,42 | 0,56 | 0,78 |
|---|---:|---:|---:|---:|
| `plan` một mình | −0,145 / −0,214 | −0,166 / −0,191 | −0,079 / −0,126 | −0,012 / +0,052 |
| `words` một mình | −0,194 / −0,231 | −0,157 / −0,116 | −0,075 / −0,028 | +0,082 / +0,315 |
| Residual seed 1 (mốc nhiễu) | +0,022 / +0,042 | +0,032 / +0,046 | +0,024 / −0,002 | +0,003 / +0,025 |

Một seed khác của cùng công thức không có dốc này, nên đây không phải việc câu khó thì dễ giảm hơn.

**Mạng dựa vào đâu:** bảng tráo câu, tráo dãy ở [BRIEF vòng obey](../../obey/BRIEF.md).
