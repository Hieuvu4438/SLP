# Guided VAE: kiểm chứng SignJEPA dẫn hướng cho VAE (12/12/2026)

## Giả thuyết

- **H1.** SignJEPA học được ngữ nghĩa có ích, vượt pose thô và vượt encoder ngẫu nhiên cùng kiến trúc.
- **H2.** Codec SignJEPA (encoder đóng băng) mất chi tiết hình học mịn: ngón tay, chuyển động nhanh.
  AE/VAE học bằng tái tạo giữ được chi tiết đó.
- **H3.** VAE được căn chỉnh với SignJEPA (kiểu VA-VAE) giữ chi tiết của VAE và cấu trúc của SignJEPA,
  nên cho latent tốt hơn cho Flow Matching.

H3 chỉ có nghĩa nếu H1 hoặc H2 đứng vững. Bằng chứng có sẵn trước nghiên cứu này
(`outputs/morae_slp/ssl_ablation/table3_v3_seed0_reuse_20261204`, seed 0, dev):

| Codec | Tái tạo DTW-JPE tay (PHOENIX) | Probe gloss mAP, đặc trưng encoder 768 chiều | Probe gloss mAP, latent 64 chiều |
|---|---|---|---|
| SignJEPA | 1,765 | 0,274 | 0,196 |
| AE | 0,536 | 0,251 | 0,186 |
| VAE | 0,600 | 0,289 | 0,188 |
| Pose thô (133 chiều) | – | 0,199 | – |

H2 đã có dấu hiệu mạnh: codec SignJEPA tái tạo tay kém hơn AE khoảng 3,3 lần. H1 yếu: đặc trưng
SignJEPA không hơn encoder của VAE, và ở 64 chiều mọi codec ngang pose thô.

## Thiết kế

Chạy bằng `python -m configs.experiments.morae_slp.guided_vae --name <id>`; một tiến trình, từng
bước một, seed 0, chỉ dev.

| Bước | Nội dung | Câu hỏi |
|---|---|---|
| 0 | `representation_probe` trên encoder có sẵn: SignJEPA teacher, 3 encoder ngẫu nhiên, pose thô, encoder và latent của codec SignJEPA / AE / VAE | H1, H2 |
| 1 | Hai codec VAE có dẫn hướng trên hợp ba tập train: `vae_jepa` (căn với SignJEPA teacher), `vae_random` (căn với encoder ngẫu nhiên đóng băng) | H3 |
| 2 | Probe của hai codec mới cạnh VAE thường | H1, H2 cho codec mới |
| 3 | Flow Matching theo đúng công thức Table 3 trên PHOENIX, How2Sign, CSL-Daily; so với SignJEPA, AE, VAE đã lưu | H3 |

### Mất mát căn chỉnh (`alignment.py`, `method.align`)

Theo VA-VAE (CVPR 2025, Sec. 3.2), áp lên trung bình hậu nghiệm z_t của từng frame:

- `L_mcos = mean_t ReLU(1 - m1 - cos(W z_t, f_t))`.
- `L_mdms = mean_clip mean_{i,j} ReLU(|cos(W z_i, W z_j) - cos(f_i, f_j)| - m2)`, chỉ so
  các frame trong cùng một clip.
- VA-VAE dùng m1 = 0,5 và m2 = 0,25 cho ảnh. **Ở đây dùng m1 = m2 = 0** (xem bên dưới).
- `L = L_rec + 1e-4 KL + 0,1 * w_adaptive * (L_mcos + L_mdms)`, với
  `w_adaptive = ||∇L_rec|| / (||∇L_vf|| + 1e-4)` tại lớp đầu ra của compressor (lớp tạo latent).

f_t là đặc trưng sinh của guide: LN(tổng 4 block cuối), đúng đặc trưng mà codec SignJEPA đọc. Guide
và phép chiếu W chỉ dùng khi huấn luyện, không nằm trong `ae.pt`, nên bước flow nạp codec có dẫn
hướng giống hệt một VAE thường. Mọi giá trị khác của công thức codec trùng với VAE của Table 3
(script kiểm tra và từ chối chạy nếu khác).

### Đối chứng và cách đọc

| So sánh | Ý nghĩa |
|---|---|
| `vae_jepa` − `vae` | Tác dụng tổng của dẫn hướng |
| `vae_random` − `vae` | Tác dụng của căn chỉnh như một bộ điều chuẩn, không cần ngữ nghĩa |
| `vae_jepa` − `vae_random` | Phần đóng góp riêng của những gì SignJEPA đã học |
| `vae_jepa` − `jepa` | Có hơn SignRAE hiện tại không |

Chỉ khi `vae_jepa` tốt hơn cả `vae` và `vae_random` (khoảng tin cậy bootstrap theo cụm câu không
chứa 0) thì giả thuyết đầy đủ mới được ủng hộ. Nhiễu giữa seed ở JPE tay trên PHOENIX khoảng
0,08 (1,2 %); một seed nên chênh lệch nhỏ hơn mức đó chưa đủ để kết luận.

## Vì sao biên bằng 0 (phát hiện khi chạy lần đầu)

Lần chạy đầu dùng biên của VA-VAE (0,5 và 0,25). Sau khoảng 6.000 bước, hai mất mát hinge của codec
`vae_jepa` chỉ còn 4e-7 và 2e-5, tức là chúng không còn gradient: latent 64 chiều chứa pose đã thỏa
mọi biên. Đo trên 48 clip dev: với guide ngẫu nhiên, một phép chiếu **hằng số** đã gần thỏa hai biên
(hinge 0,001 và 0,07), vì đặc trưng của encoder ngẫu nhiên bị chi phối bởi một thành phần chung
(cosine trung bình giữa hai frame cùng clip là 0,70; với teacher SignJEPA là 0,24). Như vậy cả
dẫn hướng lẫn đối chứng ngẫu nhiên đều vô hiệu và kết quả "không khác biệt" sẽ không có ý nghĩa.
Job đó được dừng sau 1,2 giờ (log: `outputs/guided_vae_job/aborted_paper_margins_20261212.log`).
Lần chạy chính thức dùng biên 0, nên cosine và độ tương đồng luôn có gradient; trọng số tự cân bằng
giữ độ lớn của nó tỉ lệ với gradient tái tạo. Hệ quả cần kiểm: tái tạo của codec có dẫn hướng
không được kém hơn VAE thường đáng kể (bảng tái tạo trong `summary.json`).

## Giới hạn đã biết

- Một seed; kết quả chỉ trên dev.
- Không có nhánh căn với nhãn thật (oracle): gloss chỉ có ở mức câu, không có nhãn theo frame.
- Trọng số căn chỉnh lấy từ VA-VAE cho ảnh (0,1), chưa quét.
- Probe gloss đo nội dung mức câu (multi-label từ trung bình clip), chưa đo thứ tự hay hình tay.
