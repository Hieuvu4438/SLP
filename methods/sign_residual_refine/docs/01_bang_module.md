# Đường đi thật và bảng quyết định từng khối

Bảng sống, sửa sau mỗi quyết định. Lập 28/12/2026.

## Đường đi từ câu tới SMPL-X

```
HUẤN LUYỆN TRƯỚC (kế thừa V20–V23)                    LÚC SINH: chỉ có câu
 codec 3D 128 chiều, 4 khung/token  ────────────┐      câu
 V22: flow chung ba bộ, 16.000 bước             │       │  planner (có trước, học từ câu + dãy ký hiệu của tập train)
 V23: flow + rollout riêng từng bộ              │       ▼
        │ trọng số đầu                          │      dãy ký hiệu
        ▼                                       │       │
HỌC RESIDUAL                                    │       ▼  Qwen3-0.6B, lượt 1 đọc [câu | dãy]
 dãy ký hiệu của clip train                     │      độ dài clip, thời lượng từng ký hiệu
  + mốc thời gian (gióng cục bộ)                │       ▼
 bảng mẫu: trung bình latent, 6 pha,            │      neo: mỗi token biết mình thuộc ký hiệu nào, ở đâu trong đó
  bỏ clip đang học                              │      mẫu trải lên trục thời gian = src
 pha 1: 3.000 bước, khớp latent                 │       ▼  Qwen3-0.6B, lượt 2–7
 pha 2: 1.200 bước, chạy cả 6 bước,             │      flow 6 bước: src + 0,3·nhiễu → src + phần sửa
  soft-DTW trên thân 3D                         │        mỗi bước được xem thân 3D của ước lượng trước
                                                └────▶  codec giải mã → 133 số SMPL-X mỗi khung
```

Dãy ký hiệu không dùng gloss của người chú giải: PHOENIX và How2Sign lấy từ nội dung của câu, CSL lấy tên tự tìm. Chi phí: 7 lượt Qwen mỗi câu; học 0,9 giờ (CSL), 1,6 giờ (PHOENIX), 1,2 giờ (How2Sign), 17 GB, *chưa kể* V22, V23, codec và planner.

## Hai loại số

- **[D]** = độ dài mạng tự đoán, `scripts/run.py`: bảng phát triển.
- **[C]** = cùng độ dài V23, `audit/score.py`: chỉ để chẩn đoán. Không trộn hai loại trong một phép so.

Nội dung = tỷ lệ ký hiệu bộ đọc trên ba bộ nhận ra, %. Nếu không ghi khác thì mỗi số là một hạt giống.

## Bảng

| Khối | Loại | Bằng chứng đã có | Xếp loại bằng chứng | Nhiễu còn lại, điều chưa biết | Đối chứng tối giản | Kết luận hiện tại |
|---|---|---|---|---|---|---|
| Học tiếp từ V23 cùng ngân sách | kỹ thuật train | [C] V23 → `plain`: PHX 4,696/6,184 → 4,734/6,248; CSL 5,274/6,976 → 5,247/6,901; H2S 6,449/9,121 → 6,356/9,058. Nội dung +1,3 / +2,4 / – | dùng trực tiếp, 1 hạt giống | `plain` bỏ cả lexical phase của V23 | `plain` | không phải nguồn cải thiện chính; PHX còn kém đi |
| Dãy ký hiệu + neo + thời lượng | **đóng góp** | [C] `plain` → `anchor`: Hand −0,007 / −0,086 / −0,106; nội dung +8,0 / +10,9 / –. Tráo dãy thì mất nội dung | dùng trực tiếp, 1 hạt giống | lợi hình học trên PHX không thấy | `plain`, `anchor` | **giữ**: nguồn nội dung chính |
| Bảng mẫu làm đích trải, dự đoán tuyệt đối (`proto`) | thử nghiệm | [C] CSL 5,258/6,822, nội dung 35,4 (không hơn `anchor`) | dùng trực tiếp, chỉ CSL | – | `--absolute` | **loại** |
| Mẫu + dự đoán phần sửa | **đóng góp** | [C] `anchor` → `residual`: CSL 5,231/6,815 → 5,265/6,774, nội dung 35,5 → 45,2; PHX 4,723/6,241 → 4,680/6,134, 35,2 → 39,4; H2S 6,373/8,952 → 6,333/8,926 | dùng trực tiếp, 1 hạt giống; PHX hạt 1 kém hẳn (6,250) | cờ này đổi luôn khởi tạo bằng 0 của lớp cuối | `anchor` + khởi tạo bằng 0 | **giữ**; phần khởi tạo chưa tách |
| Mẫu có phải truy hồi không | nghi vấn | bỏ clip đang học; mạng nhỏ viết được mẫu ngang bảng (sai số 0,993 / 0,993 / 0,997 của bảng) | dùng trực tiếp (CPU, latent) | chưa thay trong Residual | mạng viết mẫu | có đường thoát nếu bị hỏi |
| **Flow matching + ODE** | kế thừa V23 | [D] PHOENIX hạt 1, cùng lịch: hồi quy lặp kém 0,283 / 0,444; hồi quy + nhiễu lúc train kém 0,060 / 0,183 và 3,2 điểm nội dung. CSL hạt 0, lịch cũ: ngang | dùng trực tiếp, 1 hạt giống mỗi bộ | V23 đã học trước bằng flow; số lượt mạng 2 so với 6 | `--estimator refine`, `--jitter 0.3` | **giữ** (phiếu 1 + 1b). Phần lớn lợi là nhiễu lúc train, phần còn lại ở bàn tay |
| Lặp + phản hồi 3D | kế thừa V23, rút gọn | [D] CSL học lại: một lượt kém `refine` +0,035 / +0,059; điểm bão hòa sau lượt thứ hai | dùng trực tiếp, 1 hạt giống | chưa tách phản hồi 3D khỏi phản hồi latent | `once` | **giữ** cùng flow, 6 bước |
| Lịch từng token so le | kế thừa V23 | gây nhịp giả 16 khung (ngón tay How2Sign 5–22 %, người thật 0); học lại không có lịch (phiếu 8): hết nhịp, Body / Hand How2Sign −0,05 / +0,04, PHOENIX 0,00 / −0,04, CSL +0,01 / +0,01, nội dung và FGD như cũ | dùng trực tiếp, 1 hạt mỗi bộ | phiếu 7 lặp ba hạt | `t8_even` | **bỏ** (`even=true`) |
| Soft-DTW + dynamics + envelope (pha 2) | kế thừa V23 | loss đúng bằng thước đo: CSL 5,156/6,633 nhưng nội dung 40,3, biên độ 0,65 | dùng trực tiếp | chưa bỏ từng loss | – | giữ nguyên khi chưa có giả thuyết |
| Báo từ nào được ký + mạng tự viết dáng, hỏi mức rõ | đề xuất, phiếu 3 và 5 | [D], chênh với Residual cùng hạt, ở cùng độ dài. H2S hai hạt: Body +0,02; +0,05, **Hand +0,21; +0,21**, MRR +0,15; +0,20, BLEU-4 +2,8; +3,2, FGD −50 %; −52 %. PHX hạt 1: −0,02 / −0,01, nội dung +4,5 điểm, FGD −25 %. CSL hạt 0: +0,01 / +0,07, nội dung −0,2, FGD −10 % | dùng trực tiếp, H2S 2 hạt giống, hai bộ kia 1 | đã tách trên H2S hạt 1 (phiếu 6): chỉ báo độ rõ được 56–68 % lợi, chỉ viết dáng −15 tới −2 %; PHX và CSL cần thêm hạt (phiếu 7) | `t6_writes`, `t6_sure` | **ứng viên**: thêm nội dung và FGD, không giảm DTW ở bộ nào; chờ người dùng về giá Hand ở How2Sign |
| Độ dài hai pha (lịch train) | kỹ thuật train | [D] 5 + 3 lượt dữ liệu thay cho 3.000 + 1.200 bước. PHX hạt 1 −0,068 / −0,122, hạt 0 −0,025 / −0,018 (chứa 0, không lặp lại); H2S hạt 0 +0,163 / +0,068 (trượt, tư thế nền kém đi); CSL hạt 0 +0,003 / +0,011 (ngang) | dùng trực tiếp | đổi cùng lúc hai pha và batch pha 2 | – | **giữ lịch gốc ở cả ba bộ** (phiếu 2, đóng) |
| Nhân tốc độ 1,092 / 1,058 | hiệu chỉnh độ dài | mạng đoán ngắn hơn thật; nhân để tổng độ dài khớp validation | – | – | – | giữ, báo tỷ lệ độ dài |

## Số ở độ dài tự đoán [D] (validation, hạt giống 0, chấm 28/12)

| Bản | Body | Hand | Nội dung (hai bộ đọc) | FGD (hai bộ đọc) | Biên độ cả clip T/P | Tỷ lệ độ dài | Run |
|---|---:|---:|---:|---:|---:|---:|---|
| PHOENIX `plain` | 4,725 | 6,231 | 27,6 / 27,9 | 176 / 150 | 0,90 / 0,81 | 1,008 | `own_length_plain/…222828` |
| PHOENIX `anchor` | 4,707 | 6,224 | 34,5 / 35,0 | 135 / 114 | 0,93 / 0,84 | 1,005 | `own_length_anchor/…222637` |
| **PHOENIX Residual** | **4,660** | **6,108** | 39,2 / 39,5 | 169 / 139 | 1,00 / 0,76 | 1,007 | mốc |
| CSL `anchor` | 5,301 | 6,893 | 35,9 / 36,2 | 56 / 46 | 1,01 / 0,78 | 0,997 | `own_length_anchor/…222302` |
| **CSL Residual** | **5,354** | **6,879** | 45,2 / 45,7 | 46 / 39 | 1,01 / 0,80 | 1,000 | mốc |
| **How2Sign Residual** | **6,379** | **8,969** | – | 211 / 226 | 1,02 / 0,89 | 0,997 | mốc |

Đọc: neo là nguồn nội dung lớn nhất (PHOENIX +6,9 điểm so với `plain`, trong khi Body và Hand gần như không đổi). Mẫu + phần sửa thêm 4,8 điểm và Hand −0,116 [−0,170; −0,061] trên PHOENIX; trên CSL thêm 9,3 điểm nhưng Body **kém đi 0,053** [0,025; 0,081] và Hand không đổi. Vậy trên CSL mẫu mua nội dung, không mua DTW. Checkpoint `plain` của CSL đã xóa từ trước, chỉ còn số [C].

## Lỗi của Residual, xếp theo phần còn có thể sửa

| Lỗi | Bằng chứng | Có sửa được từ câu không |
|---|---|---|
| Sai hoặc thiếu ký hiệu | nội dung khoảng 40–45 %; dãy ký hiệu thật (chỉ chẩn đoán) đưa CSL xuống 4,693/5,721, nội dung 74 % | một phần: planner thêm 2 điểm F1 mỗi lần gấp đôi dữ liệu |
| Chuyển động nhỏ và mờ | biên độ tay phải 0,72 / 0,67 / 0,48 người thật; FGD 170 / 46 / 212, SignNMFlow 51 / 13 / 50 | có, nhưng cho tới nay luôn đổi bằng DTW: Hand +0,2 |
| Tên không quyết định động tác | tên giải thích 30 % latent trên CSL, 6 % PHX, 3,5 % H2S; hơn nửa số từ của PHX và H2S không được ký | một phần (`told`) |
| Tư thế nền theo người ký | biết đúng người ký đáng 0,45/0,44 | không: câu không nói ai ký |
| Phụ thuộc hạt giống, PHX | Hand 6,134 và 6,250 | có: công thức train |
