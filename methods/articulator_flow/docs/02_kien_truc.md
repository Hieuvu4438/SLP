# 2. Kiến trúc và cách train

> **Đọc phần nào?** Công thức hiện tại là mục **2.9**: *viết dáng → ước lượng → vận chuyển*. Các mục trước là những bước dẫn tới nó và nay là hàng ablation: 2.1–2.5 (phác rồi flow có điều kiện), 2.6 (`told`), 2.8 (`form1`). Mục 2.7 mô tả bản chạy Qwen sáu lần, nay là một hàng ablation. Bản đã báo cáo và đã chấm test là `residual` ([`methods/sign_residual_flow/`](../../sign_residual_flow/README.md)).

## 2.1 Toàn cảnh

```
Câu văn
  ▼
① Dãy ký hiệu (không gloss)               ký GÌ
  ▼
② Qwen3-0.6B đọc [câu | dãy ký hiệu]      ký LÚC NÀO: độ dài clip, độ dài từng ký hiệu
  ▼
③ Neo: mỗi token biết ký hiệu của mình và vị trí trong ký hiệu đó
  ▼
④ Qwen3-0.6B điền mọi token cùng lúc      BẢN PHÁC 128D + trạng thái
  ▼
⑤ Flow bốn luồng, 6 bước Euler ◄─┐        thân → cổ tay → bàn tay
  ▼                              │
⑥ Tư thế 3D của ước lượng ───────┘
  ▼
⑦ Bộ giải mã của V23 → SMPL-X 133 số mỗi khung
```

Qwen chạy hai lần cho mỗi câu (② và ④). V23 chạy phần vẽ của Qwen sáu lần. Chưa đo thời gian sinh thực tế.

## 2.2 Biểu diễn chuyển động

Một token = 4 khung hình = 128 số, chia bốn phần 32 số: thân + mặt, cổ tay, tay trái (dáng riêng), tay phải (dáng riêng). Codec lấy nguyên từ V23, đóng băng.

## 2.3 Từng module

**① Dãy ký hiệu.** PHOENIX, How2Sign: các từ mang nghĩa của câu. CSL: tên tự tìm từ chuyển động lặp lại, do 5 mBART train chéo đoán (mỗi câu train được đoán bởi mạng chưa thấy câu đó).
Hiện là tệp làm sẵn, **nằm ngoài mô hình này**, lấy từ `plan_render_refine`.

**② Thời lượng.** Qwen đọc hai chiều. Bộ đoán độ dài clip của V23, cộng một lớp nhỏ đoán log độ dài của từng ký hiệu.

**③ Neo theo ký hiệu.** Mỗi token được cộng thêm: trạng thái Qwen của ký hiệu chứa nó, vị trí trong ký hiệu (sóng sin/cos) và độ dài ký hiệu. Lớp ra khởi tạo bằng 0, nên lúc đầu mạng trùng V23.

**④ Bản phác.** Qwen nhận câu và các token trống đã gắn neo, xuất cùng lúc cho mọi token: bản phác `d` (128D) và trạng thái `h` (1024D).

**⑤ Flow bốn luồng** (`Articulators`, 23 triệu tham số, rộng 384, sâu 6). Mỗi luồng nhận 32 số đang có, 32 số bản phác, tư thế 3D, trạng thái `h` và đồng hồ riêng. Mỗi khối có:
1. Attention theo thời gian trong từng luồng.
2. Attention giữa bốn luồng ở cùng thời điểm.
3. Mạng truyền thẳng. Cả ba được điều khiển bằng AdaLN khởi tạo 0.

Đầu ra là *phần cần sửa* so với bản phác, khởi tạo bằng 0. Đây là **một** ODE trên cả 128 số, không phải bốn flow độc lập.

**⑥ Phản hồi 3D.** Ước lượng hiện tại được giải mã, dựng khung xương, rút 124 số: khớp thân, mốc cơ thể, hướng lòng bàn tay, dáng ngón, vận tốc cổ tay, mặt. Bước đầu đọc từ bản phác. Không có gradient qua kênh này.

## 2.4 Flow

- Xuất phát: `y₀ = d + 0,3 · ε`, `ε` là nhiễu mượt theo thời gian.
- Đích: latent của chuyển động thật `y₁`. Đường thẳng: `y_t = (1 − t) y₀ + t y₁`, mỗi luồng một `t`.
- Mạng đoán thẳng `x₁`; vận tốc `v = (x₁ − y) / (1 − t)`; bước Euler `y ← y + Δt · v`.

| Sau bước | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Thân + mặt | 0,35 | 0,65 | 0,85 | 0,95 | 0,98 | 1 |
| Cổ tay | 0,22 | 0,48 | 0,74 | 0,90 | 0,97 | 1 |
| Hai bàn tay | 0,16 | 0,36 | 0,64 | 0,85 | 0,95 | 1 |

Các số lấy từ lịch so le của V23, nơi chúng áp cho vị trí token chứ không cho bộ phận. **Chưa dò** số bước, độ lệch giữa các luồng, hay mức nhiễu 0,3.

**Vì sao không đi từ nhiễu.** Ở V23, nhiễu không ảnh hưởng tới đầu ra (docs/01, mục 1.2). Bản phác đã gần đích, và dựng 3D được ngay từ bước đầu. Cái giá: kém đa dạng, và bản phác chọn sai ký hiệu thì flow khó cứu.

**So với anchor / transition của V23.** V23 chốt trước mỗi token thứ tư (anchor), chốt sau các token còn lại (transition). Bản này bỏ thứ tự theo thời gian đó, thay bằng thứ tự theo bộ phận. Ghép cả hai là ý tưởng đang chờ (docs/05).

## 2.5 Train

Khởi tạo Qwen từ V23 của từng bộ dữ liệu; flow bốn luồng và neo từ đầu. AdamW, lr 9e-5 (Qwen) và 3e-4 (phần khác), EMA.

| Pha | Bước | Lô | Loss |
|---|---:|---:|---|
| 1. Căn giờ | 3.000 | 32 | Bản phác: MSE tới latent thật. Flow: MSE của `x₁` ở `t` ngẫu nhiên, 40 % số clip ở `t = 0`. Thêm loss độ dài clip và từng ký hiệu |
| 2. Chạy thật | 1.200 | 12 | Đủ sáu bước, chấm trên cơ thể 3D: soft-DTW (V23) + 0,12 × loss biên độ; giữ loss pha 1 với trọng số 0,3 |

Pha 2: một nửa số clip được cho xem dãy ký hiệu của bộ lập dãy chưa thấy câu đó (khi có), để quen với lỗi lúc sinh. Gradient của flow không chạy ngược vào bản phác ở pha 1.

**Biến thể chia việc (`--split`, đang thử).** Soft-DTW chỉ dạy bản phác; flow chỉ học theo pha 1 và không thấy trạng thái `h`, để nó chỉ vận chuyển bản phác tới chuyển động thật.

**Phần cứng.** Đo trên RTX 5880 Ada: CSL 61 phút, đỉnh 18 GB. Pha 2 tính lại từng bước ở lượt lan truyền ngược để vừa bộ nhớ.

## 2.6 Hướng đang theo: mẫu theo bằng chứng, và báo bằng chứng cho mạng (`told`)

```
Lúc chuẩn bị (chỉ clip train)
  mạng gióng, chưa thấy clip đó ──► z: từ này có thật sự được ký trong clip không?
        │                    │
        ▼                    ▼
  mẫu ký hiệu = trung bình    neo của ký hiệu + lớp nhúng của z
  có trọng số max(z, 0)²      (mạng biết từ nào được ký, từ nào bị bỏ)

Lúc sinh (chỉ câu văn)
  tay: hỏi z = 2 "ký rõ"  ·  thân: hỏi mức z thường gặp của từ đó
```

**Vấn đề nhắm tới.** Dãy ký hiệu lấy từ câu, nhưng người ký bỏ nhiều từ: khoảng 70 % số từ của How2Sign và 32–41 % của PHOENIX không có ký hiệu riêng trong clip. Đây là ước lượng có đối chứng (từ của câu khác trên cùng clip; nhật ký, vòng 56), thay cho cách đọc cũ "z < 1" vốn nói quá với PHOENIX. Mạng thấy dãy sai quá thường xuyên nên học cách không nghe dãy, và kéo mẫu ký hiệu về dáng chung chung.

| Thành phần | Cách làm |
|---|---|
| Bằng chứng z | (đỉnh gióng của từ trong clip − trung bình ở các clip không có từ đó) / độ lệch chuẩn. Gióng chéo 4 phần, chia theo video, bản tin hoặc câu; mạng gióng thứ k không thấy phần k |
| Mẫu ký hiệu | Mỗi lần dùng có trọng số `max(z, 0)² + 0,001`, chuẩn hoá về trung bình 1 cho mỗi ký hiệu; vẫn bỏ phần của chính clip đang học |
| Lớp nhúng z | MLP trên (z/3, (z/3)², có biết z hay không), cộng vào neo; lớp ra khởi tạo bằng 0. Lúc train giấu z ở 10 % số clip |
| Mức hỏi lúc sinh | Một số cho mọi từ, hoặc mức thường gặp của từ trong tập train cộng một hằng số (`usual+1.3`) |
| Thân như thường (`calm`) | Mỗi bước flow chạy hai lần; 32 số của thân, cổ, đầu lấy từ lần hỏi mức thường gặp, phần tay lấy từ lần hỏi z cao |

**Vì sao tách thân.** Hỏi z cao cho cả người thì mạng lấy luôn dáng người của các clip ký rõ. 84 % phần Body mất đi là do thân, cổ và xương đòn, không phải do tay.

**Chi phí.** Mỗi câu chạy Qwen gấp đôi so với `residual` khi bật `calm`. Chưa đo thời gian.

**Ranh giới công bằng.** z chỉ được tính trên clip train. Lúc sinh không có clip nào để đo z; con số đưa vào là một mức do ta chọn, đặt trên validation How2Sign và giữ nguyên cho bộ khác.

**Điểm đã có người làm.** Báo cho mạng độ tin cậy của điều kiện: [Coherence-Aware Diffusion](https://arxiv.org/abs/2405.20324). Xem docs/04.

## 2.7 Mạng tự viết dáng ký hiệu, bản Qwen sáu lần (`form`)

> Cập nhật 27/12/2026. Mã đã xong và có test; **chưa có điểm**. Đây là hàng ablation của mục 2.8.

```
Câu văn ──► dãy ký hiệu
  │            │
  │            ├──► ① NGƯỜI VIẾT DÁNG: tên ký hiệu + độ rõ z ──► dáng thường gặp, 6 nhịp × 128 số
  │            │                                                     │
  ▼            ▼                                                     ▼
② Qwen3-0.6B đọc [câu | dãy] ──► độ dài, và neo cho từng token    trải theo thời gian + nhiễu 0,3
  │                                      │                           │  = điểm xuất phát
  ▼                                      ▼                           ▼
③ Sáu bước: Qwen nhận [câu | trạng thái + neo + dáng + cơ thể 3D] ──► phần cần sửa cho câu này
  │                                                    ▲
  │                     cơ thể 3D của ước lượng ───────┘
  ▼
④ Bộ giải mã ──► SMPL-X 133 số mỗi khung
```

**Khác `residual` ở bốn chỗ**

| | `residual` | `form` | Vì sao |
|---|---|---|---|
| Dáng ký hiệu | Bảng trung bình latent của tập train, ngưỡng 5 clip, bỏ clip đang học | Một mạng nhỏ viết dáng từ tên (mảnh từ của Qwen + một vector riêng), học bằng bình phương tối thiểu | Không còn kho. Ký hiệu hiếm mượn được từ các tên gần nghĩa |
| Từ có được ký hay không | Không biết | Mạng viết dáng và neo đều được báo z; 10 % số clip bị giấu z | 32–41 % (PHOENIX) và khoảng 70 % (How2Sign) số từ không có ký hiệu riêng trong clip |
| Loss pha 2 | Loss của V23, khoảng 25 hệ số | Như mục 2.8 | Không còn hệ số đặt tay |
| Điểm bắt đầu | V23 của từng bộ (sáu chặng) | Bản học chung ba bộ chỉ bằng flow matching, chưa thấy loss DTW nào | Bỏ hai chặng riêng từng bộ |

**Người viết dáng.** `form = MLP(tên + MLP(z/3, (z/3)², có biết z))`, ra 6 × 128 số; lớp cuối khởi tạo bằng 0. Loss là MSE giữa dáng đã trải theo thời gian và latent thật, chỉ tính trên clip dùng dãy của chính nó. Flow nhận dáng này như đã cho: gradient của flow không sửa dáng.
Về lý thuyết, nghiệm của loss này là trung bình có điều kiện `E[chuyển động | tên, z]`. Vì vậy một mạng thay được ba thứ: bảng, cách cân mẫu theo z, và ngưỡng số clip.

**Lịch train.** Tính bằng số lượt qua dữ liệu để dùng chung cho mọi bộ: `--passes 5 2`.

| | Lượt qua dữ liệu | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|---:|
| Pha 1, flow matching, lô 32 | 5 | 1.108 bước | 2.875 | 4.834 |
| Pha 2, đủ sáu bước, lô 12 | 2 | 1.182 bước | 3.066 | 5.156 |

**Lúc sinh.** Chỉ có câu văn. z không đo được từ câu nên là một mức do ta chọn: "như thường" (trung bình của tên đó trên tập train) hoặc z = 2 cho tay và "như thường" cho thân. Cả hai mức đều được báo cáo.

**Bắt đầu từ bản chung ba bộ.** Bản đó chưa có kênh cơ thể 3D; kênh này bắt đầu với tác dụng bằng 0 và học trong hai pha trên.

## 2.8 Bước trước của công thức hiện tại: viết dáng, phác, hoàn thiện (`form1`)

> Viết 27/12/2026, 02:55; loss sửa lúc 03:56. Mã đã xong và có test; **chưa có điểm**. Quy tắc nhận: vòng 55 trong nhật ký, tóm tắt ở docs/05.

```
Câu văn ──► dãy ký hiệu
  │            │
  │            ├──► ① NGƯỜI VIẾT DÁNG: tên + độ rõ z ──► dáng thường gặp của ký hiệu, 6 nhịp × 128 số
  ▼            ▼                                              │ trải theo độ dài từng ký hiệu
② Qwen đọc [câu | dãy] ──► độ dài clip, độ dài từng ký hiệu ──┤
                                                              ▼
③ Qwen, MỘT lần ─────────► BẢN PHÁC = dáng đã trải + phần sửa cho câu này
                                                              │ + nhiễu 0,3
                                                              ▼
④ FLOW BỐN LUỒNG, sáu bước: thân + mặt | cổ tay | tay trái | tay phải
     ▲                                                        │
     └── cơ thể 3D dựng từ ước lượng sau mỗi bước ◄───────────┤
                                                              ▼
⑤ Bộ giải mã ──► SMPL-X 133 số mỗi khung
```

**Mỗi phần giải một việc**

| Phần | Việc | Bằng chứng hiện có |
|---|---|---|
| ① Người viết dáng | Ký hiệu trông thế nào, trung bình qua các người ký | Có dáng ký hiệu thì Hand giảm trên cả ba bộ (docs/03, 3.8). Mạng viết thay bảng: chờ điểm |
| z báo cho mạng | Từ nào trong câu thật sự được ký | How2Sign: bộ dịch bên ngoài chọn đúng câu 0,684 → 0,921 |
| ③ Bản phác một lần | Sửa dáng theo câu: chuyển tiếp, vị trí, hai tay phối hợp | Bản phác của `cascade_long` đứng một mình đã gần câu của mình nhất trong mọi bản (CSL, 3.8d) |
| ④ Flow có phản hồi 3D | Sửa sai lệch chỉ thấy được trên cơ thể 3D | Tắt phản hồi: Body +0,71, Hand +0,82 (CSL, 3.8f) |
| Một đồng hồ cho cả bốn luồng | Bỏ lịch thô-đến-mịn | Tắt lịch này ở `residual` không đổi điểm nào (3.8f) |

**Loss.** Pha 1 chỉ có bình phương tối thiểu trên latent: dáng, bản phác, flow, cộng độ dài. Pha 2 thêm hai số hạng, chấm cơ thể 3D sau đủ sáu bước (`--loss shape --size 1`, vòng 48e):

- **Sai số của bài toán, mỗi bàn tay chấm hai lần:** Body + ½ mỗi bàn tay, ba đường DTW riêng, đúng như DTW-JPE. Trên đường của mình, mỗi bàn tay được so một lần *như nhìn thấy* và một lần *sau khi xoay hai lòng bàn tay trùng nhau*. Lý do: học thẳng DTW-JPE thì mạng **gập ngón tay lại** ở những chỗ không chắc hướng lòng bàn tay (vòng 48); lần so thứ hai làm việc gập ngón không còn lợi.
- **Cỡ của động tác:** bình phương log tỉ số giữa độ trải của chuyển động sinh và thật trên cả clip, trung bình của sáu phần động. Lý do: mọi sai số khoảng cách đều thưởng cho động tác nhỏ lại khi không chắc (vòng 48, 48b). Số hạng này chỉ giữ *tổng lượng cử động*, còn sai số quyết định cử động đi đâu.

Hai số hạng đều ở đơn vị tự nhiên nên hệ số đặt là 1, chọn trước khi chạy. Loss của V23 (khoảng 25 hệ số) chạy từ cùng điểm xuất phát, làm hàng đối chứng (`form1_v23loss`); nếu loss mới không đạt thì dùng nó.
Đã thử và bỏ: trừ một phần sai số tới clip của câu khác (`--contrast`, vòng 48b); chỉ chấm từng bộ phận từ bộ phận mang nó (`--loss chain`, vòng 48c: ngón tay đúng hơn nhưng Hand kém 0,20).

**Không có hệ số riêng cho từng bộ.** Độ dài học bằng loss Poisson, nghiệm là trung bình nên tổng độ dài sinh ra bằng tổng độ dài thật. Lịch train tính bằng lượt qua dữ liệu (`--passes 10 1`). Khoảng 256 clip train được để riêng cùng mọi clip của câu đó; mỗi pha chuyển tiếp bộ trọng số tốt nhất trên các clip này (`--watch 256 --keep-best`), nên bộ nào học thuộc sớm thì tự dừng sớm. Validation của bộ dữ liệu không dùng để dừng.

**Bắt đầu từ** checkpoint học chung ba bộ bằng flow matching (chặng 2 của V23), chưa thấy loss DTW hay phản hồi 3D nào. Bộ giải mã và codec lấy từ V23, đóng băng.

**Ranh giới công bằng.** Lúc sinh chỉ có câu văn. Không có clip, latent hay độ dài thật nào được tra. Dáng ký hiệu do mạng tính ra từ tên, và mạng học trên tập train như mọi trọng số khác.

## 2.9 Công thức hiện tại: viết dáng, ước lượng, vận chuyển (`draft` + `transport`)

> Viết 27/12/2026, 17:00; sửa 21:20 (thân hỏi như thường, phần vận chuyển đã chốt, lý do chia theo Hz). Số liệu: docs/03, mục 3.13; nhật ký, vòng 70–80.

```
Câu văn ──► dãy ký hiệu
  │            │
  │            ├──► ① NGƯỜI VIẾT DÁNG: tên + độ rõ z ──► dáng thường gặp, 6 nhịp × 128 số
  ▼            ▼                                              │ trải theo độ dài từng ký hiệu
② Qwen đọc [câu | dãy] ──► độ dài clip, độ dài từng ký hiệu ──┤
                                                              ▼
③ Qwen, không ODE ───────► BẢN ƯỚC LƯỢNG = dáng đã trải + phần sửa cho câu này
                              (tay và bàn tay: hỏi ở mức ký rõ; thân, cổ, đầu: hỏi như thường)
                                                              │ + nhiễu 0,3
                                                              ▼
④ FLOW VẬN CHUYỂN (bốn luồng, 16 bước): chỉ thấy trạng thái của chính nó
     ▲   không thấy: câu, dãy ký hiệu, bản ước lượng          │
     └── sau mỗi bước, phần chậm hơn 0,7 Hz của thân + tay ◄──┤
         được đặt lại theo bản ước lượng                      ▼
⑤ Bộ giải mã ──► SMPL-X 133 số mỗi khung
```

**Ý chính.** Một mạng không thể vừa đúng vừa sống động. Học theo sai số thì nó cho ra *trung bình* của mọi chuyển động câu đó có thể có: đúng ký hiệu, nhưng nhỏ và mượt. Học để *lấy mẫu* một chuyển động thì sai số bình phương gấp đôi, và ký hiệu mất gần một nửa (đo được, đối chứng ở dưới). Nên tách thành hai việc: mạng ③ chỉ lo đúng, flow ④ chỉ lo giống người.

**Vì sao flow ④ không làm mất ký hiệu.** Nó không được biết mình đang ký câu nào, nên không thể vẽ ra một chuyển động khác cho câu đó. Thứ duy nhất nó học được là đường ngắn từ "chuyển động bị làm mờ" tới "chuyển động thật" quanh chỗ nó đang đứng.

| Phần | Việc | Đối chứng |
|---|---|---|
| ① Người viết dáng | Ký hiệu trông thế nào. Hỏi ở mức `signed`: độ chắc trung bình của chính tên đó ở những chỗ nó thật sự được ký (z > 2), tên hiếm dựa vào trung bình chung | Hỏi "như thường": nội dung thấp hơn 2–5 điểm (vòng 71) |
| Thân hỏi như thường | Độ rõ z được đo từ *tay*. Trên How2Sign clip rõ thường của một vài người ký, nên hỏi rõ thì mạng kéo luôn dáng đứng của họ vào. Thân không mang ký hiệu, nên luồng thân lấy từ lượt hỏi như thường | Hỏi rõ cả thân: How2Sign Body +0,39, hai bộ kia không khác (vòng 80) |
| ③ Ước lượng một lần | Một lượt Qwen cho mỗi mức hỏi, không ODE, không phản hồi 3D, không mạng phê bình | Bản có flow bên trong: cả hệ như nhau, nội dung bằng hoặc thấp hơn (vòng 71) |
| ④ Vận chuyển mù | Trả lại độ lớn, nhịp và hình tay của người thật | Cùng flow nhưng được thấy bản ước lượng: nội dung 37,5 → 22,2 % (vòng 70) |
| Mốc Hz | Phần chậm của tay là *tư thế và chỗ đứng của người ký*, câu không nói tới, nên giữ ở trung bình. Phần nhanh và ngón tay thì vận chuyển | Vận chuyển hết: Body +1,0 (vòng 70). Chỉ giữ tư thế trung bình của clip, vận chuyển mọi cử động nhanh lẫn chậm: biên độ gần bằng người thật (0,94 / 0,96) nhưng Body 5,29 thay vì 4,65 (vòng 73) |
| Giữ phần chậm trên cả đường | Phần nhanh và bàn tay đi cùng phần chậm thật sự được dùng | Chỉ trộn ở cuối: đắt hơn 0,01–0,04 ở cùng độ giống người (vòng 71) |

**Mạng của ④** (`transport.Carrier`): bốn luồng 32 số, rộng 384, sáu khối, mỗi khối có attention theo thời gian trong ±8 token (khoảng 1,3 giây mỗi bên; sáu khối chồng lên nhau nên cả mạng nhìn xa hơn thế), attention giữa bốn luồng cùng thời điểm, mạng truyền thẳng; điều khiển bằng thời điểm của flow. Đầu ra là vận tốc, khởi tạo bằng 0, nên lúc chưa học thì bản ước lượng giữ nguyên.

**Train, ba chặng nối tiếp, cùng một lịch cho cả ba bộ** (cấu hình mặc định, `config.yaml`)

| Chặng | Độ dài | Lô | Loss |
|---|---|---:|---|
| 1. Ước lượng trên latent | 5 lượt | 32 | MSE của bản ước lượng và của dáng; độ dài clip (Poisson) và độ dài từng ký hiệu |
| 2. Ước lượng trên cơ thể 3D | 3 lượt | 32 | Sai số của bài toán, mỗi bàn tay chấm thêm một lần sau khi xoay hai lòng bàn tay trùng nhau; giữ các loss của chặng 1 |
| 3. Vận chuyển | 4.000 bước, tốc độ học không đổi (12.000 bước, tốc độ học giảm dần, hay chỉnh thẳng đường lần hai đều không hơn: vòng 73) | 64 | Flow matching từ bản ước lượng của mạng đã đóng băng tới clip thật, trên cùng dòng thời gian |

Điểm bắt đầu của chặng 1: một checkpoint của V23 học trên tập train của cả ba bộ; mạng viết dáng và các phần mới bắt đầu từ ngẫu nhiên. Đã thử cho mạng viết dáng học một mình 3.000 bước trước chặng 1: nội dung tăng 2–4,6 điểm nhưng Body tăng 0,11–0,15, nên bỏ (vòng 72). Câu hỏi này *đang mở lại*: ở cùng tổng sai số, bản đó hơn khoảng 3 điểm nội dung (nhật ký, phần chẩn đoán ngày 27/12).

Chặng 1 và 2 giữ bộ trọng số có loss thấp nhất trên khoảng 256 clip train để riêng cùng mọi clip của các câu đó. Chặng 2 chỉ so loss của chuyển động, không so loss độ dài clip.

**Lúc sinh.** Ba lượt Qwen (đọc câu; ước lượng ở mức ký rõ; ước lượng như thường, chỉ lấy phần thân) và 31 lượt của mạng nhỏ ④. Chưa đo thời gian.

**Núm duy nhất** của công thức là mốc Hz: hạ mốc thì giống người hơn và sai số lớn hơn, không phải học lại. Một con số dùng chung cho ba bộ, chọn trên validation. Mọi điểm đều chấm ở độ dài clip tự nhiên.

**Vì sao chia theo Hz chứ không trộn đều.** Với sai số bình phương, đường tốt nhất từ bản chính xác tới bản giống thật là [đoạn thẳng nối hai bản](https://arxiv.org/abs/2107.02555): mọi khớp, mọi tốc độ đi cùng một phần đường. Điều đó giả định "giống thật" cũng được đo bằng sai số bình phương. Người xem lại nhìn *phần cử động bị thiếu ở từng dải so với người thật*. Khi đó phần đường phải đi ở tần số f là

    a(f) = m / (m + S(f)),    S(f) = phổ của chuyển động thật, tính bằng cm² sai số mỗi Hz

Phần chậm của cánh tay lớn và đắt nên để yên, phần nhanh nhỏ và rẻ nên chở. Đo trên clip train của cả ba bộ (`audit/water.py`): góc của ngón tay làm sai số đổi ít hơn góc của cánh tay cả nghìn lần, nên ngón tay được chở trọn; cánh tay qua điểm giữa (a = 0,5) ở 0,6–0,9 Hz với cùng một m. Hai quy tắc này đã được tìm ra bằng thử nghiệm trước khi có công thức. Ở cùng độ giống người, chia theo Hz thấp hơn trộn đều 0,45 Body và 0,17 Hand trên PHOENIX, 0,37 và 0,18 trên CSL.

![Mốc Hz so với trộn đều](figures/moc_hz_so_voi_tron_deu.png)

**Hạn chế nhìn thấy được.** Flow không biết câu, nên khi bản ước lượng của bàn tay nằm giữa hai dáng, nó có thể chọn sai dáng (PHOENIX clip 88: GUT thành dấu OK thay vì bàn tay phẳng). Tính trung bình thì nội dung không giảm.

**Ranh giới công bằng.** Như mục 2.8: lúc sinh chỉ có câu văn. Flow vận chuyển không tra kho chuyển động nào; nó là một mạng 22 triệu tham số học trên tập train.

**Cái giá của tính mới.** Ước lượng rồi vận chuyển đã có cho ảnh (PMRF). Phần có thể nhận và phần không được nhận: docs/04, mục 4.14.

