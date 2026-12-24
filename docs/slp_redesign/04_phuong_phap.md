# Phương pháp: Lập kế hoạch → Vẽ → Vận chuyển

Viết ngày 23/12/2026, sửa ngày 24/12/2026. Tên tạm: **Plan–Render–Refine (PRR)**. Mã nguồn: `methods/plan_render_refine/`, viết mới hoàn toàn, không kế thừa V23.
Cơ sở: [chẩn đoán](01_chan_doan_tung_bo_phan.md), [tổng quan tài liệu](02_tong_quan_tai_lieu.md), [thí nghiệm](03_thi_nghiem.md).

## 0. Tóm tắt

Các hệ thống đi thẳng text → chuyển động mà chúng tôi đo đều dừng ở 13–33% số dấu đọc được, dù dùng token, latent hay flow. Lý do: mạng phải tự tìm ra *ký dấu gì, lúc nào, theo dáng của ai* từ vài nghìn câu. PRR tách các câu hỏi đó ra:

1. **Dấu nào có trong clip:** tên dấu lấy từ chính câu văn và chuyển động. **Không đọc gloss.**
2. **Câu mới ký gì, bao lâu:** một chuỗi tên dấu có thời lượng (kế hoạch).
3. **Vẽ thế nào:** mạng hồi quy đặt từng dấu đúng vào khung của nó.
4. **Làm cho giống thật:** một flow *vận chuyển* bản vẽ sang chuyển động thật. Nó không được biết câu, nên không thể đổi nội dung. Chỉ phần cử động nhanh của nó được dùng.

Text không cho biết hết mọi thứ. Lỗi "co về trung bình" sinh ra khi mọi điều chưa biết đều bị xử lý như nhau. PRR xử lý từng loại theo đúng bản chất của nó:

| Điều text không cho biết | Bản chất | Cách xử lý |
|---|---|---|
| Dáng người ký, chỗ đặt tay chính xác: cử động **chậm** | liên tục, câu chỉ cho biết một phần | **lấy trung bình** qua các người ký, rồi giữ nguyên |
| Hình bàn tay, tay đang ký hay nghỉ, hai tay có gặp nhau không | rời rạc | **chọn** một khả năng; trung bình của hai hình tay là một bàn tay không ai dùng, trung bình của hai chỗ gặp nhau là chỗ hai tay không gặp |
| Nét cử động **nhanh** mà phép trung bình làm mất | thuộc về phân phối, không thuộc về câu | **vận chuyển** sang phân phối chuyển động thật, không lấy mẫu |

*Bảng kết quả được điền khi ba lần chạy cuối xong (đang chạy, 24/12). Số của các lần thử: [thí nghiệm](03_thi_nghiem.md).*

## 1. Sơ đồ

```mermaid
flowchart TB
  subgraph HL[Chỉ lúc huấn luyện]
    direction LR
    V[Câu + chuyển động train] --> N[Đặt tên dấu<br/>từ của câu, hoặc bộ đọc CTC ⇄ bảng dịch]
    N -->|chuỗi tên| W[Căn dấu vào khung]
  end
  N -.->|dạy| P
  W -.->|dạy| R
  T[Câu văn] --> L[Độ dài clip<br/>hồi quy ridge]
  T --> P[Bộ lập kế hoạch<br/>từ có nghĩa của câu, hoặc mBART × 5]
  T -->|nghĩa của từng từ| E
  P -->|chuỗi dấu| E[Mã hoá kế hoạch<br/>3 tầng transformer]
  S[Người ký] --> E
  E -->|thời lượng| A[Trải lên trục thời gian<br/>khung nào thuộc dấu nào]
  L --> A
  A --> R[Bộ vẽ × 2<br/>8 tầng transformer, hồi quy]
  R --> O1[tư thế ký, tư thế nghỉ] --> M1[TRUNG BÌNH qua người ký và hai bộ vẽ<br/>+ trả lại biên độ]
  R --> O2[xác suất tay nghỉ] --> M2[CHỌN ký hay nghỉ từng khung]
  R --> O3[xác suất 64 hình bàn tay] --> M3[CHỌN hình tay]
  M1 & M2 & M3 --> MU[bản vẽ μ]
  MU --> F[Flow không biết câu: VẬN CHUYỂN<br/>mạng 1: thân, tay, mặt · mạng 2: ngón]
  F -->|phần nhanh hơn 1 Hz, và cả ngón tay, mặt| X[Chuyển động SMPL-X 133 chiều]
  MU -->|phần chậm hơn 1 Hz| X
  F -.->|chỗ hai tay gặp nhau: cả phần chậm| X
```

## 2. Các thành phần

### 2.1 Biểu diễn chuyển động

- Dùng thẳng vector 133 chiều của SOKE (10 khớp thân, 15 khớp mỗi bàn tay, hàm, biểu cảm), đã chuẩn hoá. **Không có autoencoder, không token.**
- Forward kinematics tính vị trí khớp trong lúc huấn luyện; loss đặt trên cả góc và vị trí.
- *Vì sao:* trong mọi thí nghiệm nội bộ, đổi latent (AE, VAE, JEPA) không đổi nội dung. Khi điều kiện đã khớp thời gian, pose thô và latent liên tục cho kết quả ngang nhau trong tài liệu, mà pose thô cho phép đặt loss trực tiếp lên khớp và giữ nguyên bàn tay.

### 2.2 Tên dấu, không cần gloss

Kế hoạch cần tên cho từng dấu. Lấy tên ở đâu là do dữ liệu train quyết định:

| Dữ liệu | Clip cho mỗi câu | Tên dấu |
|---|---:|---|
| PHOENIX, How2Sign | 1,0 | **từ có nghĩa của câu**, theo thứ tự nói (bỏ hư từ theo danh sách chung) |
| CSL-Daily | 2,8 | **gloss do dữ liệu tự viết**: nhiều người ký cùng một câu nên clip này xác nhận được clip kia |

Luật: trung bình từ hai clip trở lên cho mỗi câu thì tự viết gloss.

**Tự viết gloss** (`names.py`). Hai mô hình dạy lẫn nhau theo vòng:

1. **Bộ đọc** (CTC, ngữ cảnh 1,3 giây): chuyển động → tên dấu. Nhãn ban đầu là các từ có nghĩa của câu. Clip luôn được đọc bởi một bộ đọc chưa từng thấy câu đó.
2. **Bảng dịch** $t(v\mid u)$: xác suất dấu tên $v$ được ký khi câu có từ $u$ (IBM model 1; tiên nghiệm là chính từ đó, rồi tới các từ mà mô hình ngôn ngữ thấy gần nghĩa). Khi đọc một câu, bằng chứng do chính câu đó đóng góp bị loại ra.
3. **Viết lại gloss** của mỗi câu bằng chuỗi tên $y$ có điểm cao nhất, cộng trên mọi clip $x$ của câu:

$$\log p_\text{đọc}(y\mid x)+\sum_{v\in y}\log\frac{p(v\mid \text{câu})}{p(v)}$$

4. **Gộp tên:** hai tên cùng sáng lên ở những khung hình giống nhau là một dấu; tên hiếm nhập vào tên phổ biến hơn.

Nhờ vậy một từ có thể bị bỏ (không ký), đổi sang từ phổ biến hơn ký giống nó, hay đổi chỗ; và có thể thêm một dấu mà không từ nào nói tới.

Các mức phải chọn đều chọn được mà không cần gloss:

- *Dễ dãi tới đâu khi viết tên:* tìm được nhiều nhất các từ của đúng câu, đồng thời ít nhất các từ của một câu khác.
- *Dừng khi nào:* cho một clip lạ, câu của nó phải được nhận ra giữa 256 câu. Vòng nào không làm phép nhận ra này tốt hơn thì bỏ, lấy lại tên của vòng trước. Nếu ngay vòng đầu đã không lợi, kế hoạch dùng thẳng từ của câu.
- *Hai dấu gần nhau tới đâu:* cách nhau ít nhất 8 khung (khoảng 0,3 giây), vì một dấu cần chừng đó thời gian.

Sau bước này, mọi phần còn lại chạy **y như khi có gloss của người ghi**. Bản có gloss (dòng phụ trong bảng) chỉ khác ở chỗ tên dấu lấy từ người ghi.

### 2.3 Căn dấu vào khung (chỉ trên train)

- Bộ đọc CTC học trên toàn bộ train với tên dấu đã chốt. Căn chỉnh cưỡng bức cho biết mỗi dấu nằm ở khung nào.
- Phần đứng yên đầu và cuối clip là hai "dấu" riêng, để mạng học cả tư thế nghỉ.
- Bộ đọc này không bao giờ dùng để chấm điểm hay làm phần thưởng.

### 2.4 Độ dài clip

Hồi quy ridge từ trạng thái trung bình của mBART và số từ. Tổng độ dài so với thật: 1,02 / 0,98 / 1,02 trên ba bộ dữ liệu, ngang bộ đoán của V23. Độ dài đúng là điều kiện để DTW không ăn gian.

### 2.5 Bộ lập kế hoạch

- **Kế hoạch bằng từ của câu:** lọc hư từ là xong, không cần mô hình.
- **Kế hoạch bằng gloss tự viết (CSL) hay gloss thật (dòng phụ):** mBART, đầu ra là **cả dấu** (vector khởi tạo từ các mảnh từ của tên). Mỗi vị trí vì thế có xác suất trên toàn kho dấu.
- **Chia 5 phần:** mỗi câu train được lập kế hoạch bởi mô hình chưa từng thấy câu đó. Bộ vẽ nhờ vậy học trên đúng loại lỗi sẽ gặp lúc test.
- Lúc test, năm mô hình bỏ phiếu trong cùng một lần beam search.

### 2.6 Bộ vẽ

- **Đầu vào mỗi khung** = vector dấu của khung đó (sau 3 tầng transformer trên kế hoạch) + vị trí của khung bên trong dấu. Mạng không phải tự tìm dấu nào ứng với khung nào.
- **Nghĩa của dấu:** mỗi dấu nhận thêm trạng thái mBART của từ đòi nó trong câu; 15% số tên bị che khi huấn luyện để mạng buộc phải dùng nghĩa. Dấu có dưới 5 clip không có vector riêng, chỉ có nghĩa. Mạng còn đọc cả câu bằng cross-attention.
- **Thân mạng:** tích chập giảm nửa tốc độ khung → 8 tầng transformer 512 chiều (vị trí quay RoPE, người ký đi vào qua AdaLN) → tăng lại. Thân, hai tay và mặt chung một mạng nên phối hợp được với nhau.
- **Mỗi cánh tay có hai trạng thái:** tư thế ký, tư thế nghỉ, và xác suất nghỉ. Giống hữu thanh / vô thanh trong tiếng nói. Trung bình của hai trạng thái là cánh tay lơ lửng nên không bao giờ được làm mục tiêu.
- **Hình bàn tay** có thêm một đầu ra riêng: xác suất của 64 hình tay cho mỗi tay. Bảng 64 hình lấy bằng k-means từ vị trí các khớp ngón nhìn từ lòng bàn tay trên clip train; mỗi hình là ngón tay của một khung thật.
- **Người ký** là một vector riêng; 15% số lần huấn luyện bị che. Mã người ký của clip train lấy từ tên clip / chú thích của bộ dữ liệu, **không** dùng lúc sinh.

### 2.7 Loss của bộ vẽ

So sánh dọc **đường DTW tối ưu**, một đường cho thân, một đường cho mỗi bàn tay (đúng ba đường mà thước đo dùng):

| Loss | Nội dung | Hệ số |
|---|---|---:|
| Góc | Smooth-L1 trên góc quay, mỗi tư thế chỉ học từ khung thuộc trạng thái của nó | 1 |
| Khớp | khoảng cách vị trí khớp sau forward kinematics (thân ×10, mỗi tay ×5, mét) | 1 |
| Chọn trạng thái | chi phí kỳ vọng nếu chọn ký hay nghỉ | 1 |
| Vận tốc | vận tốc khớp | 1 |
| Trạng thái | cross-entropy "có tay / không có tay" | 0,1 |
| Hình bàn tay | cross-entropy trên 64 hình | 0,2 |
| Thời lượng | Smooth-L1 trên log thời lượng | 0,2 |

Đường DTW bỏ qua xê dịch nhỏ về thời gian, nên mạng không phải trung bình hoá các bản ký lệch nhịp nhau.

### 2.8 Từ đầu ra của mạng đến bản vẽ

1. **Lấy trung bình qua người ký và hai bộ vẽ.** Vẽ theo dáng của từng người ký trong train, lấy trung bình với trọng số là căn bậc hai của tỉ lệ clip. Hai bộ vẽ chỉ khác nhau ở khởi tạo và thứ tự học; trung bình của chúng bớt phần sai ngẫu nhiên. Mọi bản vẽ nằm trên cùng một trục thời gian nên không nhoè dấu. Sau đó kéo giãn quanh tư thế trung bình cho bằng biên độ của một bản.
2. **Chọn tay ký hay nghỉ** ở từng khung; cánh tay hạ xuống trước khi bàn tay biến mất.
3. **Chọn hình bàn tay.** Xác suất, khác với tư thế, có thể lấy trung bình qua người ký mà không sinh ra hình lạ. Lấy hình có xác suất cao nhất ở mỗi khung, chuyển hình trong khoảng 5 khung. Ngón tay = 0,7 hình đã chọn + 0,3 trung bình; tỉ lệ này cho độ rõ của ngón bằng người thật.

### 2.9 Flow vận chuyển

**Vì sao không lấy mẫu.** Flow có điều kiện rút một trong các chuyển động có thể có của câu; sai số bình phương của nó gấp đôi bản trung bình, và nó đổi luôn cả dấu mà kế hoạch đã quyết định. Cùng một mạng và cùng dữ liệu, lấy mẫu chỉ còn 22% số dấu, vận chuyển giữ 41% ([thí nghiệm](03_thi_nghiem.md), 3.10). Cách tốt nhất về lý thuyết để giống thật với sai số nhỏ nhất là đưa bản trung bình sang phân phối thật bằng phép vận chuyển ngắn nhất [PMRF; Freirich].

- **Điểm đầu** $x_0=\mu+0{,}2\,\sigma\epsilon$: $\mu$ là bản vẽ đã chọn hình tay, $\sigma$ là độ lệch giữa bản vẽ và chuyển động thật, đo riêng từng chiều. **Điểm cuối** $x_1$ là chuyển động thật đã được kéo mượt về trục thời gian của $\mu$.
- Đường thẳng $x_t=(1-t)x_0+t\,x_1$; mạng đoán $x_1$ từ $x_t$ và $t$. **Khi học, một phần tư số khung (chọn ngẫu nhiên) đứng ở một thời điểm $t$ thứ hai**, theo Self-Flow [Chefer và cộng sự, ICML 2026]; lúc sinh mọi khung cùng một $t$. **Nó không nhận câu, kế hoạch, người ký, hay cả bản vẽ.** Vì chỉ thấy trạng thái hiện tại, nó học đường đi trung bình từ "kiểu bản vẽ" sang "kiểu người thật".
- **Loss bình phương** trên góc, vị trí khớp và vận tốc khớp. Phải là bình phương: flow chỉ kết thúc đúng phân phối khi mạng đoán trung bình có điều kiện.
- **Hai mạng không nhìn thấy nhau**, mỗi mạng 6 tầng transformer 384 chiều, mỗi bước 2 khung chỉ nhìn 16 bước hai bên (khoảng 1,3 giây):
  - *thân, tay, mặt*;
  - *ngón tay*, học với hình tay đúng ở đầu vào, nên nó học cách làm một hình đã chọn sống động lên chứ không đổi hình. Nếu mạng thứ nhất thấy các hình đúng này, nó sẽ đọc ra cánh tay đúng từ đó.
- **Cặp học giống lúc dùng.** Hai bộ vẽ phụ, mỗi bộ bỏ một nửa số câu, vẽ đúng nửa đó theo trung bình các người ký. Học trên bản vẽ của câu cũ thì bù thiếu, vì bộ vẽ cử động mạnh hơn trên câu đã thấy.
- Chuyển động thật được lọc bỏ phần trên 6 Hz: đó là rung của máy đo tư thế, không phải ký.
- **Tích phân:** 25 bước bậc hai (DPM-Solver++ 2M), bước ngắn ở hai đầu.
- Tay đang nghỉ giữ nguyên bản vẽ.

**Chỉ dùng phần nhanh** (`decode.slow`). Kết quả = phần chậm hơn 1 Hz của bản vẽ + phần nhanh hơn 1 Hz của bản đã vận chuyển, cho thân và tay. Ngón tay lấy hết từ bản đã vận chuyển, vì hình tay đã được chọn trước. Mặt cũng lấy hết: DTW không nhìn mặt, giữ lại chỉ làm hàm và biểu cảm cử động kém đi.

- *Vì sao.* Phần chậm là chỗ đặt tay và dáng người. Bản vẽ đã đặt tay theo kế hoạch; flow không biết câu nên phần chậm mà nó thêm vào chỉ là một tư thế khác, không đúng hơn. Bỏ phần đó đi, Body giảm 0,33 mà số dấu đọc được không đổi và nhịp tay chỉ từ ,93 xuống ,85 ([thí nghiệm](03_thi_nghiem.md), 3.15).
- *Vì sao là một mốc tần số.* Muốn vừa ít sai vị trí vừa đủ tốc độ thì cách trộn tối ưu giữa bản vẽ và bản đã vận chuyển là một bộ lọc bỏ phần chậm: ở tần số $\omega$ lấy $\frac{(\omega/\omega_0)^2}{1+(\omega/\omega_0)^2}$ của phép vận chuyển. Mốc $\omega_0$ chỉ là tỉ giá giữa hai loại sai số, không phụ thuộc bộ dữ liệu. Trên PHOENIX, phần dưới 1 Hz chiếm 53% quãng đường bình phương mà flow kéo tay đi nhưng chỉ chứa 4% tốc độ.
- *Vì sao 1 Hz.* Một giây chứa khoảng hai dấu. Dưới 0,5 Hz thì DTW tăng nhanh, trên 1 Hz thì nhịp tay mất nhanh. Trị số chọn trên PHOENIX validation và dùng nguyên cho hai bộ còn lại.
- **Hai tay gặp nhau** (`decode.meet`). Bản vẽ là trung bình của nhiều chỗ nên hai tay hiếm khi gặp nhau, và phần chậm của nó kéo hai tay ra xa. Chỗ nào bản vận chuyển đưa hai cổ tay lại gần hơn 12 cm thì lấy cả phần chậm của hai cánh tay, xa hơn 22 cm thì không, ở giữa trộn dần. Chỉ khoảng 5% số khung bị đổi, DTW thêm 0,016; số clip có hai tay gặp nhau từ 95 lên 114, người thật 131 ([thí nghiệm](03_thi_nghiem.md), 3.16).
- **Hai đầu clip** (`decode.fade`). Khung đầu và khung cuối chỉ có hàng xóm ở một phía nên không tách được nhanh với chậm, và một cánh tay đang hạ xuống sẽ bị kéo rơi. Trong 5 khung ở mỗi đầu, kết quả trở dần về bản vẽ. Số clip có cú giật giảm từ 4,6 xuống 0,4%, DTW không tăng (3.15).
- Mốc tần số cũng là **con số chọn độ sống động**, cùng một bộ trọng số, không huấn luyện lại:

| `slow` | Nghĩa | Dùng khi |
|---|---|---|
| **1 Hz** (bản chính) | giữ chỗ đặt tay và dáng của bản vẽ | mặc định |
| 0 | vận chuyển hết, chỉ giữ tư thế trung bình của clip | cần biên độ và nhịp bằng đúng người thật |

### 2.10 Khi sinh

Lập kế hoạch, rồi coi mọi dấu là **chắc chắn** (nếu đưa xác suất thật vào, mạng rụt tay khi nghi ngờ và mất 8 điểm dấu) → 2.8 → 2.9. Nếu biết người ký, bỏ phép trung bình và dùng thẳng vector của người đó.

## 3. Cách huấn luyện

| Bước | Dữ liệu | Thời gian trên một GPU (PHOENIX / CSL / How2Sign) |
|---|---|---|
| 1. Độ dài clip | câu, độ dài | vài giây |
| 2. Tên dấu | câu + chuyển động train | vài giây / 50 phút / vài giây |
| 3. Căn dấu vào khung | chuyển động train + tên dấu | 7 / 13 / – phút |
| 4. Bộ lập kế hoạch | cặp câu – tên dấu của train | – / 57 phút / – |
| 5. Hai bộ vẽ | clip train | 33 / @T5C / @T5H phút |
| 6. Hai bộ vẽ phụ, mỗi bộ bỏ ra một nửa số câu | clip train | 16 / @T6C / @T6H phút |
| 7. Flow vận chuyển, hai mạng | clip train và bản vẽ của bước 6 | 12 / @T7C / @T7H phút |

- AdamW, tốc độ học 3e-4 (mBART 3e-5), lô 64, số thực 16 bit.
- Bộ vẽ: tốc độ học giữ nguyên, lấy trung bình trọng số của nửa sau quá trình học. Flow: tốc độ học giảm theo cosine, EMA 0,999.
- Khi có bộ lập kế hoạch, một nửa số clip được vẽ từ kế hoạch thật, một nửa từ kế hoạch do mô hình chưa thấy câu đó viết ra.
- Tăng cường: co giãn thời gian ±15%, che tên dấu 15%, che người ký 15%.
- Huấn luyện từng bước, không nối đầu-cuối: mỗi bước kiểm tra riêng được và lỗi không lẫn vào nhau.
- **Không dùng điểm của bộ đọc làm phần thưởng.** Tối ưu thẳng vào bộ đọc thì bị "lách": điểm của chính nó 31 → 99%, bộ chấm độc lập chỉ 28 → 33%.

## 4. Mỗi lỗi được xử lý ở đâu

*Bảng này được điền khi ba lần chạy cuối xong (đang chạy, 24/12).*

## 5. Cơ sở của từng lựa chọn

| Lựa chọn | Trong tài liệu | Trong thí nghiệm của ta |
|---|---|---|
| Có kế hoạch trải theo thời gian | SIGNER: WER 84,9 → 55,1; ZipVoice: 20,2 → 1,7 | dấu đọc được 26 → 43% (PHOENIX), 22 → 40% (CSL), không dùng gloss |
| Dữ liệu tự viết gloss | – | CSL: 31 → 40% dấu đọc được, khoảng cách tới thật 81 → 51 |
| Học trên kế hoạch dự đoán chéo | End-to-End token TTS: lỗi giảm 8–9% | Body 4,83 → 4,55 (bản có gloss) |
| Vận chuyển thay vì lấy mẫu | PMRF, Freirich; cùng kiến trúc, bản vận chuyển thắng bản lấy mẫu trong phục hồi ảnh | cùng mạng: dấu 40,6 so với 21,9%, khoảng cách tới thật 41 so với 63, cùng nhịp |
| Hai mạng, ngón học với hình đúng | Tách luồng theo bộ phận: TalkFlow, GestureLSM | ngón rõ 24,7 → 42,2% (thật 40,0) |
| Loss dọc đường DTW | – | Body 4,83 → 4,80, Hand 6,51 → 6,48 (nhỏ) |
| Trung bình qua người ký | chưa thấy trong tài liệu ký hiệu mà chúng tôi đọc | Body 4,80 → 4,49 |
| Trung bình của hai bộ vẽ | cách làm quen thuộc (ensemble) | Body −0,05, Hand −0,05, biên độ và số dấu giữ nguyên (bản cuối trên PHOENIX); bộ thứ ba không thêm gì |
| Hai trạng thái cho cánh tay | hữu thanh / vô thanh trong tiếng nói | Hand 6,30 → 6,21 |
| Chọn hình bàn tay | token giữ hình tay kém (Gesture-token probe), nên chỉ dùng bảng hình cho phép chọn | hình tay đúng 16,2 / 16,1 → 19,2 / 19,0%, ngón rõ 22 → 41% (thật 40), Hand +0,02 |
| Phần chậm từ bản vẽ, phần nhanh từ flow | Wavelet style transfer: thay tần số thấp bằng bản tối ưu sai số thì PSNR +1,1 dB, độ tự nhiên giữ nguyên (ảnh, ICCV 2019). Chưa thấy ai dùng cho chuyển động | ở cùng nhịp tay: Body −0,16, Hand −0,13 so với đi một phần đường. Thay cho phép khuếch đại 1–3 Hz của bản trước |
| Hai tay gặp nhau thì lấy cả phần chậm của flow | chưa thấy trong tài liệu ký hiệu mà chúng tôi đọc | clip có hai tay gặp nhau 95 → 114 (thật 131), tìm đúng 34 → 37%, DTW +0,016 (bản cuối trên PHOENIX) |
| Flow học trên bản vẽ của câu lạ | Tight cascade: học trên đầu ra chéo của tầng trước | biên độ ,88 / ,87 → 1,00 / ,98, nhịp ,83 → ,93, dấu 41,9 → 43,1% |
| Hai mức nhiễu trong một clip khi học flow | Self-Flow (ICML 2026); From SRA to Self-Flow | bản sống động: Body 5,13 → 5,03, Hand 6,80 → 6,73, cùng nhịp. Loss tự giám sát của bài đó không thêm gì nên không dùng |
| Nhiễu xuất phát 0,2; không reflow | PMRF: đủ nhỏ, nhưng khác 0; Rectified Flow | 0,05 không hơn; reflow chỉ lợi khoảng 0,03 |
| Pose thô, không latent | Less Noise: pose thô và latent hoà nhau | đổi latent không đổi nội dung |
| Không dùng token | Gesture-token probe: mất hình tay và lòng bàn tay | MaDiS thấp nhất về dấu trên cả hai bộ |

Tên bài đầy đủ ở mục 11 của [tổng quan tài liệu](02_tong_quan_tai_lieu.md).

### 5.1 Điểm mới, đặt cạnh công trình gần nhất

**Câu chuyện chung.** *Những gì câu không cho biết không giống nhau, nên không thể xử lý bằng một cơ chế duy nhất.* Mạng hồi quy lấy trung bình tất cả, nên tay co lại và hình tay mờ đi. Mô hình sinh lấy mẫu tất cả, nên mất dấu. PRR lấy trung bình phần chậm, quyết định phần rời rạc, và vận chuyển phần nhanh. Cách chia này khớp với các tham số ngữ âm của ký hiệu: *vị trí* nằm ở phần chậm, *cử động* ở phần nhanh, *hình tay* là lựa chọn rời rạc.

"Chưa thấy" dưới đây nghĩa là chưa thấy trong các bài tôi tìm được tới 24/12/2026, không phải là chắc chắn chưa ai làm.

| Ý | Công trình gần nhất đã đọc | PRR khác ở đâu |
|---|---|---|
| **Flow vận chuyển bản vẽ và không được báo câu** | [PMRF](https://arxiv.org/abs/2410.00418) cho ảnh. Trong chuyển động: [PrediFlow](https://arxiv.org/abs/2512.13903) sinh phần sai còn lại của một bộ dự đoán, nhưng xuất phát từ nhiễu và có đọc bản dự đoán, tức là lấy mẫu. Trong ký hiệu: [HybridSign](https://aclanthology.org/2026.acl-long.31/) dùng flow từ nhiễu cho từng khung | điểm đầu của flow là bản vẽ; mạng không thấy câu, kế hoạch hay bản vẽ nên không đổi được dấu. Ở cùng mạng và dữ liệu: 41 so với 22% số dấu |
| **Chỉ dùng phần nhanh của phép vận chuyển**, mốc suy ra từ đánh đổi giữa sai vị trí và thiếu tốc độ | [Deng và cộng sự](https://arxiv.org/abs/1910.04074), ICCV 2019, cho phóng to ảnh | lý do riêng của ký hiệu: phần chậm là chỗ đặt tay và dáng của một người ký không biết trước; có công thức cho mốc tần số; chưa thấy trong chuyển động |
| **Quyết định thay cho trung bình** ở những gì rời rạc: hình tay, tay nghỉ, hai tay gặp nhau | bảng hình tay và token đều có trước; [HandX](https://arxiv.org/abs/2603.28766) đo chạm tay | cả ba nằm trong một nguyên tắc chung và áp dụng lúc giải mã một mạng hồi quy |
| **Dữ liệu tự viết gloss** từ nhiều người ký cùng một câu | [MV-Sign](https://arxiv.org/abs/2611.07811): mô hình ngôn ngữ lớn viết gloss giả từ câu, không nhìn chuyển động; lợi 2% trở xuống | tên dấu được đọc từ chuyển động và kiểm chứng giữa các clip; không cần gloss, không cần ví dụ mẫu. CSL: 31 → 40% số dấu |
| **Lấy trung bình qua người ký trên cùng một trục thời gian** rồi trả lại biên độ | chưa thấy trong bài ký hiệu nào đã đọc | Body 4,80 → 4,49 |

**Vay mượn, không phải điểm mới:** mức nhiễu thứ hai khi học flow (Self-Flow), học trên kế hoạch và bản vẽ của câu lạ (từ tổng hợp tiếng nói và dịch máy), hai trạng thái ký và nghỉ (hữu thanh và vô thanh trong tiếng nói), trung bình hai bộ vẽ, bộ đọc CTC và bảng dịch IBM.

## 6. How2Sign

Cùng một mô hình. Dữ liệu khó hơn ở ba điểm: chủ đề rất rộng, mỗi câu chỉ có một clip, và 9,4 nghìn từ có nghĩa khác nhau (PHOENIX 2.076).

- Kế hoạch là từ có nghĩa của câu. Từ có dưới 5 clip chỉ có nghĩa, không có tên riêng.
- Huấn luyện lâu hơn (7.000 bước vẽ, 6.000 bước flow) vì có 31 nghìn clip.
- Kết quả và phân tích độ dài: mục 7 của [thí nghiệm](03_thi_nghiem.md).

## 7. Hai giao thức đánh giá

1. **Chỉ text** (giao thức chính, so với MaDiS, SEEL, SignNMFlow và V23).
2. **Text + người ký**, như tổng hợp tiếng nói nhiều người đọc. Công bằng khi so với hệ thống cũng biết người ký; phải ghi rõ trong bảng. Không trộn hai loại số.

## 8. Hướng nâng cấp, theo thứ tự lợi ích dự kiến

1. **Kế hoạch tốt hơn.** Đây là điểm nghẽn: trên CSL, có kế hoạch đúng thì Hand từ 6,65 xuống 5,32 và số dấu đọc được từ 52 lên 80%.
2. **Tự viết gloss chung cho nhiều bộ dữ liệu cùng ngôn ngữ**, để mỗi câu hay mỗi từ có nhiều clip hơn. PHOENIX và How2Sign chưa hưởng lợi vì mỗi câu chỉ có một clip.
3. **Từ điển dấu bên ngoài cho How2Sign** (video dấu đơn ASL có SMPL-X), để có dấu chuẩn cho từng từ.
4. **Bộ lập kế hoạch: những bước nhỏ đã đo, chưa dùng** (CSL). Mỗi bước hơn dưới 1 điểm F1: R-Drop khi học (+0,6), thêm một vòng đặt tên có bộ lập kế hoạch (+0,8). Bỏ phiếu cùng một mô hình ngôn ngữ lớn: WER 49,3 → 46,5 với gloss, Hand −0,04.
5. **Nét mặt và khẩu hình có ngữ pháp**: nhánh riêng đọc câu, vì tên dấu không ghi phần này.

## 9. Giới hạn

- Kết quả hiện tại: validation, một seed. **Chưa chạy test.**
- Bản chính không đọc gloss khi huấn luyện, nhưng trong lúc phát triển tôi có nhìn số kiểm tra bằng gloss (điểm đọc dấu trên validation, độ đúng của tên tự viết trên train). Luật "từ hai clip mỗi câu thì tự viết gloss" cũng đặt ra sau khi đã thấy cả ba bộ dữ liệu.
- Huấn luyện có dùng mã người ký của clip train. MaDiS, SEEL, SignNMFlow không dùng thông tin này; phải ghi rõ khi so sánh. Lúc sinh thì không ai được biết.
- DTW khi chỉ có text bị chặn dưới bởi việc không biết người ký; phần này không thuộc về mô hình.
- Kế hoạch là chuỗi thẳng, chưa có hai dấu chồng nhau, không gian đại từ, hay nét mặt mang ngữ pháp.
- Bộ vẽ chép thời lượng trung bình; nhịp nhấn của câu chưa được mô hình hoá.
- Chưa có người Điếc đánh giá. Điểm bộ đọc và dịch ngược chỉ là thước đo thay thế.
