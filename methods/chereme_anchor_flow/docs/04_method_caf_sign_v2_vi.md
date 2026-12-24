# Phương pháp CAF-Sign V2.0

**CAF-Sign** (*Chereme-Anchored Co-Evolving Flow LLM*) sinh chuỗi chuyển động ký hiệu 3D từ văn bản. Tài liệu này mô tả bản triển khai V2.0 trong mã nguồn tại commit `ef71c61`.

## 1. Bài toán và ý tưởng chính

Đầu vào là một câu văn bản và mã ngôn ngữ ký hiệu đích. Đầu ra là chuỗi pose SMPL-X theo định dạng SOKE, với 133 giá trị mỗi khung hình. Khi suy luận, mô hình dùng văn bản, mã ngôn ngữ và nhiễu khởi tạo. Quá trình sinh tự dự đoán số khung hình và chạy trực tiếp với checkpoint, không cần gloss, pose tham chiếu hay truy xuất clip. [Mã suy luận](../method.py)

Một ký hiệu có thể phụ thuộc đồng thời vào **vị trí tay**, **hướng lòng bàn tay**, **hình dạng ngón tay** và **quan hệ giữa hai tay**. Ví dụ, đưa ngón trỏ sát mặt đúng lúc có thể vẫn cho ra chuyển động khác nếu lòng bàn tay xoay sai hoặc tay còn lại xuất hiện ở vị trí sai. CAF-Sign gọi các thành phần cấu âm này là *chereme* và dùng hình học 3D để biểu diễn, huấn luyện và kiểm tra chúng. Bốn luồng latent chia thông tin theo phần cơ thể và trao đổi qua attention. Phép đo đồng bộ đọc cả bốn thành phần cấu âm từ chuyển động 3D đã giải mã.

V2.0 gom các khớp vai–khuỷu–cổ tay vào nhánh cánh tay và bổ sung đặc trưng hình học ngón. Khi sinh, mô hình dự đoán vị trí tương đối của các cụm từ trên trục thời gian chuyển động và dự đoán token chuyển động nào nên tiến nhanh hơn trong flow. Từ bước thứ hai, nhánh phản hồi tùy chọn cho mô hình quan sát lại hình học 3D của dự đoán ở bước trước.

```text
Văn bản + mã ngôn ngữ
    │
    ├── Dự đoán độ dài và thời lượng tương đối của các token chữ
    ├── LPA căn pha chữ với token chuyển động
    └── SMCC dự đoán độ nổi bật của từng token chuyển động
                                    │
Nhiễu tương quan theo thời gian ────► Qwen3 flow, mặc định 6 bước
                                    │   ▲
                     dự đoán sạch ──┘   │ CL-PCF từ bước thứ hai
                           └── Decoder + SMPL-X FK ──┘
                                    │
                    Latent cuối → Decoder → Pose SOKE [T̂, 133]
```

| Ký hiệu | Ý nghĩa |
| --- | --- |
| $T$, $M$ | Số frame và số token chuyển động hợp lệ. Với stride 4 và clip đã căn độ dài, $M=T/4$. |
| $L$ | Số token văn bản hợp lệ. Token Qwen3 có thể là một phần của từ. |
| $z$, $y_1$ | Latent thô của codec và latent sạch sau chuẩn hóa. |
| $y_t$, $t_m$ | Latent đang sinh và tiến độ flow tại token chuyển động $m$. |
| $a_m^*$, $\hat a_m$ | Điểm neo tự giám sát từ pose thật và điểm neo mô hình dự đoán từ văn bản. |
| GT | Chuyển động tham chiếu trong dữ liệu (*ground truth*). |

Ba corpus là PHOENIX-2014T (tiếng Đức → DGS), CSL-Daily (tiếng Trung → CSL) và How2Sign (tiếng Anh → ASL theo giao thức SOKE). Luồng nạp dữ liệu huấn luyện cắt tối đa ba frame cuối của clip thông thường để độ dài chia hết cho bốn, rồi padding và tạo mask theo batch. Ở các stage đa corpus, xác suất chọn corpus $c$ tỷ lệ với $N_c^{0.65}$, với $N_c$ là số clip train của corpus. [Nạp dữ liệu và huấn luyện](../train.py)

Huấn luyện theo bốn giai đoạn. Stage 1 học cách nén và tái tạo pose. Stage 2 học sinh latent từ văn bản. Stage 3 chỉ cập nhật encoder của codec để latent neo hữu ích hơn cho generator. Stage 4 tinh chỉnh các bước sinh theo loss chuyển động 3D trên từng corpus và có thể cập nhật decoder cùng generator.

## 2. Biểu diễn hình học 3D

### 2.1 Pose, phép quay và động học thuận

Một frame SOKE gồm 30 chiều axis-angle của 10 khớp thân trên, 45 chiều cho 15 khớp tay trái, 45 chiều cho 15 khớp tay phải, 3 chiều cho hàm và 10 chiều biểu cảm. Với đầu vào đã chuẩn hóa, mô hình hoàn nguyên bằng thống kê SOKE, cộng `pose_mean` của SMPL-X vào các tham số khớp rồi chuyển 41 phép quay sang ma trận. Codec biểu diễn mỗi ma trận bằng hai cột đầu, tổng cộng $41\times6=246$ chiều quay. Khi giải mã, Gram–Schmidt chuẩn hóa cột thứ nhất, trực giao hóa cột thứ hai và dùng tích có hướng để tạo cột thứ ba.

Động học thuận (*forward kinematics*, FK) lấy các ma trận quay và biểu cảm để tính hình học 3D. Nhánh FK dùng trực tiếp ma trận quay và skinning SMPL-X trên tập đỉnh cần thiết. Nhánh xuất SOKE dùng quaternion và `atan2` để chuyển ma trận sang axis-angle, trừ `pose_mean`, ghép biểu cảm rồi chuẩn hóa lại thành 133 chiều. [Chuyển đổi và SMPL-X FK](../geometry.py)

### 2.2 Vị trí, hướng và hình dạng bàn tay

| Đặc trưng | Cách tính và vai trò |
| --- | --- |
| Thân trên | 12 điểm 3D tương đối với pelvis, gồm các mốc cổ, cánh tay và mặt. |
| Chuỗi cánh tay | 6 vector 3D. Mỗi bên có khuỷu trừ vai, cổ tay trừ khuỷu và khuỷu trừ cổ. Hai vector đầu biểu diễn hướng đoạn tay. Vector cuối định vị khuỷu so với thân. |
| Mốc vị trí tay | 7 vector 3D gồm hai cổ tay so với mũi, hai cổ tay so với cổ, hai cổ tay so với vai tương ứng và cổ tay trái trừ cổ tay phải. |
| Bàn tay trong hệ trục toàn cục | 21 điểm mỗi tay sau khi trừ tọa độ cổ tay. Các trục vẫn theo hệ tọa độ toàn cục nên đặc trưng còn giữ hướng bàn tay. |
| Hướng lòng bàn tay | Ma trận $R_{\rm palm}\in SO(3)$ mỗi tay. Trục $e_1$ hướng từ cổ tay đến khớp gốc (MCP) ngón trỏ. Trục $e_3$ là pháp tuyến đơn vị từ tích có hướng của vector đó với vector cổ tay → MCP ngón út. Trục $e_2=e_3\times e_1$. |
| Bàn tay trong hệ trục lòng bàn tay | Với điểm viết dưới dạng vector hàng, $H_{\rm canon}=(H-h_0)R_{\rm palm}$, trong đó $h_0$ là cổ tay và các cột của $R_{\rm palm}$ là các trục cơ sở. Phép đổi hệ trục cho phép so hình ngón độc lập với phép quay cứng của cả bàn tay. |
| Hình học ngón 13D | Mỗi tay gồm 5 khoảng cách từ đầu ngón đến cổ tay, 4 khoảng cách giữa hai đầu ngón kề nhau và 4 khoảng cách từ đầu ngón cái đến các đầu ngón còn lại. Những đại lượng này giúp phân biệt duỗi, co, xòe và chụm ngón. |

Theo quy ước mã nguồn, một tay có cờ zero-fill nếu giá trị tuyệt đối lớn nhất trong 45 chiều pose thô của tay nhỏ hơn $10^{-5}$. Mục tiêu hoạt động $\alpha_t^h$ của tay $h$ bằng 0 khi có cờ này. Ở các frame khác, lấy giá trị lớn hơn giữa sigmoid của $(y_{\mathrm{wrist-neck}}+0.35)/0.06$ và chỉ báo tốc độ cổ tay tương đối với cổ vượt $0.004$ m/frame. Độ nổi bật của nhịp giữ dùng trong Soft-DTW là

$$
s_t^{\rm hold}=\max_h \alpha_t^h\;\exp\left[-\frac12
\left(\frac{\max_h(\alpha_t^h v_t^h)}{0.012}\right)^2\right],
$$

với $v_t^h$ là độ lớn sai phân vị trí cổ tay tương đối với cổ. Điểm cao khi tay hoạt động nhưng di chuyển chậm. Đây là một tín hiệu riêng với điểm neo SMCC ở mục 4. [Trích xuất trạng thái chereme](../geometry.py)

## 3. Stage 1 — ArmChain-KinemaCodec

### 3.1 Encoder bốn luồng

| Luồng | Đặc trưng mỗi frame trước khi thêm sai phân | Số chiều sau khi ghép sai phân |
| --- | --- | ---: |
| Thân, đầu và mặt | 24 chiều quay cổ, hai khớp đòn và đầu, 6 chiều quay hàm, 10 chiều biểu cảm, 24 tọa độ từ 8 mốc 3D | 128 |
| Chuỗi cánh tay | 48 chiều quay hai bên tại khớp đòn, vai, khuỷu và cổ tay, 18 chiều vector cánh tay, 21 chiều mốc vị trí, 12 chiều hướng lòng bàn tay, 2 điểm hoạt động và 2 cờ zero-fill | 206 |
| Tay trái | 90 chiều quay khớp ngón, 18 tọa độ từ 6 điểm trong hệ lòng bàn tay, 13 chiều hình học ngón và 1 điểm hoạt động | 244 |
| Tay phải | Cùng bố cục với tay trái | 244 |

Khi một tay có cờ zero-fill, encoder thay đặc trưng frame trong luồng tay đó bằng vector thiếu dữ liệu học được. Mỗi luồng dùng stem tuyến tính, residual block theo thời gian, hai lần ghép cặp và chiếu tuyến tính để giảm độ phân giải từ $T$ xuống $M$, rồi qua hai Transformer block với RoPE. Hai vòng attention giữa các luồng và attention theo thời gian cho phép phối hợp vị trí cánh tay, hướng lòng bàn tay và hình ngón. Cuối cùng bốn đầu chiếu tạo latent liên tục

$$
z_m=[z_m^{\rm body};z_m^{\rm arm};z_m^{\rm left};z_m^{\rm right}]
\in\mathbb R^{128},\qquad 128=32+32+32+32.
$$

Ví dụ, clip 96 frame được biểu diễn bằng 24 token, mỗi token có 128 chiều. Encoder mặc định rộng 256 với 8 attention head. [Kiến trúc encoder](../codec.py)

### 3.2 Decoder và mục tiêu tái tạo

Decoder nhận latent và mask. Bốn Transformer block mặc định rộng 512 tạo ngữ cảnh chung. Nhánh thân/đầu nhận ngữ cảnh chung cùng $z^{\rm body}$. Nhánh cánh tay nhận thêm cả $z^{\rm body}$ và $z^{\rm arm}$. Mỗi nhánh tay nhận latent của tay tương ứng và $z^{\rm arm}$. Các nhánh mở rộng một token thành bốn frame rồi tinh chỉnh bằng residual block theo thời gian.

Đầu ra gồm 41 phép quay 6D, 10 hệ số biểu cảm và 2 logit hoạt động. Cổ, hai khớp đòn, đầu và hàm được dự đoán từ nhánh thân. Vai, khuỷu và cổ tay được dự đoán từ nhánh cánh tay. Logit hoạt động được dùng làm tín hiệu giám sát. Pose xuất ra được tạo từ phép quay và biểu cảm.

$$
\mathcal L_{\rm codec}
=\mathcal L_{\rm rot}+0.50\mathcal L_{\Delta}
+0.30\mathcal L_{133}+0.20\mathcal L_{\rm expr}
+0.85\mathcal L_{\rm FK}+0.12\mathcal L_{\rm act}.
$$

$\mathcal L_{\rm rot}$ dùng khoảng cách Frobenius giữa các ma trận quay. Trước khi chuẩn hóa trọng số theo trung bình, cổ tay có hệ số $2.2$, khuỷu $1.5$ và khớp ngón $1.3$. $\mathcal L_\Delta$ so sai phân ma trận quay và biểu cảm theo thời gian. Hai hạng $\mathcal L_{133}$ và $\mathcal L_{\rm expr}$ dùng Smooth L1. $\mathcal L_{\rm act}$ dùng BCE trên logit. $\mathcal L_{\rm FK}$ trộn thân, chuỗi cánh tay, hai tay theo trục toàn cục, hai tay theo trục lòng bàn tay, hình học ngón, mốc vị trí và hướng lòng bàn tay với trọng số tương ứng $0.20,0.14,0.20,0.15,0.11,0.10,0.10$. Trong lúc huấn luyện, khoảng 25% clip nhận nhiễu Gaussian nhẹ ở latent, với độ lệch chuẩn bằng $0.03$ lần độ lệch chuẩn theo kênh dùng trong batch.

Sau Stage 1, chuẩn hóa từng kênh latent bằng $y_1=(z-\mu)/\max(\sigma,0.05)$, với thống kê tính trên token hợp lệ của split train. Cache lưu latent đã chuẩn hóa và trạng thái hình học GT lấy mỗi hai frame. Mỗi frame cache có 211 chiều. Vector chuỗi cánh tay và hình học ngón được dựng lại khi đọc cache. [Codec và chuẩn hóa](../codec.py), [hàm mất mát](../objectives.py), [cache](../train.py)

## 4. Stage 2 — Flow Qwen3, thời lượng và neo theo nội dung

### 4.1 Điều kiện hóa Qwen3 và dự đoán thời lượng

Generator dùng Qwen3-0.6B, 28 tầng, hidden size 1024. Mỗi chuỗi ghép các token hợp lệ theo thứ tự `[văn bản | SEP_ngôn_ngữ | chuyển động]`. Embedding chuyển động kết hợp latent nhiễu, embedding tiến độ flow 64D, pha chuyển động 16D và đặc trưng neo 32D. Chế độ mặc định `full_transformer` dùng attention hai chiều và đóng băng bảng embedding từ. `lora` giữ backbone gốc và huấn luyện adapter. Biến thể `mot_lora` dùng prefix văn bản causal, còn SEP và token chuyển động nhìn được cả hai phía trong dãy hợp lệ.

Nhánh thời lượng chạy trên văn bản. Với hidden state $h_j$ và embedding ngôn ngữ $e_c$, mỗi token chữ nhận $d_j=\operatorname{softplus}(f(h_j,e_c))$. Một MLP khác tạo hiệu chỉnh có dấu $b$ từ mean pooling, attention pooling, embedding ngôn ngữ và log độ dài văn bản. Tổng phát sinh là $\hat M_{\rm raw}=\sum_j d_j+b$. Khi suy luận, hệ thống làm tròn và giới hạn $\hat M$ trong $[10,100]$, tương ứng 40–400 frame ở stride 4.

Loss thời lượng cộng Smooth L1 trên log độ dài, $0.15$ lần Smooth L1 trên độ dài, $0.25$ lần hạng khớp độ lệch chuẩn giữa dự đoán và GT trong batch, và $0.001$ lần penalty bình phương thời lượng token chữ. Hạng khớp độ lệch chuẩn được tính khi batch có ít nhất bốn mẫu và độ lệch chuẩn GT lớn hơn $0.5$ token. Batch cho loss này được lấy ngẫu nhiên không chia bucket độ dài để có đủ biến thiên. [Qwen3, duration field và attention](../flow_llm.py), [vòng lặp huấn luyện](../train.py)

### 4.2 LPA — Căn pha chữ với chuyển động

*Lexical Phase Anchoring* biến dãy thời lượng token chữ thành một trục pha từ 0 đến 1. Trung điểm pha của token chữ $j$ và token chuyển động $m$ là

$$
\psi_j=\frac{\sum_{i<j}\tilde d_i+\tfrac12\tilde d_j}{\sum_i\tilde d_i},
\qquad \tilde d_j=\max(d_j,0.05),\qquad
\phi_m=\frac{m+0.5}{M}.
$$

Tổng chạy trên token hợp lệ. Nếu chưa có $d_j$, LPA dùng trọng số bằng nhau. Ví dụ, ba token chữ có thời lượng tương đối $[2,4,2]$ sẽ có trung điểm pha $[0.125,0.5,0.875]$. Với token chuyển động gần giữa clip, ngữ cảnh hẹp tập trung hơn vào token chữ thứ hai. Ngữ cảnh rộng vẫn lấy thông tin từ hai token xung quanh.

LPA mã hóa chuỗi embedding chữ bằng convolution theo thời gian. Tại mỗi $m$, nó lấy hai tổng có trọng số softmax của $-\tfrac12(\phi_m-\psi_j)^2/\sigma^2$, với $\sigma=0.08$ và $0.22$. Ghép hai ngữ cảnh, chiếu về kích thước backbone rồi cộng vào embedding chuyển động. Lớp chiếu cuối khởi tạo bằng 0. Tín hiệu $d_j$ được tách gradient trước khi căn pha. Duration field học qua loss thời lượng. Pha LPA biểu thị mức liên quan mềm giữa token văn bản và token chuyển động. [LexicalPhaseAnchor](../flow_llm.py)

### 4.3 SMCC — Học điểm nổi bật cho neo động

**Tạo mục tiêu từ pose GT.** Tính $s$ là tổng độ lớn sai phân vị trí ở hai khuỷu và hai cổ tay. Tín hiệu chuyển tiếp $E_{\rm trans}$ cộng ba phần: $s$, $0.75|s_t-0.97s_{t-1}|$ và $0.75|s_t-\operatorname{AvgPool}_5(s)_t|$. Với chuỗi ngắn hơn năm frame, phần cuối dùng lại tín hiệu tiền nhấn. Tín hiệu cấu âm $E_{\rm art}$ gồm $1.5$ lần độ lệch trung bình tuyệt đối của độ duỗi ngón so với trung bình clip, $0.8$ lần độ duỗi lớn nhất và $0.4$ lần độ cao của cổ tay cao hơn so với cổ.

Gộp trung bình hai tín hiệu theo khối frame của mỗi token, rồi chuẩn hóa riêng từng tín hiệu trong clip trên các token hợp lệ. Ký hiệu $\mathcal Z$ là z-score có chặn trong $[-3,3]$. Mục tiêu là

$$
a_m^*=\operatorname{sigmoid}\!\left(2[\mathcal Z(E_{\rm art})_m-\mathcal Z(E_{\rm trans})_m]\right).
$$

Điểm cao ưu tiên vùng có hình ngón nổi bật hoặc tay nâng cao so với mức chuyển động của clip. Đây là tín hiệu tự giám sát về hình học. Chẳng hạn, một pha ra dấu nhanh vẫn có thể nhận điểm thấp nếu tín hiệu chuyển tiếp chiếm ưu thế.

**Dự đoán từ văn bản.** Head salience nhận ngữ cảnh LPA ở hai độ rộng và embedding pha $\phi_m$, rồi dự đoán $\hat a_m$ qua sigmoid. Loss dùng BCE với nhãn mềm $a_m^*$, cộng $0.25$ lần penalty thay đổi tuyệt đối giữa hai điểm dự đoán kề nhau, có trọng số $1-|a_m^*-a_{m-1}^*|$. Nhờ trọng số này, penalty mạnh hơn ở đoạn GT ổn định và nhẹ hơn gần chuyển tiếp. [SMCC](../geometry.py), [head salience](../flow_llm.py), [loss salience](../objectives.py)

### 4.4 Prior, flow matching và lịch lấy mẫu

Khởi tạo $\varepsilon$ bằng cách lọc nhiễu Gaussian trắng theo trục token bằng kernel Gaussian rời rạc, mặc định $\ell=1.15$ token và chuẩn hóa kernel theo chuẩn $L_2$. Các token lân cận vì vậy có nhiễu tương quan. Với mỗi token $m$, đường nội suy huấn luyện là

$$
y_{t,m}=(1-t_m)\varepsilon_m+t_m y_{1,m}.
$$

Trong nhánh adaptive, tiến độ cơ sở $u$ lấy từ $\operatorname{sigmoid}(\mathcal N(-0.3,1))$ rồi chặn trên ở $0.96$. Với xác suất 8%, lấy $u$ đồng đều trong $[0,0.06]$. Trên 50% clip, áp dụng độ lệch $0.18\sin(\pi u)(2a_m^*-1)$ và chặn kết quả vào $[0,0.96]$. Các clip còn lại dùng chung $u$ cho mọi token. Stage 2 đưa $a_m^*$ vào cả bộ lấy thời điểm và embedding neo. Khi sinh, vai trò đó do $\hat a_m$ từ văn bản đảm nhiệm.

Chế độ mặc định `x1` dự đoán latent sạch $\hat y_1$. Loss MSE ưu tiên các luồng theo tỷ lệ thân : cánh tay : tay trái : tay phải là $1:1.5:1.35:1.35$, rồi nhân trọng số thời gian $1-0.5t_m$. Hạng sai phân theo thời gian có hệ số $0.35$ và loss salience có hệ số $0.12$. Loss thời lượng có hệ số $0.30$ mỗi bước tối ưu. Theo mặc định, loss FK có hệ số $0.45$, được tính trên microbatch đầu vào các bước đủ chu kỳ sau warm-up FK 200 bước. FK của nhánh adaptive `x1` dùng trọng số frame $0.20+0.80t_m^{1.5}$. Biến thể `--pred-type v` học vận tốc $y_1-\varepsilon$ và dùng $t_m^2$ cho FK.

Khi suy luận qua $K$ bước, code dùng lưới cơ sở $u_k=1-(1-k/K)^{1.25}$ và đặt

$$
t_m^{(k)}=\operatorname{clip}_{[0,1]}\left[u_k+0.18\sin(\pi u_k)(2\hat a_m-1)\right].
$$

Ở $u_k=0.5$, token có $\hat a_m=0.8$ đạt $t_m=0.608$, còn token có $\hat a_m=0.2$ đạt $t_m=0.392$. Neo tiến nhanh hơn, song mỗi bước vẫn dự đoán lại toàn chuỗi. Tất cả token đều bắt đầu ở 0 và kết thúc ở 1. Trong chế độ `x1`, bước Euler cập nhật

$$
y_m^{(k+1)}=y_m^{(k)}+
\frac{t_m^{(k+1)}-t_m^{(k)}}{\max(1-t_m^{(k)},10^{-4})}
\bigl(\hat y_{1,m}^{(k)}-y_m^{(k)}\bigr).
$$

Bước cuối của `x1` lấy trực tiếp dự đoán sạch. Với `v`, cập nhật là $y^{(k+1)}_m=y^{(k)}_m+(t_m^{(k+1)}-t_m^{(k)})\hat v_m$. Nếu tắt neo thích ứng, nhánh lịch cố định nhóm token theo vị trí modulo. Tùy chọn `--uniform-only` cho các token dùng cùng tiến độ cơ sở trong nhánh adaptive. [Lấy nhiễu, lịch và Euler](../flow_llm.py), [Stage 2](../train.py)

## 5. Stage 3 — CA-GET thích nghi encoder

*Continuous Anchor-GET* điều chỉnh encoder để các token sạch mà nó tạo ra cung cấp ngữ cảnh tốt hơn cho flow. Giữ cố định tham số generator $G$ và decoder $D$, đồng thời cho phép gradient truyền qua đầu vào của hai mô-đun.

1. Encode GT và chuẩn hóa thành $y_1$. Với chế độ adaptive, chọn token hợp lệ có $a_m^*\ge0.55$ làm neo.
2. Đưa latent sạch vào các vị trí neo ở $t_m=1$. Đưa nhiễu tương quan vào các vị trí còn lại ở $t_m=0$.
3. Chạy một lượt $G$ để dự đoán latent sạch. Dùng dự đoán tại các vị trí còn lại và latent GT đã tách gradient tại vị trí neo để ghép chuỗi đưa vào $D$.
4. Tính sai số hình học của chuỗi đã ghép với GT. Gradient từ nhánh sinh đi qua các token được dự đoán, qua $G$ và trở về các latent neo mà encoder tạo ở bước 1.
5. Cộng loss tái tạo sạch và penalty drift với latent của encoder trước CA-GET. Mặc định $\mathcal L_{\rm Stage3}=\mathcal L_{\rm rec}+0.35\mathcal L_{\rm GET,3D}+0.12\mathcal L_{\rm drift}$. $\mathcal L_{\rm rec}$ gồm khoảng cách quay và $0.35$ lần Smooth L1 trên pose 133D. Loss 3D so thân, chuỗi cánh tay, mốc vị trí, hướng lòng bàn tay, hình tay và hình học ngón.

Sau Stage 3, script khớp lại thống kê chuẩn hóa trên train. Bước `cache-data` kế tiếp cần dùng codec CA-GET để ghi lại latent train và val tương ứng với encoder và bộ chuẩn hóa mới. [CA-GET](../objectives.py), [huấn luyện encoder và cập nhật thống kê](../train.py)

## 6. Stage 4 — Fine-tune cả quá trình sinh trên từng corpus

Với mỗi câu train, Stage 4 dùng hai mẫu nhiễu độc lập để sinh hai chuỗi với độ dài GT trong cache. Mặc định rollout có sáu bước. Cấu hình V2.0 dùng `--detach-steps 0` để loss cuối truyền qua các cập nhật flow ngay từ bước đầu. Điểm neo dự đoán dùng trong rollout được tách gradient khi dựng lịch. Head salience học qua loss neo riêng với mục tiêu GT. Sau khi giải mã, loss hình học làm việc trên các frame cách nhau hai bước.

### 6.1 CL-PCF và đồng thích nghi decoder

**CL-PCF** (*Closed-Loop 3D Proprioceptive Chereme Feedback*) lấy dự đoán sạch của bước trước, hoàn nguyên chuẩn hóa, giải mã và chạy FK ở một frame đại diện mỗi token. Với stride 4, đó là frame thứ ba của khối. Vector phản hồi 124D gồm thân 36D, mốc vị trí 21D, hướng lòng bàn tay 12D, điểm ngón trong hệ trục lòng bàn tay 36D, sai phân vị trí cổ tay tương đối với cổ 6D và mặt 13D. Một adapter cộng vector đã chiếu vào embedding chuyển động của bước sau. Lớp cuối adapter khởi tạo bằng 0. Trích xuất đặc trưng phản hồi chạy với `no_grad`. Gradient huấn luyện adapter và vẫn truyền qua cập nhật latent của rollout.

**E2E-Dec** cập nhật decoder cùng generator khi bật `--co-adapt-decoder`. Encoder vẫn cố định. Một loss phụ giải mã latent GT sạch rồi đối chiếu thân, mốc vị trí, hướng lòng bàn tay và hình bàn tay trong hệ trục lòng bàn tay. Các trọng số nội bộ lần lượt là $0.30,0.22,0.22,0.26$. Loss phụ giữ khả năng tái tạo chuyển động thật trong lúc decoder thích nghi với latent do flow sinh. [Phản hồi 3D](../flow_llm.py), [fine-tune decoder](../train.py)

### 6.2 Soft-DTW chung và loss theo bộ phận

DTW (*Dynamic Time Warping*) tìm cách ghép hai chuỗi theo thứ tự thời gian dù tốc độ khác nhau. CAF-Sign dùng một ma trận chi phí chung để vị trí, hướng tay và hình dạng ngón cùng được so trên một căn chỉnh thời gian. Ví dụ, nếu cổ tay đến đúng chỗ ở frame 20 còn ngón chỉ duỗi đúng ở frame 22, mỗi cặp frame được ghép vẫn chịu chi phí cho thành phần sai tại frame đó.

| Thành phần chi phí ghép frame | Mẫu số chuẩn hóa | Hệ số trước chuẩn hóa trọng số |
| --- | --- | --- |
| Thân và chuỗi cánh tay | Thân $0.10$, chuỗi tay $0.09$, trộn theo $0.72/0.28$ | $0.22b$ |
| Mốc vị trí | $0.10$ | $0.18b$ |
| Hướng lòng bàn tay $3\times3$ | $0.50$ | $0.22$ |
| Bàn tay trừ cổ tay, giữ trục toàn cục | $0.03$ | $0.14$ |
| Hình tay và hình học ngón | Điểm theo trục lòng bàn tay $0.022$, hình học ngón $0.018$, trộn theo $0.55/0.45$ | $0.14$ |
| Mặt và hàm | $1.0$ | $0.06$ |
| Hoạt động tay | $0.35$ | $0.04$ |

$b$ là `--body-coupled-boost`, mặc định $1.25$ ở Stage 4. Chi phí khoảng cách 21 điểm bàn tay tăng hệ số đầu ngón lên $1.5$. Hạng tay nghỉ phạt sai vị trí khuỷu/cổ tay và phạt thêm khi cổ tay sinh cao hơn tham chiếu quá 2 cm, với độ tin cậy tay nghỉ lấy từ độ thấp của cổ tay GT so với cổ. Chi phí trên cột tham chiếu của nhánh chung được nhân với $1+0.45s_j^{\rm hold}$ và chia cho trọng số trung bình trong clip.

Gọi $S(X,Y)$ là Soft-DTW có dải giới hạn căn chỉnh, chia cho độ dài hợp lệ. Soft-DTW thay phép lấy min của DTW bằng soft-min để có gradient qua chi phí ghép. Mặc định $\gamma=0.12$, dải tối thiểu 18 ô và mở rộng theo kích thước ma trận. Code dùng dạng hiệu chỉnh $[S(X,Y)-\tfrac12(S(X,X)+S(Y,Y))]_+$, với nhánh tự so GT cũng áp dụng trọng số hold. Có thể pha thêm Exact Danskin DTW bằng `--exact-dtw-weight`. Nhánh này tìm đường đi tối ưu trên cost đã tách gradient rồi cộng lại các ô cost còn gradient. Mặc định CLI dùng Soft-DTW.

Loss DTW cuối pha loss chung với loss phụ theo thân, tay trong trục toàn cục và hình tay/ngón. Với `--part-aux-weight 0.35` và `--finger-aux-share 0.22`, $0.35\times0.22=0.077$ là tỷ trọng của đường DTW phụ cho hình tay/ngón trong loss DTW tổng. Hình tay/ngón đồng thời có mặt trong chi phí chung. Hạng dynamics bổ sung sai số log-biên độ vận tốc ở các độ trễ 1, 2, 4 và sai số gia tốc. [Soft-DTW và Exact Danskin DTW](../objectives.py)

### 6.3 Biên độ, đa dạng và ngữ nghĩa

- **Envelope** khớp độ lệch chuẩn theo thời gian và phân vị 90 của độ lệch khỏi tư thế trung bình clip. Hệ số hai thống kê là $0.55/0.45$. Các nhóm đặc trưng gồm thân, mốc cổ tay, bàn tay theo trục toàn cục, ma trận hướng lòng bàn tay, hình bàn tay trong hệ trục lòng bàn tay và hình học ngón. Loss tăng hình phạt khi biên độ sinh thấp hơn GT.
- **Repulsion giữa hai mẫu** đo khoảng cách giữa hai chuyển động sinh sau lọc thông thấp, chuẩn hóa theo độ biến thiên của GT. Hạng loss có dạng $-\frac{\beta}{2}c\tanh(d/c)$, với $\beta=0.18$, $c=0.65$ mặc định. Hạng âm khuyến khích hai mẫu khác nhau, trong khi phép chặn giới hạn phần thưởng cho việc tăng khoảng cách.
- **Reader ngữ nghĩa tùy chọn** học đối sánh token văn bản và frame chuyển động từ 118 chiều hình học 3D cùng hidden state của một Qwen3 đóng băng. Reader chọn checkpoint bằng một tập giữ lại bên trong train của cùng corpus. Học tương phản theo hai chiều văn bản–chuyển động, lấy mẫu âm trong batch và che caption trùng. Trong Stage 4, reader đóng băng và loss ngữ nghĩa áp dụng lên mẫu rollout thứ nhất khi batch có ít nhất bốn câu. SiCLIP phục vụ đánh giá.

$$
\begin{aligned}
\mathcal L_{\rm Stage4}={}&\mathcal L_{\rm DTW}+0.25\mathcal L_{\rm dyn}
+\mathcal L_{\rm rep}+0.22\mathcal L_{\rm env}+0.08\mathcal L_{\rm sem}\\
&+0.30\mathcal L_{\rm flow}+0.25\mathcal L_{\rm dur}
+0.10\mathcal L_{\rm sal}+0.30\mathcal L_{\rm dec,rec}.
\end{aligned}
$$

Các hệ số trên là mặc định CLI. Loss reader và tái tạo decoder chỉ phát sinh khi các nhánh tương ứng được bật. Loss salience phát sinh với adaptive anchors. Loss flow phụ duy trì huấn luyện trên latent nội suy và có xác suất thay văn bản bằng token null để hỗ trợ CFG. [Envelope, repulsion và reader](../objectives.py), [loss Stage 4](../train.py)

## 7. Suy luận và đánh giá

1. Token hóa văn bản, dùng mã ngôn ngữ để dự đoán $\hat M$ và thời lượng của từng token chữ.
2. Dựng mask có $\hat M$ token, tính pha LPA và điểm neo $\hat a_m$, rồi lấy nhiễu tương quan theo seed và số thứ tự mẫu sinh. Tên mẫu, nếu truyền vào wrapper, chỉ tham gia xác định seed.
3. Chạy flow theo lịch adaptive. Mỗi bước có thể dùng classifier-free guidance (CFG) $o_u+w(o_c-o_u)$, với $o$ là dự đoán $\hat y_1$ hoặc $\hat v$. Bundle mặc định dùng sáu bước, $w=1.25$ và với `x1` chỉ áp dụng CFG trong khoảng tiến độ trung bình $[0.10,0.90]$. Ở nhánh null, văn bản được thay bằng token null, phần cộng LPA bị tắt, còn lịch neo và phản hồi 3D dùng chung với nhánh có điều kiện.
4. Hoàn nguyên chuẩn hóa latent, giải mã và trả về $4\hat M$ frame SOKE. Mẫu sinh thứ nhất dùng cho điểm benchmark. Mẫu thứ hai dùng để đo đa dạng giữa hai lần sinh. [Bundle suy luận](../method.py), [sampling và CFG](../flow_llm.py)

| Nhóm kiểm tra | Đo lường |
| --- | --- |
| Hình học chuẩn SOKE | DTW-JPE thân, tay và toàn pose, DTW-PA-JPE tay. Các điểm DTW-JPE chính dùng chi phí tích lũy nên cần đọc cùng sai số độ dài. |
| Ngữ nghĩa | SiCLIP Recall@1/5/10 trên dự đoán. |
| Độ dài và động học | MAE độ dài, tỷ lệ độ dài theo nhóm GT ngắn/vừa/dài, tỷ lệ biên độ thân/cổ tay/bàn tay, jerk cổ tay, biên độ tần số thấp, phổ tần số cao và độ đa dạng cổ tay. |
| Cấu âm đồng thời | Sai số cổ tay, khoảng cách đến mũi, hình ngón, độ nâng tay nghỉ và `bind_same4_pct`. Chỉ số cuối kiểm tra có cùng một frame sinh trong cửa sổ ±12% pha thỏa đồng thời vị trí, hướng, hình tay và quan hệ hai tay. Chỉ số dùng 25 pha tham chiếu và kiểm tra hướng theo pháp tuyến lòng bàn tay. |

Phép đo phổ `hf_gt4Hz_hann_ratio` loại xu hướng tuyến tính, nhân cửa sổ Hann rồi lấy tỷ lệ tổng công suất trên 4 Hz giữa dự đoán và GT. `eval-val` dùng 24 fps cho How2Sign và 25 fps cho PHOENIX/CSL khi tính cột Hann. Hai cột phổ cũ dùng 25 fps. Ở commit được mô tả, `eval_frozen.py` gọi hàm chẩn đoán với mặc định 25 fps cho cả ba corpus, nên cột Hann của How2Sign từ lệnh đó cần được đọc theo thiết lập 25 fps. Tương tự, `palm_orient_deg` trong chẩn đoán là góc giữa hai pháp tuyến. Loss huấn luyện dùng cả ma trận $3\times3$. [Chẩn đoán](../diagnostics.py), [đánh giá frozen](../eval_frozen.py)

Validation nội bộ dùng để chọn checkpoint Stage 2/4 với độ dài GT trong cache. `eval-val` đo pipeline hoàn chỉnh với độ dài tự dự đoán. Các thí nghiệm đối chứng có thể lần lượt tắt ArmChain, dùng lịch chung cho mọi token, bỏ CA-GET, bỏ phản hồi hoặc tắt decoder co-adaptation. Với mỗi đối chứng, giữ cùng split, seed và giao thức độ dài để diễn giải chênh lệch.

## 8. Cấu hình và lệnh chạy

Các lệnh minh họa một cấu hình V2.0 dùng LoRA rank 64, `x1`, sáu bước rollout, CL-PCF và E2E-Dec. Chạy từ thư mục gốc repo với dữ liệu SOKE, thống kê chuẩn hóa, mô hình SMPL-X và trọng số Qwen3 đã được thiết lập. Ví dụ đặt output ở thư mục riêng và fine-tune cho CSL. [Cấu hình dữ liệu](../../../configs/data), [CLI huấn luyện](../train.py)

```bash
run_dir=outputs/caf_sign_v20_example
corpus=csl

python -m methods.chereme_anchor_flow.train train-codec \
  --arm-chain-v2 --out-dir "$run_dir/codec"

codec="$run_dir/codec/chereme_codec.pt"
python -m methods.chereme_anchor_flow.train cache-data \
  --codec-pt "$codec" --cache-dir "$run_dir/cache"
python -m methods.chereme_anchor_flow.train train-stage2-multi \
  --codec-pt "$codec" --cache-dir "$run_dir/cache" \
  --out-dir "$run_dir/stage2" --train-mode lora --lora-r 64 \
  --pred-type x1 --adaptive-anchors

stage2="$run_dir/stage2/caf_s2_multi.pt"
python -m methods.chereme_anchor_flow.train run-caget \
  --codec-pt "$codec" --llm-ckpt "$stage2" --out-dir "$run_dir/caget"

caget_codec="$run_dir/caget/chereme_codec_caget.pt"
caget_cache="$run_dir/cache_caget"
python -m methods.chereme_anchor_flow.train cache-data \
  --codec-pt "$caget_codec" --cache-dir "$caget_cache"
python -m methods.chereme_anchor_flow.train train-reader \
  --cache-dir "$caget_cache" --corpus "$corpus" --out-dir "$run_dir/reader"
python -m methods.chereme_anchor_flow.train train-stage4 \
  --codec-pt "$caget_codec" --cache-dir "$caget_cache" --init-ckpt "$stage2" \
  --corpus "$corpus" --out-dir "$run_dir/stage4/$corpus" \
  --reader-pt "$run_dir/reader/reader_${corpus}.pt" \
  --enable-proprio --co-adapt-decoder --detach-steps 0 --finger-aux-share 0.22

stage4="$run_dir/stage4/$corpus/caf_s4.pt"
python -m methods.chereme_anchor_flow.train eval-val \
  --codec-pt "$caget_codec" --ckpt "$stage4" --corpus "$corpus" \
  --out-dir "$run_dir/eval/$corpus" --tag "caf_v20_$corpus"
python -m methods.chereme_anchor_flow.train pack-bundle \
  --codec-pt "$caget_codec" --ckpt "$stage4" \
  --out-pt "$run_dir/caf_v20_$corpus.pt"
```

`--adaptive-anchors` bật LPA khi khởi tạo Stage 2 mới. Với `--init-ckpt`, script khôi phục kiến trúc từ metadata của checkpoint. Khi chạy Stage 4 từ checkpoint adaptive, LPA đã có sẵn. Stage 4 chỉ ghi checkpoint khi điểm validation nội bộ cải thiện so với mốc khởi tạo. Hai lệnh cuối sử dụng checkpoint Stage 4 đã được ghi.

## 9. Trạng thái kiểm chứng trong workspace

Checkpoint cục bộ `outputs/chereme_anchor_flow/v20/codec/chereme_codec.pt` lưu cấu hình ArmChain stride 4. Checkpoint `outputs/chereme_anchor_flow/v20/stage2/caf_v20_s2_r64.pt` lưu mô hình `x1` ở bước 4.000, LoRA rank 64, LPA và neo adaptive đang bật. Điểm validation nội bộ macro của Stage 2 là $1.769$ theo loss DTW của vòng lặp Stage 2 với độ dài GT. Hệ số biên độ cổ tay trên các tập con validation là $0.698$ (PHOENIX), $0.737$ (CSL) và $0.573$ (How2Sign). Các giá trị này được đọc từ metadata checkpoint và mô tả riêng Stage 2. Thư mục V2.0 cục bộ có codec, cache và checkpoint Stage 2. Điểm Stage 4 và đánh giá test cho pipeline V2.0 đầy đủ chưa được xác minh trong tài liệu này.

Bản đề xuất ban đầu ghi các giả thuyết và mục tiêu thực nghiệm. Code và checkpoint là nguồn đối chiếu cho các công thức, tùy chọn và số liệu thực nghiệm nêu ở đây. [Đề xuất và lịch sử thiết kế](03_method_proposal_caf_sign.md), [giao thức thực nghiệm của repo](../../../docs/experiment_protocol.md)
