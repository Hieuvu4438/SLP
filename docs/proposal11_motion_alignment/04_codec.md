# 04 · Encoder và decoder cho ba ngôn ngữ

Đây là **đặc tả đề xuất**. Ký hiệu $B$ là batch, $T$ là số frame sau [loader](03_data_benchmark.md), $S=T/2$. Mỗi clip có mask prefix hợp lệ. Codec không nhận chữ, gloss, dataset ID hay ID người ký trong forward chính. Mục đích là dùng cùng một không gian cho cả ba corpus và buộc decoder lấy đủ thông tin từ latent.

## 1. Quyết định phân nhánh

Ba encoder độc lập tận dụng được teacher riêng nhưng dễ mã hóa tay hợp lệ cục bộ mà lệch nhịp hai bên. Một encoder phẳng có thể dùng các kênh thân để dự đoán gần đúng tay và bỏ mất ngón. Chọn điểm giữa để kiểm thử giả thuyết này.

- Nhánh thân giữ hàm và nét mặt để khớp đầu vào 43D của MaDiS. Hai nhánh tay **cùng backbone**, có projection vào riêng và embedding bên. Không đảo tay thống kê, không nhân −1 tùy tiện lên axis-angle, không giả định tay phải luôn trội.
- Các latent cục bộ sinh trước fusion để biết phần nào chịu trách nhiệm cho ngón. Một latent phối hợp nhận thông tin của cả ba nhánh. Decoder dùng cả bốn phần. Đo rò rỉ thông tin bằng can thiệp trực tiếp. Tách đường tính không đảm bảo độc lập thống kê.
- Một vector cho mỗi cặp frame. Nếu tạo bốn token theo phần rồi flatten, self-attention toàn cục của flow có ma trận lớn gấp 16 lần ở cùng số mốc. Dùng attention theo phần trong codec rồi ghép kênh cho flow để giữ số mốc là $S$.

```mermaid
flowchart LR
    X["Pose chuẩn hóa T × 133"] --> B["Thân và mặt 43"]
    X --> L["Tay trái 45"]
    X --> R["Tay phải 45"]
    B --> HB["Thân S × 192"]
    L --> HL["HandNet S × 192"]
    R --> HR["Cùng HandNet S × 192"]
    HB --> ZB["b 24"]
    HL --> ZL["l 24"]
    HR --> ZR["r 24"]
    HB --> F["Attention phần và thời gian"]
    HL --> F
    HR --> F
    F --> ZC["c 24"]
    ZB --> Z["Ghép theo kênh S × 96"]
    ZL --> Z
    ZR --> Z
    ZC --> Z
    Z --> D["Decoder chung rồi tách 3 head"]
    D --> O["T × 133"]
```

## 2. Hợp đồng tensor và các tầng

| Bước | Tính toán theo thứ tự | Kích thước ra mỗi clip |
|---|---|---|
| Split | $x_b=[x_{0:30},x_{120:133}], x_l=x_{30:75}, x_r=x_{75:120}$. Nối từng phần với sai phân $x_i-x_{i-1}$ trên kênh đã chuẩn hóa. Frame đầu có sai phân 0. | $T\times(86,90,90)$ |
| Stem | Linear riêng → 192, cộng embedding phần học được. Hai residual block temporal, dilation 1 và 2. | 3 dãy $T\times192$ |
| Downsample | Ghép chẵn và lẻ $[h_{2i},h_{2i+1}]$, Linear 384→192. Hai Transformer block theo thời gian, 6 heads, RoPE theo chỉ số mốc. Nhánh thân có bộ tham số riêng, hai tay dùng chung từ residual block đến hết temporal Transformer. | 3 dãy $S\times192$ |
| Local | LayerNorm và Linear 192→24 riêng từng phần. Không có nonlinearity hay L2 norm cuối. | $z_b,z_l,z_r$ |
| Fusion | Thêm một token học được `coord` vào ba vector 192D ở mỗi mốc. Hai vòng liên tiếp gồm self-attention block theo 4 phần ở mỗi mốc, rồi temporal block trên từng stream với trọng số dùng chung giữa 4 stream. | $S\times4\times192$ |
| Joint | Lấy stream `coord`, LayerNorm, Linear 192→24. Ghép $z=[z_b,z_l,z_r,z_c]$. | $S\times96$ |
| Decode ngữ cảnh | Linear 96→384, 4 temporal Transformer block 6 heads, LayerNorm. | $S\times384$ |
| Decode từng phần | Nối ngữ cảnh với $z_p$ và $z_c$ cho từng $p=b,l,r$. Linear 432→384 rồi reshape mỗi mốc thành 2 frame 192D theo thứ tự gốc. Cộng embedding bên, 2 temporal residual block dilation 2 rồi 1. Hai tay chia sẻ residual block. | 3 dãy $T\times192$ |
| Readout | LayerNorm, 3 linear head 192→43/45/45. Đặt lại thân 30, trái 45, phải 45, jaw + expression 13. | $\hat x\in\mathbb R^{T\times133}$ |

Residual block temporal là pre-LN, Conv1D $k=3$ same padding, GELU, Conv1D $k=1$, cộng residual. Transformer là pre-LN, multi-head attention hai chiều, residual, pre-LN, FFN GELU chiều 4×, residual, dropout 0,1. Không dùng RoPE trên trục 4 phần. Không có skip từ encoder qua decoder ngoài $z$. Zero padding sau từng conv và sublayer, bỏ key padding khỏi softmax. Khi chạy attention theo phần chỉ xử lý mốc có thật để tránh softmax toàn âm vô cùng. Chạy từng clip riêng phải khớp khi ghép batch ở eval mode.

**Ví dụ** $T=120$ cho $S=60$. Student giữ 5.760 số thực so với 15.960 ở pose gốc. Số hệ số mỗi frame tương đương 48, giảm 2,77 lần. Số này không phải bitrate vì chưa lượng tử hóa. Teacher MaDiS có 60 mốc ở lần giảm đầu và 30 ở lần giảm cuối. Uni-Sign trả 120 mốc trước khi pool. Không pad 30 thành 60 để tạo thêm supervision giả.

## 3. Loss hình học và khả năng tái tạo

Tất cả loss lấy trung bình trên phần tử hợp lệ của từng câu rồi trung bình các câu. $h_\delta$ là SmoothL1 với beta $\delta$. Tách jaw và expression khỏi thân trong loss ngay cả khi dùng chung head. $R$ là trung bình có trọng số theo bốn vùng 30/45/45/13 với trọng số 0,25/0,30/0,30/0,15. $R$ áp trên lỗi tham số chuẩn hóa. $\Delta$ tính theo frame sau crop, không diễn giải là vận tốc vật lý theo giây.

$$
L_{par}=R(h_{0.1}(\hat x-x))+0.5R(h_{0.1}(\Delta\hat x-\Delta x))
+0.1R(h_{0.1}(\Delta^2\hat x-\Delta^2 x)).
$$

Từ bản giải chuẩn hóa, chuyển 41 bộ axis-angle thành ma trận quay. Dùng loss chordal bình phương $L_R=\mathrm{mean}_j\|\hat R_j-R_j\|_F^2/8$ để tránh đạo hàm acos ở biên. Dùng cùng quy ước pose mean ở hai vế. Với FK, dựng layer khả vi cùng tham số [SOKE](../../src/slp/evaluation/smplx_fk.py) trong method, không truyền prediction qua wrapper NumPy/no_grad. Tính FP32 trên tối đa 32 frame chọn đều ngẫu nhiên không hoàn lại mỗi clip mỗi update. Chia chunk 16 frame khi thiếu VRAM. Loss velocity và acceleration tham số vẫn dùng mọi frame hợp lệ.

| Thành phần | Đại lượng đo và chuẩn hóa trước loss |
|---|---|
| $L_B$ | Mean khoảng cách Euclid giữa 12 khớp thân tương đối pelvis, chia 0,10 m. |
| $L_H$ | Hai tay 21 điểm tương đối wrist, chia 0,03 m. Trọng số đầu ngón 2, điểm còn lại 1, chia tổng trọng số. |
| $L_C$ | Mean L1 của vector gồm hai cổ tay trừ cổ (joint 12), trái trừ phải, mỗi cổ tay trừ mũi, tổng 15 chiều, chia 0,10 m. |
| $L_P$ | $1-\cos$ giữa pháp tuyến lòng bàn tay thực và dựng lại. Lấy tích có hướng của vector wrist→index MCP và wrist→pinky MCP, cùng thứ tự hai vế. Bỏ mẫu suy biến theo GT với chuẩn tích dưới $10^{-6}$ m², chuẩn hóa prediction có epsilon. |

$$
L_{rec}=L_{par}+0.1L_R+0.25L_B+0.35L_H+0.2L_C+0.05L_P.
$$

Các mẫu số là thang tham khảo để loss có cỡ gần nhau. Ghi giá trị chưa nhân hệ số và chuẩn gradient. Không tối ưu trực tiếp DTW vì reconstruction đã có đúng cặp frame và DTW có thể che lệch pha. Nếu phát hiện jitter từ fitted labels, so bỏ acceleration hoặc giảm trọng số thay vì làm mượt nhãn cả benchmark.

## 4. Dẫn hướng theo thông tin của từng teacher

Mỗi teacher đã đóng băng, `eval()`, không dùng augmentation khác pha với student. Dùng [adapter](02_teachers.md) cho $F_b,F_l,F_r\in\mathbb R^{S\times512}$ và $F_c\in\mathbb R^{S\times768}$. Trừ mean và chia std từng kênh teacher tính trên train hợp lệ, sàn $10^{-4}$. Loại kênh gần hằng khi so cosine. Mỗi nhánh có linear projector $P_p:24\rightarrow d_p$ không bias, bỏ sau train. $n(v)=v/\max(\|v\|_2,10^{-6})$. Student dùng latent sạch trước nhiễu, với VAE dùng mean.

$$
A_p=\mathrm{mean}_i[1-n(P_p z_{pi})^\top n(F_{pi})-m_a]_+,
\quad
G_p=\mathrm{mean}_{(i,j)\in\Omega}
[|n(z_{pi})^\top n(z_{pj})-n(F_{pi})^\top n(F_{pj})|-m_g]_+ .
$$

$F$ trong công thức là bản đã chuẩn hóa. $G$ đo trực tiếp trên latent, tránh để head linh hoạt hấp thụ hết ràng buộc. $\Omega$ gồm cặp trong cùng câu, không diagonal hoặc padding. Lấy tối đa 64 cặp mỗi clip, một nửa cách 1–4 mốc, một nửa cách từ 5 mốc. Nếu thiếu dùng mọi cặp thuộc nhóm đó, trung bình riêng mỗi nhóm rồi trung bình các nhóm tồn tại. Giữ cùng bộ cặp cho các teacher.

Đối với $c$, chỉ buộc quan hệ $G_c$ và hướng thay đổi theo thời gian
$$
V_c=\mathrm{mean}_{i>0}(1-n(P_c\Delta z_{ci})^\top n(\Delta F_{ci})).
$$
Bỏ mục có chuẩn sai phân teacher dưới $10^{-4}$. Ngưỡng và lựa chọn này cần ablation với $A_c$. Căn chỉnh thay đổi làm giảm nguy cơ ép một hình chiếu 2D tĩnh lên toàn bộ latent 3D, nhưng có thể khuếch đại nhiễu khi chuyển động yếu.

$$
L_{guide}=0.2(A_b+0.5G_b)+0.25(A_l+0.5G_l)+0.25(A_r+0.5G_r)+0.30(G_c+0.5V_c).
$$

Khi tắt nhánh, chuẩn hóa lại tổng trọng số các nhóm còn bật về 1. Nếu tắt tất cả thì $L_{guide}=0$. Trong [VA-VAE mục 5](https://arxiv.org/abs/2501.01423), mốc ảnh là 0,5/0,25. Dùng $m_a=m_g=0$ trước, theo kết quả cũ ở [03](03_data_benchmark.md). Thử margin nhỏ 0,05/0,02 và báo tỷ lệ cặp còn vi phạm. Với guided arm đo

$$
w=\operatorname{stopgrad}\left(\operatorname{clip}
\left(\frac{\|\nabla_z L_{rec}\|_2}{\|\nabla_z L_{guide}\|_2+10^{-6}},0.1,10\right)\right).
$$

Tính trên latent sạch bằng autograd.grad FP32 mỗi 20 update, lấy EMA 0,9 khởi tạo từ phép đo đầu. Với VAE dùng gradient theo mean ở cả hai vế. Nếu guide bằng 0 bỏ bước tính. Hệ số $\lambda=0$ đến step 2.000, tăng tuyến tính đến 0,1 tại 6.000 rồi giữ. $L_{codec}=L_{rec}+\lambda w L_{guide}$. So một nhánh giữ $w=1$ để nhận diện hiệu ứng adaptive. Đo cosine gradient rec–guide từng nhóm. Nếu hai gradient xung đột kéo dài, thử giảm hệ số của nhóm đó một nửa với cùng budget tuning cho baseline.

### Ba biến thể có mục đích rõ

1. **VAE.** Đổi linear cuối thành hai đầu mean và logvar. Clamp logvar vào [−12,4]. $z=\mu+\exp(0.5\ell)\epsilon$, $\epsilon\sim N(0,I)$. Thêm $\beta\,\mathrm{mean}_{B,S,D}(\mu^2+\exp\ell-1-\ell)/2$ trên mốc hợp lệ. Warmup $\beta$ từ 0 đến $10^{-4}$ trong 5k step. So $10^{-5}$ nếu posterior kém. Flow và đánh giá codec dùng $\mu$. Ghi rõ phép mean để tránh nhầm với KL sum trên 96 kênh.
2. **SSL dự đoán phần bị che.** Sau bước 6k, trên 25% batch thêm view thứ hai. Xác suất 0,5 che một chuỗi ngón trên mọi frame của một bên, 0,25 che cả một tay trong 8–24 frame, 0,25 che một cặp khớp cánh tay suốt clip. Chọn ngón theo thứ tự SMPL-X, che cả ba kênh mỗi khớp và vận tốc phụ thuộc chúng, thay bằng learned mask trước stem. Predictor 2 temporal block width 192 đọc fusion token của view che, linear dự đoán đặc trưng teacher sạch của phần bị che, cosine trên mốc chịu ảnh hưởng, hệ số 0,05. So với target EMA của student sạch (momentum 0,996→1, projection về cùng 192D trước đối chiếu bằng LayerNorm và SmoothL1). Đây là nhánh kiểu JEPA. Mặc định chỉ dùng teacher công khai và reconstruction sạch. Không che rồi bắt decoder đoán chính xác mọi ngón từ chữ.
3. **Độ bền decoder.** Sau 10k step thử thêm nhiễu khi decode ở 25% clip AE, std 0,05 nhân std từng kênh latent EMA train, stopgrad stats. Loss alignment luôn dùng latent sạch. Thử thêm fine-tune riêng decoder trên dự đoán flow tại [05](05_flow.md) nếu reconstruction sạch tốt mà mẫu sinh xấu. Không bật đồng thời nhiều thay đổi trong phép thử đầu.

## 5. Khi nào mới tách ba encoder hoàn toàn?

So cùng tổng 96 kênh và cùng flow. (i) Encoder phẳng toàn 133D dùng một temporal trunk, head 96. (ii) Ba trunk riêng, mỗi nhánh 32D, decoder chung, không có phối hợp trước latent. (iii) Ba trunk riêng có $z_c$, giữ 24×4. (iv) Kiến trúc đề xuất chia sẻ tay và có $z_c$. (v) Chia sẻ tay, bỏ $z_c$, 32×3. Điều chỉnh width trunk để số tham số codec trong ±5% nếu khả thi, báo cả chi phí tính thực. So iii–iv để đo chia sẻ, ii–iii và v–iv để đo fusion dưới cùng dung lượng, lặp so với thêm token không nhận thông tin chéo để tách hiệu ứng phân bổ chiều.

Đối chứng khó hơn là **đổi chéo teacher**. Cho $z_l,z_r$ học theo nhánh tay Uni-Sign 256D, còn $z_c$ học theo ba đặc trưng MaDiS ghép lại 1536D. Chỉ đổi chiều ra projector, giữ nguyên $A,G,V$, sampling và ngân sách. Nếu hướng dẫn đúng vai trò thực sự quan trọng, cấu hình chính phải tốt hơn đổi chéo về lỗi ngón và quan hệ tay–thân. Nếu chỉ số không khác, ưu tiên một teacher để giảm chi phí.

Chỉ chọn tay độc lập nếu cải thiện nhất quán cả tay chủ động và tay hỗ trợ qua nhiều seed, không đánh đổi đồng bộ hai tay hoặc BT. Định nghĩa tay hoạt động nhiều hơn theo tổng đường đi đầu ngón trên GT chỉ để phân tầng đánh giá. Khi chỉ một bên cải thiện, thử giữ backbone chung và tăng kích thước adapter bên trước khi nhân đôi toàn bộ mạng.
