# M1: SignRAE: Self Supervised Learning in Sign Language Representations + Flow Matching in Latent Space

## 1. Bài toán và tổng quan phương pháp

SignRAE sinh một chuỗi chuyển động ký hiệu 3D từ câu văn bản $s$ và ngôn ngữ ký hiệu đích $\ell$. Ký hiệu $X=(x_1,\ldots,x_T)\in\mathbb R^{T\times133}$ là chuỗi tư thế tham chiếu sau tiền xử lý, với $x_i$ là tư thế tại khung hình $i$ và $T$ là số khung hình. Khi suy luận, mô hình dự đoán số khung hình $\widehat T$ từ câu, sau đó sinh chuỗi $\widehat X\in\mathbb R^{\widehat T\times133}$. Cấu hình chính được huấn luyện bằng chuyển động và câu văn bản đi kèm. Gloss, tức nhãn dùng để phiên âm các đơn vị ký hiệu, chỉ xuất hiện trong một biến thể có giám sát bổ sung.

Phương pháp gồm ba giai đoạn. Đầu tiên, Sign-JEPA học biểu diễn chuyển động từ các đoạn ký hiệu bị che theo nhóm giải phẫu. Tiếp theo, bộ nén và bộ giải mã học cách biểu diễn mỗi khung hình bằng một vector 64 chiều đủ để tái tạo tư thế. Cuối cùng, một Transformer học biến nhiễu Gaussian thành cả chuỗi vector 64 chiều dựa trên câu và ngôn ngữ đích. Hai giai đoạn đầu học trên chuyển động gộp từ nhiều ngôn ngữ. Giai đoạn cuối học trên các cặp câu và chuyển động của từng bộ dữ liệu. Thiết kế kế thừa cách học biểu diễn rồi nén đặc trưng của MoRAE và tổ chức việc che chuyển động theo các phần cơ thể liên quan đến động tác ký hiệu. [MoRAE, Zhu và cộng sự](https://doi.org/10.48550/arXiv.2607.29180)

## 2. Biểu diễn tư thế và dữ liệu

Mỗi khung hình lấy 133 tham số từ bản khớp mô hình cơ thể SMPL-X do SOKE cung cấp. Trong 133 tham số có 123 tọa độ biểu diễn 41 phép quay theo dạng trục–góc và 10 hệ số biểu cảm khuôn mặt. Một phép quay có ba tọa độ. Tư thế gốc, thân dưới và tham số hình dáng cơ thể được lược khỏi vector đầu ra. Dữ liệu giữ các tham số cần để mô tả chuyển động thân trên, cấu hình ngón tay, hàm và biểu cảm. [SMPL-X, Pavlakos và cộng sự](https://arxiv.org/abs/1904.05866), [SOKE, Zuo và cộng sự](https://arxiv.org/abs/2411.17799)

| Thành phần | Cấu trúc của mỗi khung hình | Số chiều |
| --- | --- | ---: |
| Thân trên | Cổ, hai vùng xương đòn, đầu, hai vai, hai khuỷu tay và hai cổ tay | 30 |
| Bàn tay trái | Ba khớp trên mỗi ngón của năm ngón | 45 |
| Bàn tay phải | Ba khớp trên mỗi ngón của năm ngón | 45 |
| Khuôn mặt | Ba tọa độ quay của hàm và mười hệ số biểu cảm | 13 |
| Tổng | 41 phép quay và 10 hệ số biểu cảm | 133 |

Gọi $y_{ij}$ là tham số SMPL-X thứ $j$ của khung $i$. Tư thế dùng để học là $x_{ij}=(y_{ij}-m^{\mathrm{pose}}_j)/s^{\mathrm{pose}}_j$, trong đó $m^{\mathrm{pose}}_j$ và $s^{\mathrm{pose}}_j$ là trung bình và độ lệch chuẩn của kênh tương ứng do SOKE cung cấp. Với How2Sign, đoạn quay ở $f>24$ khung hình/giây được lấy lại $n'=\lfloor24n/f\rfloor$ khung từ $n$ khung gốc, với chỉ số gốc $\lfloor kn/n'\rfloor$ cho $k=0,\ldots,n'-1$. Các đoạn How2Sign có bản khớp SMPL-X lỗi theo danh sách của SOKE được loại khỏi dữ liệu. Trên cả ba bộ dữ liệu, đoạn ngắn hơn 40 hoặc dài hơn 400 khung được lấy lại theo các chỉ số nguyên cách đều trên toàn đoạn để đạt cận tương ứng. Đoạn trong khoảng này được cắt ở giữa để số khung là bội số của 4. [SOKE, Zuo và cộng sự](https://arxiv.org/abs/2411.17799)

| Bộ dữ liệu | Câu văn bản | Ngôn ngữ ký hiệu đích | Tập huấn luyện | Tập phát triển |
| --- | --- | --- | ---: | ---: |
| Phoenix-2014T | Tiếng Đức | DGS | 7.092 | 519 |
| CSL-Daily | Tiếng Trung | CSL | 18.399 | 1.077 |
| How2Sign | Tiếng Anh | ASL | 30.938 | 1.722 |
| Tổng | | | 56.429 | 3.318 |

Sign-JEPA và bộ tự mã hóa lấy mẫu trên tập huấn luyện gộp. Mỗi lần lấy một đoạn, độ dài cửa sổ được rút đều theo số nguyên từ 32 đến 400. Nếu đoạn dài hơn cửa sổ, vị trí bắt đầu được chọn đều trong các vị trí hợp lệ. Đoạn ngắn hơn hoặc bằng cửa sổ được giữ nguyên. Flow Matching dùng toàn bộ đoạn sau tiền xử lý để học cả chuyển động và độ dài. Khi xếp các chuỗi độ dài khác nhau vào cùng một lô, mặt nạ khung hợp lệ loại các vị trí đệm khỏi khóa attention và các hàm mất mát theo khung.

## 3. Sign-JEPA học biểu diễn chuyển động

### 3.1 Che quỹ đạo theo nhóm giải phẫu

Đầu vào của bộ mã hóa tại khung $i$ là $u_i=[x_i,\Delta x_i]\in\mathbb R^{266}$, với $\Delta x_1=0$ và $\Delta x_i=x_i-x_{i-1}$ khi $i>1$. Sai phân cung cấp thay đổi của các tham số tư thế giữa hai khung liên tiếp. Mỗi chuỗi có một vector đầu vào cho mỗi khung hình.

Sign-JEPA chia 133 kênh tư thế thành 42 nhóm. Mỗi phép quay là một nhóm, kể cả phép quay hàm. Mười hệ số biểu cảm tạo thành nhóm còn lại. Với mỗi đoạn, mô hình chọn một trong ba cách gom nhóm, sau đó xáo trộn các đơn vị và che lần lượt tới khi che ít nhất $\operatorname{round}(0.30\times42)=13$ nhóm. Mỗi đơn vị được che trọn vẹn. Số nhóm thực tế có thể vượt 13 khi đơn vị được chọn gồm nhiều khớp.

| Đơn vị che | Xác suất | Thành phần |
| --- | ---: | --- |
| Từng nhóm | 0,4 | Mỗi phép quay hoặc nhóm biểu cảm được chọn riêng. |
| Chuỗi khớp | 0,4 | Hai chuỗi từ vùng xương đòn đến cổ tay, một chuỗi cổ–đầu–hàm, từng ngón tay gồm ba khớp và nhóm biểu cảm. |
| Toàn bàn tay | 0,2 | Mỗi bàn tay là một đơn vị 15 khớp. Các nhóm thân trên, hàm và biểu cảm được chọn riêng. |

Với mặt nạ $M\in\{0,1\}^{266}$ sau khi mở rộng sang từng kênh và vector thay thế học được $a\in\mathbb R^{266}$, đầu vào của nhánh học là

$$
\widetilde u_i=(1-M)\odot u_i+M\odot a,\qquad i=1,\ldots,T.
$$

Mặt nạ $M$ được giữ cố định trong cả đoạn và áp dụng đồng thời lên tư thế và sai phân của cùng một nhóm. Khi một ngón bị che, các ngón còn thấy cung cấp ngữ cảnh cho cấu hình bàn tay. Khi cả bàn tay bị che, cánh tay, thân và tay đối diện cung cấp ngữ cảnh cho chuyển động của nó. Việc che cả quỹ đạo ngăn nhánh học đọc trực tiếp các kênh bị che ở khung hình lân cận. [I-JEPA, Assran và cộng sự](https://arxiv.org/abs/2301.08243), [MoRAE, Zhu và cộng sự](https://doi.org/10.48550/arXiv.2607.29180)

### 3.2 Kiến trúc và mục tiêu dự đoán

Hai bộ mã hóa $E_\theta$ và $E_{\bar\theta}$ có cùng kiến trúc. Mỗi bộ chiếu đầu vào từ 266 lên 768 chiều rồi xử lý chuỗi bằng 8 khối Transformer, mỗi khối có 12 đầu attention, 64 chiều trên mỗi đầu và mạng truyền thẳng $768\to3072\to768$ với GELU. Attention theo hai chiều thời gian cho phép mỗi khung dùng ngữ cảnh của cả đoạn. Mã vị trí xoay (RoPE) đưa thứ tự thời gian vào các truy vấn và khóa. Nhánh học $E_\theta$ nhận đoạn bị che $\widetilde U$. Nhánh đích $E_{\bar\theta}$ nhận đoạn đầy đủ $U$.

Bộ dự đoán $P_\psi$ chiếu đặc trưng của nhánh học từ 768 xuống 384 chiều, xử lý qua 6 khối Transformer với 6 đầu attention, 64 chiều trên mỗi đầu, RoPE và mạng truyền thẳng $384\to1536\to384$. Sau chuẩn hóa lớp, một phép chiếu đưa kết quả về 768 chiều. Đặc trưng đích lấy từ đầu ra khối cuối của nhánh đích, qua lớp chuẩn hóa cuối của bộ mã hóa và một phép chuẩn hóa lớp không có tham số affine. Gọi $R=P_\psi(E_\theta(\widetilde U))$ và $Y=\operatorname{LN}_0(E_{\bar\theta}(U))$. Với $\mathcal I$ là tập cặp chỉ số đoạn–khung hợp lệ trong một nhóm tính mất mát, mục tiêu là

$$
\mathcal L_{\mathrm{JEPA}}=
\frac{1}{768|\mathcal I|}
\sum_{(b,i)\in\mathcal I}\sum_{j=1}^{768}
\rho(R_{bij}-Y_{bij}).
$$

Hàm Smooth L1 ở đây là $\rho(e)=e^2/2$ nếu $|e|<1$ và $\rho(e)=|e|-1/2$ nếu $|e|\ge1$. Hàm mất mát dùng đặc trưng của mọi khung hợp lệ vì mô hình biểu diễn mỗi khung bằng một vector tổng hợp từ nhiều nhóm khớp. Các vector đích từ đoạn đầy đủ cung cấp tín hiệu học cho nhánh chỉ quan sát một phần chuyển động.

Nhánh đích khởi tạo bằng bản sao của nhánh học. Gradient cập nhật $\theta$, $\psi$ và vector che $a$. Sau mỗi bước tối ưu $k$, trọng số nhánh đích được cập nhật theo trung bình trượt hàm mũ (EMA)

$$
\bar\theta_k=m_k\bar\theta_{k-1}+(1-m_k)\theta_k,\qquad
m_k=0.996+0.004\frac{k}{60{,}000}.
$$

EMA làm cho biểu diễn đích thay đổi dần cùng nhánh học. Giai đoạn tiếp theo giữ cố định bộ mã hóa nhánh đích ở bước 60.000. [I-JEPA, Assran và cộng sự](https://arxiv.org/abs/2301.08243)

## 4. Nén và tái tạo chuyển động

### 4.1 Từ biểu diễn tự giám sát đến latent theo khung hình

Cho bộ mã hóa đã cố định đọc đoạn đầy đủ. Gọi $H^{(r)}\in\mathbb R^{T\times768}$ là đầu ra của khối $r$ trước lớp chuẩn hóa cuối. Đặc trưng cho bộ nén là tổng đầu ra ở bốn khối cuối, sau đó chuẩn hóa trên 768 chiều tại từng khung.

$$
H=\operatorname{LN}_0\!\left(\sum_{r=5}^{8}H^{(r)}\right).
$$

Bộ nén thực hiện một lớp attention theo thời gian, có 24 đầu, tổng chiều attention là 3.072 và mỗi đầu có 128 chiều. Các phép chiếu truy vấn, khóa và giá trị mở rộng từ 768 lên 3.072 chiều. Sau attention có RoPE, phép chiếu đầu ra đưa kết quả về 768 chiều. Bộ nén cộng kết quả này với $H$, chuẩn hóa rồi dùng một lớp tuyến tính $768\to128$ để tạo trung bình $\mu$ và log-phương sai $\omega$ của Gaussian chéo cho từng khung.

$$
G=\operatorname{LN}\bigl(H+\operatorname{Attn}(\operatorname{LN}(H))\bigr),
\qquad [\mu,\omega]=W G+b.
$$

Cả $\mu$ và $\omega$ có kích thước $T\times64$. Log-phương sai được giới hạn trong $[-30,20]$. Bộ nén giảm số chiều của đặc trưng từ 768 xuống 64 cho mỗi khung hình. Số khung và vị trí theo thời gian được giữ nguyên. [MoRAE, Zhu và cộng sự](https://doi.org/10.48550/arXiv.2607.29180)

### 4.2 Bộ giải mã và hàm mất mát

Trong huấn luyện, bộ nén tạo một Gaussian 64 chiều cho mỗi khung hình. Ở chiều latent $j$ của khung $i$ trong đoạn $b$, $\mu_{bij}$ là giá trị trung tâm và $\sigma_{bij}^2=\exp(\omega_{bij})$ là phương sai. Bộ giải mã nhận mẫu $z_{bij}=\mu_{bij}+\sigma_{bij}\xi_{bij}$, với $\xi_{bij}\sim\mathcal N(0,1)$. Công thức này cho phép gradient từ sai số tái tạo cập nhật cả $\mu_{bij}$ và $\sigma_{bij}$. Bộ giải mã $D_\eta$ chiếu $64\to512$, dùng 4 khối Transformer với 8 đầu attention, 64 chiều trên mỗi đầu, RoPE và mạng truyền thẳng $512\to2048\to512$. Sau chuẩn hóa lớp, phép chiếu $512\to133$ trả về chuỗi tư thế $\widehat X=D_\eta(Z)$.

**Mục tiêu huấn luyện.** Bộ nén và bộ giải mã cùng tối thiểu hóa $\mathcal L_{\mathrm{AE}}$. Hạng tái tạo yêu cầu latent giữ đủ thông tin về tư thế gốc và cập nhật cả hai mô-đun. Hạng Kullback–Leibler (KL) tác động trực tiếp lên bộ nén vì tâm và độ phân tán của latent do bộ nén dự đoán.

$$
\mathcal L_{\mathrm{AE}}
=\mathcal L_{\mathrm{rec}}+\beta\,\mathcal L_{\mathrm{KL}},
\qquad \beta=10^{-4}.
$$

**Mất mát tái tạo $\mathcal L_{\mathrm{rec}}$.** Với mỗi khung hợp lệ, mô hình so từng tham số tư thế dự đoán $\widehat x_{bij}$ với tham số tham chiếu $x_{bij}$, bình phương chênh lệch rồi lấy trung bình trên tất cả các khung và 133 kênh tư thế.

$$
\mathcal L_{\mathrm{rec}}
=\frac{1}{133|\mathcal I|}
\sum_{(b,i)\in\mathcal I}\sum_{j=1}^{133}
\left(\widehat x_{bij}-x_{bij}\right)^2.
$$

Ví dụ, nếu bộ giải mã dựng sai góc gập của một ngón tay, các kênh quay tương ứng đóng góp vào sai số. Gradient hướng bộ nén giữ lại thông tin về góc gập và hướng bộ giải mã sử dụng thông tin đó. Mỗi tọa độ chuẩn hóa có cùng trọng số. Thân trên, tay trái, tay phải và mặt lần lượt góp 30, 45, 45 và 13 kênh vào phép lấy trung bình.

**Mất mát Kullback–Leibler $\mathcal L_{\mathrm{KL}}$.** Gọi $q_{bi}$ là Gaussian chéo mà bộ nén tạo cho khung $(b,i)$ và $p=\mathcal N(0,I_{64})$ là Gaussian chuẩn dùng làm phân bố tham chiếu. Mô hình tính $\operatorname{KL}(q_{bi}\|p)$ bằng cách cộng đóng góp của 64 chiều latent, rồi lấy trung bình trên các khung hợp lệ. Hai phân bố có cùng tâm và phương sai trên mọi chiều thì KL bằng 0.

$$
\begin{aligned}
\operatorname{KL}(q_{bi}\|p)
&=\sum_{j=1}^{64}\biggl[
\underbrace{\tfrac12\mu_{bij}^{2}}_{\text{(a)}}
+\underbrace{\tfrac12\!\left(\sigma_{bij}^{2}-\log\sigma_{bij}^{2}-1\right)}_{\text{(b)}}
\biggr],\\[4pt]
\mathcal L_{\mathrm{KL}}
&=\frac{1}{|\mathcal I|}\sum_{(b,i)\in\mathcal I}\operatorname{KL}(q_{bi}\|p).
\end{aligned}
$$

- **(a) Lệch tâm.** Hạng $\mu_{bij}^2/2$ tăng khi trung bình của một chiều latent xa 0. Ví dụ, nếu $\mu_{bij}=2$ và $\sigma_{bij}^2=1$, chiều đó đóng góp 2 vào KL của khung, toàn bộ từ phần lệch tâm.
- **(b) Lệch phương sai.** Hạng $(\sigma_{bij}^2-\log\sigma_{bij}^2-1)/2$ nhỏ nhất và bằng 0 tại $\sigma_{bij}^2=1$. Khi phương sai rất lớn, số hạng $\sigma_{bij}^2$ làm chi phí tăng. Khi phương sai tiến về 0, số hạng $-\log\sigma_{bij}^2$ làm chi phí tăng vì Gaussian thu hẹp quanh một giá trị. Hằng số $-1$ đặt chi phí bằng 0 tại phương sai 1.

Trong tính toán, bộ nén trả về $\omega_{bij}=\log\sigma_{bij}^2$, nên biểu thức bên trong tổng có dạng $\mu_{bij}^2+e^{\omega_{bij}}-\omega_{bij}-1$ trước khi nhân với $1/2$. Hệ số $\beta=10^{-4}$ làm nhẹ đóng góp của KL vào mục tiêu tổng, để bộ nén vẫn có thể dịch tâm hoặc điều chỉnh phương sai khi điều đó giúp tái tạo chuyển động. Khi kiểm định bộ tự mã hóa, bộ giải mã dùng trung bình $\mu$ và mô hình được chọn theo MSE tái tạo thấp nhất. Bộ nén và bộ giải mã được cố định sau bước chọn này.

### 4.3 Tọa độ dùng cho Flow Matching

Bộ sinh học trên trung bình Gaussian của các đoạn đầy đủ. Với mỗi bộ dữ liệu, gọi $m_j^{\mathrm{lat}}$ và $s_j^{\mathrm{lat}}$ là trung bình và độ lệch chuẩn của kênh $j$ tính trên các khung huấn luyện. Mỗi đoạn được biểu diễn trong tọa độ chuẩn hóa bằng

$$
Q_{ij}=\frac{\mu_{ij}-m_j^{\mathrm{lat}}}{\widetilde s_j^{\mathrm{lat}}},
\qquad \widetilde s_j^{\mathrm{lat}}=\max(s_j^{\mathrm{lat}},0.01),
\qquad Q\in\mathbb R^{T\times64}.
$$

Phép chuẩn hóa này đưa các kênh latent về thang đo tương tự nhau để học trường vận tốc. Bộ sinh của mỗi tập dùng thống kê từ tập huấn luyện tương ứng. Giai đoạn huấn luyện tiếp trên CSL-Daily giữ bộ thống kê CSL-Daily đã dùng từ giai đoạn trước để bảo toàn hệ tọa độ của mô hình.

## 5. Sinh chuyển động bằng Flow Matching

### 5.1 Đường đi từ nhiễu đến chuyển động

Với một đoạn huấn luyện có latent chuẩn hóa $Q$, rút ma trận nhiễu $\varepsilon\in\mathbb R^{T\times64}$ với các phần tử độc lập theo $\mathcal N(0,1)$ và một giá trị $\tau\sim\mathcal U[0,1]$ cho cả đoạn. Chỉ số $i$ biểu thị vị trí khung hình trong đoạn. Biến $\tau$ biểu thị tiến độ biến đổi từ nhiễu sang chuyển động. Đường đi huấn luyện và vận tốc đích là

$$
Q_\tau=(1-\tau)\varepsilon+\tau Q,\qquad
v^\star=\frac{\mathrm d Q_\tau}{\mathrm d\tau}=Q-\varepsilon.
$$

Transformer dự đoán trường vận tốc $v_\phi(Q_\tau,\tau,s,\ell)\in\mathbb R^{T\times64}$. Khi biết $Q_\tau$ và điều kiện văn bản, mô hình học hướng di chuyển trong không gian latent cho từng khung. Các khung của một đoạn cùng chia sẻ $\tau$, nhờ đó mô hình xử lý sự phối hợp trong toàn bộ chuỗi ở cùng một thời điểm của quá trình sinh.

$$
\mathcal L_{\mathrm{FM}}
=\frac{1}{64|\mathcal I|}\sum_{(b,i)\in\mathcal I}
\left\|v_\phi(Q_{b,\tau_b},\tau_b,s_b,\ell_b)_i
      -(Q_{bi}-\varepsilon_{bi})\right\|_2^2.
$$

Hàm mất mát so **vận tốc dự đoán** với **vận tốc đích** ở từng khung hình. Chỉ số $b$ xác định đoạn huấn luyện và $i$ xác định khung hình trong đoạn đó.

- **Trạng thái đầu vào $Q_{b,\tau_b}$.** Đây là cả chuỗi latent của đoạn $b$ tại tiến độ $\tau_b$, được tạo bằng cách trộn nhiễu ban đầu $\varepsilon_b$ với latent chuyển động tham chiếu $Q_b$. Mọi khung trong đoạn dùng cùng $\tau_b$. Mô hình nhận cả chuỗi để dự đoán vận tốc của mỗi khung dựa trên ngữ cảnh của các khung còn lại.
- **Điều kiện $\tau_b$, $s_b$ và $\ell_b$.** $\tau_b$ cho biết mô hình đang ở mức pha trộn nào giữa nhiễu và chuyển động. Câu $s_b$ cung cấp nội dung cần diễn đạt, còn $\ell_b$ xác định ngôn ngữ ký hiệu đích.
- **Vận tốc dự đoán $v_\phi(Q_{b,\tau_b},\tau_b,s_b,\ell_b)_i$.** $v_\phi$ là bộ sinh với tham số học được $\phi$. Chỉ số $i$ ở ngoài dấu ngoặc lấy vector 64 chiều mà bộ sinh trả về cho khung đó. Mỗi phần tử mô tả tốc độ và chiều thay đổi của một tọa độ latent khi tăng $\tau_b$.
- **Vận tốc đích $Q_{bi}-\varepsilon_{bi}$.** $Q_{bi}$ là latent chuẩn hóa của khung tham chiếu và $\varepsilon_{bi}$ là nhiễu ban đầu tại cùng vị trí khung. Hiệu của hai vector cho biết hướng và độ lớn cần dịch chuyển từ nhiễu đến tham chiếu. Với đường đi tuyến tính, vận tốc đích của cặp này giữ nguyên ở mọi $\tau_b$.
- **Sai số và phép lấy trung bình.** Bình phương chuẩn Euclid $\|\cdot\|_2^2$ cộng bình phương sai lệch trên 64 chiều của một khung. Tổng theo $(b,i)\in\mathcal I$ chỉ tính các khung hợp lệ. Chia cho $64|\mathcal I|$ cho sai số bình phương trung bình trên mỗi tọa độ latent có dữ liệu.

Xét một tọa độ có nhiễu ban đầu $-0.5$ và đích $1.5$. Tại $\tau_b=0.25$, tọa độ đầu vào bằng $0$, còn vận tốc đích bằng $2$. Nếu mô hình dự đoán vận tốc $1.8$, tọa độ đó đóng góp $(1.8-2)^2=0.04$ vào tổng sai số trước khi lấy trung bình. Tối thiểu hóa sai số này trên nhiều đoạn, mẫu nhiễu và giá trị $\tau_b$ dạy bộ sinh cách cập nhật latent theo câu từ đầu đến cuối quá trình sinh.

Ở đây, vận tốc là đạo hàm theo $\tau$ trong không gian latent. Sai phân $\Delta x_i$ của Sign-JEPA đo thay đổi tham số tư thế giữa hai khung hình của video. [Flow Matching, Lipman và cộng sự](https://arxiv.org/abs/2210.02747)

### 5.2 Điều kiện hóa bằng văn bản và ngôn ngữ ký hiệu

Câu được mã hóa bằng bộ mã hóa mBART. Bộ mã hóa có 12 lớp, độ rộng 1.024, 16 đầu attention và mạng truyền thẳng rộng 4.096. Câu được giới hạn ở 128 token và mã hóa với nhãn ngôn ngữ văn bản tương ứng là tiếng Đức, tiếng Trung hoặc tiếng Anh. Đầu ra $E=(e_1,\ldots,e_L)\in\mathbb R^{L\times1024}$ là các vector token đã có ngữ cảnh. mBART được tinh chỉnh cùng bộ sinh với tốc độ học bằng một phần mười tốc độ học của DiT. [mBART, Liu và cộng sự](https://doi.org/10.1162/tacl_a_00343)

Văn bản đi vào DiT ở hai mức. Ở mức toàn câu, trung bình các vector token hợp lệ $\bar e$ được chiếu xuống 512 chiều và cộng với vector học được của ngôn ngữ ký hiệu đích $e^{\mathrm{sign}}_\ell$ và vector tiến độ $\gamma(\tau)$.

$$
c_\tau=W_{\mathrm{sent}}\bar e+b_{\mathrm{sent}}
         +e^{\mathrm{sign}}_\ell+\gamma(\tau)\in\mathbb R^{512}.
$$

Tiến độ dùng 256 đặc trưng sin–cos tính từ $1000\tau$, theo sau là mạng $256\to512\to512$ với SiLU. Ở mức từng token, mỗi $e_j$ được chiếu từ 1.024 xuống 512 chiều rồi chuẩn hóa lớp. Trong attention chéo, vector của khung chuyển động làm truy vấn và các vector token làm khóa, giá trị. Cơ chế này cho phép những khung khác nhau sử dụng những phần khác nhau của câu.

Trong huấn luyện, mỗi token của câu đã mã hóa bị loại khỏi tập token dùng để tính điều kiện với xác suất 0,1. Nếu phép lấy mẫu loại toàn bộ token, mặt nạ ban đầu được khôi phục. Với xác suất 0,1 trên mỗi đoạn, DiT bỏ thông tin của cả câu bằng cách đưa trung bình token về 0 trước phép chiếu và chỉ cho attention chéo đọc một token rỗng học được. Hai phép chọn được lấy mẫu riêng. Mã ngôn ngữ ký hiệu và tiến độ vẫn được cấp cho DiT trong trường hợp này. [Classifier-Free Guidance, Ho và Salimans](https://arxiv.org/abs/2207.12598)

### 5.3 Transformer dự đoán vận tốc

Đầu vào $Q_\tau$ được chiếu từ 64 lên 512 chiều và cộng mã vị trí sin–cos theo chỉ số khung. DiT có 12 khối, mỗi khối có 8 đầu cho attention theo thời gian và 8 đầu cho attention chéo. Mỗi đầu có 64 chiều. Mạng truyền thẳng trong mỗi khối có kích thước $512\to2048\to512$ và dùng GELU. Mỗi khối thực hiện attention giữa các khung, attention chéo với văn bản, rồi mạng truyền thẳng. Dropout 0,1 được áp dụng sau khi cộng mã vị trí, trên trọng số attention theo thời gian, trong mạng truyền thẳng và trên đầu ra của ba nhánh trước khi cộng phần dư.

Điều kiện $c_\tau$ sinh các vector dịch $\delta$, co giãn $\alpha$ và hệ số phần dư $g$ riêng cho nhánh attention theo thời gian và nhánh truyền thẳng. Mỗi vector có 512 chiều. Với đặc trưng khung $h_i$, chuẩn hóa lớp thích ứng (adaLN) biến đổi nó thành $(1+\alpha)\odot\operatorname{LN}_0(h_i)+\delta$. Hệ số $g$ nhân với đầu ra của nhánh trước khi cộng trở lại đặc trưng. Attention chéo đọc trực tiếp các token qua một lớp chuẩn hóa riêng. Lớp đầu ra dùng adaLN rồi chiếu $512\to64$. Các phép chiếu tạo tham số điều biến, phép chiếu đầu ra của attention chéo và phép chiếu cuối của DiT được khởi tạo bằng 0. [DiT, Peebles và Xie](https://arxiv.org/abs/2212.09748)

### 5.4 Dự đoán số khung hình

Nhánh độ dài nhận trung bình token mBART và một vector ngôn ngữ ký hiệu 1.024 chiều riêng. Hai vector được cộng rồi chuẩn hóa lớp trước khi đi qua mạng $1024\to512\to1$ với GELU. Đầu ra là $d_\beta(s,\ell)=\widehat{\log T}$. Bias cuối khởi tạo bằng trung bình $\log T$ trên tập huấn luyện. Học trên thang log cho phép biểu diễn thay đổi độ dài theo tỷ lệ.

Trong huấn luyện, nhánh này chia sẻ các vector token và mặt nạ ở mức token với DiT. Với đoạn mà DiT bỏ cả câu, nhánh độ dài vẫn nhận các token hợp lệ sau phép bỏ ở mức token. Trong suy luận, nhánh độ dài dùng toàn bộ các token hợp lệ sau mã hóa.

$$
\mathcal L_{\mathrm{dur}}
=\frac{1}{B}\sum_{b=1}^{B}\bigl|d_\beta(s_b,\ell_b)-\log T_b\bigr|,
\qquad
\mathcal L_{\mathrm{gen}}=\mathcal L_{\mathrm{FM}}+\mathcal L_{\mathrm{dur}},
$$

với $B$ là số đoạn trong nhóm tính mất mát. DiT, nhánh độ dài và mBART được tối ưu đồng thời. Hạng thời lượng có trọng số 1. Hai mạng chuyển động đã học ở các giai đoạn trước giữ cố định trong suốt quá trình này.

## 6. Sinh chuỗi ký hiệu khi suy luận

Từ câu $s$ và ngôn ngữ ký hiệu $\ell$, mô hình dự đoán độ dài $\widehat T=\operatorname{round}(\exp(\operatorname{clip}(d_\beta(s,\ell),\log40,\log400)))$. Cùng giá trị $\widehat T$ xác định số vector latent được sinh và số khung được giải mã. Mô hình rút một mẫu $\varepsilon\in\mathbb R^{\widehat T\times64}$ từ Gaussian chuẩn rồi nhân với nhiệt độ $\kappa$, tức $Q^{(0)}=\kappa\varepsilon$. Nhiệt độ là độ lệch chuẩn của nhiễu ban đầu.

Trên đường đi suy luận, DiT được gọi ở mỗi bước với trạng thái hiện tại. Cấu hình dùng cho cả ba bộ dữ liệu tích phân từ 0 đến 1 bằng năm bước Euler có độ dài $1/5$.

$$
Q^{(k+1)}=Q^{(k)}+\tfrac15\,v_\phi(Q^{(k)},k/5,s,\ell),
\qquad k=0,\ldots,4.
$$

Với hệ số classifier-free guidance $w$, trường phối hợp là $v_{\varnothing}+w(v_s-v_{\varnothing})$, trong đó $v_s$ nhận câu và $v_{\varnothing}$ chỉ nhận ngôn ngữ ký hiệu cùng tiến độ. Cấu hình được chọn có $w=1$, nên mỗi bước dùng trực tiếp $v_s$ và cần một lần đánh giá DiT. Nhiệt độ $\kappa$ là 1,0 trên Phoenix-2014T và How2Sign, 0,7 trên CSL-Daily. Một quỹ đạo nhiễu tạo ra một chuỗi cho mỗi câu.

Sau bước cuối, latent được đưa về tọa độ của bộ giải mã bằng $Z_{ij}=Q^{(5)}_{ij}\widetilde s_j^{\mathrm{lat}}+m_j^{\mathrm{lat}}$. Bộ giải mã trả về $\widehat X=D_\eta(Z)\in\mathbb R^{\widehat T\times133}$ trong hệ tư thế chuẩn hóa. Đổi lại thang SMPL-X theo $\widehat y_{ij}=\widehat x_{ij}s_j^{\mathrm{pose}}+m_j^{\mathrm{pose}}$ cho phép dựng chuyển động 3D và tính vị trí khớp.

## 7. Cấu hình huấn luyện và quy trình chọn mô hình

| Mô-đun | Kích thước chính | Số tham số |
| --- | --- | ---: |
| Bộ mã hóa Sign-JEPA | 8 khối, rộng 768, 12 đầu | 56.909.568 mỗi nhánh |
| Bộ dự đoán Sign-JEPA | 6 khối, rộng 384, 6 đầu | 11.238.528 |
| Bộ nén | 1 lớp attention, rộng 3.072, 24 đầu | 9.548.672 |
| Bộ giải mã | 4 khối, rộng 512, 8 đầu | 12.712.069 |
| Bộ mã hóa văn bản mBART | 12 lớp, rộng 1.024, 16 đầu | 171.676.672 |
| DiT | 12 khối, rộng 512, 8 đầu | 71.373.376 |
| Nhánh độ dài | 1 lớp ẩn rộng 512 | 528.385 |

Hai nhánh Sign-JEPA có cùng số tham số, với nhánh đích cập nhật bằng EMA. Vector che học được gồm 266 tham số riêng. Khi sinh ký hiệu, bộ mã hóa chuyển động, bộ dự đoán và bộ nén phục vụ các giai đoạn học. Các mô-đun thực hiện suy luận từ câu là mBART, DiT, nhánh độ dài và bộ giải mã chuyển động.

| Giai đoạn | Số bước cập nhật | Số đoạn mỗi lô | Số bước tăng tốc độ học | Tốc độ học cực đại → cực tiểu | $\beta_1,\beta_2$ của AdamW | Hệ số suy giảm trọng số |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Sign-JEPA | 60.000 | 128 | 3.000 | $2\times10^{-4}\to10^{-5}$ | 0,9 và 0,95 | 0,05 |
| Bộ nén và bộ giải mã | 30.000 | 128 | 1.000 | $2\times10^{-4}\to10^{-5}$ | 0,9 và 0,95 | 0,01 |
| Bộ sinh Phoenix-2014T | 30.000 | 64 | 2.000 | $2\times10^{-4}\to2\times10^{-6}$ | 0,9 và 0,99 | $10^{-5}$ |
| Bộ sinh CSL-Daily | 60.000 | 64 | 2.000 | $2\times10^{-4}\to2\times10^{-6}$ | 0,9 và 0,99 | $10^{-5}$ |
| Bộ sinh CSL-Daily, huấn luyện tiếp | 40.000 | 64 | 500 | $1.5\times10^{-4}\to1.5\times10^{-6}$ | 0,9 và 0,99 | $10^{-5}$ |
| Bộ sinh How2Sign | 40.000 | 64 | 2.000 | $2\times10^{-4}\to2\times10^{-6}$ | 0,9 và 0,99 | $10^{-5}$ |

AdamW dùng lịch tăng tuyến tính rồi giảm theo cosine và giới hạn chuẩn gradient ở 1,0. Hệ số suy giảm trọng số áp dụng cho tham số có ít nhất hai chiều. Hai giai đoạn chuyển động tích lũy gradient theo nhóm tối đa 32 đoạn. Giai đoạn sinh dùng nhóm tối đa 16 đoạn. Các phép tính chính trong huấn luyện dùng bfloat16 trên GPU. Trung bình latent cho Flow Matching được trích xuất trên toàn đoạn ở float32.

Hai giai đoạn học chuyển động dùng 768 đoạn cố định lấy cách đều từ tập phát triển gộp. Sign-JEPA được kiểm định mỗi 2.000 bước và chuyển nhánh đích ở bước cuối sang giai đoạn nén. Bộ tự mã hóa được kiểm định mỗi 1.000 bước và chọn theo MSE tái tạo nhỏ nhất. Trong huấn luyện bộ sinh, EMA với hệ số 0,9999 được áp dụng cho DiT, nhánh độ dài và mBART. Mô hình EMA được kiểm định mỗi 2.000 bước theo $\mathcal L_{\mathrm{FM}}$ trên một tập cố định 256 đoạn phát triển của từng bộ dữ liệu, với cách lấy nhiễu và $\tau$ tái lập giữa các lần kiểm định. Giai đoạn thứ hai của CSL-Daily khởi tạo từ trọng số EMA được chọn ở giai đoạn 60.000 bước.

Thiết lập sinh được chọn trên tập phát triển đầy đủ. Điều kiện chấp nhận là tỷ số tốc độ của cả thân trên và bàn tay đều đạt ít nhất 0,5. Trong các thiết lập đạt điều kiện, chọn DTW-JPE bàn tay thấp nhất và dùng DTW-JPE thân trên để phân giải trường hợp bằng điểm. DTW-JPE tính tổng khoảng cách Euclid trung bình của các điểm khớp trên đường căn chỉnh thời gian tối ưu, rồi lấy trung bình trên các đoạn. Thân trên dùng 12 điểm tương đối với khung chậu. Mỗi bàn tay dùng 21 điểm tương đối với cổ tay, và điểm hai tay được lấy trung bình. Tỷ số tốc độ lấy tốc độ trung bình của chuỗi sinh chia cho tốc độ trung bình của chuỗi tham chiếu. Tọa độ được làm trơn theo thời gian với bộ lọc Gaussian có độ lệch chuẩn hai khung trước khi lấy sai phân. Như vậy, việc chọn thiết lập dựa đồng thời vào khoảng cách hình học và mức chuyển động. [Giao thức đánh giá SOKE](https://arxiv.org/abs/2411.17799)

## 8. Các biến thể nghiên cứu

### 8.1 Dự đoán latent đích và giám sát vị trí khớp

**Dự đoán latent đích.** DiT có thể dự đoán trực tiếp $\widehat Q_1$ từ trạng thái trung gian và học bằng sai số bình phương với $Q$. Trọng số của phép hồi quy là 1 trong thí nghiệm dự đoán đích. Một lựa chọn khác nhân mất mát với $\min(100,(1-\tau)^{-2})$ để bù hệ số quy đổi từ sai số đích sang sai số vận tốc. Với bước Euler trên đường đi tuyến tính, trường vận tốc suy ra là $(\widehat Q_1-Q_\tau)/(1-\tau)$ và $\widehat Q_1$ được dự đoán lại ở mỗi bước. Một quy tắc lấy mẫu khác neo vào mẫu nhiễu ban đầu, dùng $Q^{(k+1)}=(1-\tau_{k+1})Q^{(0)}+\tau_{k+1}\widehat Q_1^{(k)}$. Cả hai cập nhật dự đoán đích tại $\tau_k<1$. [SignNMFlow, He và cộng sự](https://arxiv.org/abs/2609.33339)

**Giám sát vị trí khớp 3D.** Với mô hình vận tốc, latent đích ước lượng là $\widehat Q_1=Q_\tau+(1-\tau)v_\phi(Q_\tau,\tau,s,\ell)$. Khi $\tau\ge0.3$, bộ giải mã cố định chuyển latent này thành tư thế rồi dùng động học thuận SMPL-X khả vi để tính vị trí 3D. Mất mát Smooth L1 so sánh tọa độ theo centimet với tư thế tham chiếu tại 16 khung lấy ở giữa các khoảng thời gian đều nhau. Thân trên được đặt tương đối với khung chậu và mỗi tay tương đối với cổ tay. Trong thí nghiệm trên Phoenix-2014T, các hạng thân và tay lần lượt có trọng số 0,25 và 1,0. Tín hiệu bổ sung đo sai lệch vị trí khớp sau giải mã.

### 8.2 Điều kiện bổ sung và độ dài

**Nhất quán gloss.** Nhánh bổ sung dùng một Transformer nhận diện gloss có 2 lớp, rộng 256, 4 đầu, học trước trên latent của các đoạn có gloss. Sau khi cố định bộ nhận diện, đưa $\widehat Q_1$ qua nhánh này và dùng Connectionist Temporal Classification (CTC) để so chuỗi gloss dự đoán với chú giải của đoạn, bỏ qua các đoạn thiếu chú giải. CTC lấy tổng xác suất của các cách căn chỉnh khung–gloss tương thích với chú giải. Thiết lập của biến thể áp dụng hạng gloss với trọng số 0,1 khi $\tau\ge0.5$, kể từ 5.000 bước cập nhật.

**Tham chiếu chuyển động từ tập huấn luyện.** Một biến thể tìm tối đa ba câu tương tự bằng cosine của vector TF–IDF trên chuỗi con dài 2–4 ký tự, trừ $0.1|\log(1+n_s)-\log(1+n_c)|$ với $n_s,n_c$ là số ký tự của câu truy vấn và câu ứng viên sau chuẩn hóa. Truy vấn huấn luyện loại đoạn hiện tại cùng các câu trùng sau chuẩn hóa. Mỗi chuỗi latent tham chiếu lấy một khung trên bốn, chiếu lên 512 chiều, cộng mã thứ hạng và vị trí rồi qua 2 khối Transformer với 4 đầu attention. Các vector này được đưa vào attention chéo cùng token văn bản. Xác suất bỏ toàn bộ thông tin tham chiếu khi huấn luyện là 0,25.

**Điều chỉnh độ dài.** Nhánh độ dài có thể nhận thêm $\log L-3$ với $L$ là số token hợp lệ trước phép bỏ token, dùng sai số bình phương trên $\log T$ hoặc cộng trung vị sai số $\log T-d_\beta(s,\ell)$ trên tập phát triển vào dự đoán lúc suy luận. Cấu hình chính dùng hồi quy trị tuyệt đối trên $\log T$.

### 8.3 Tổng hợp nhiều mẫu chuyển động

Thí nghiệm trên Phoenix-2014T khảo sát $K\in\{8,16\}$ chuỗi cho mỗi câu ở cùng độ dài dự đoán. Ba cách tổng hợp gồm trung bình trực tiếp các tư thế theo từng khung, chọn mẫu medoid, hoặc tính trung tâm sau căn chỉnh DTW. Medoid là mẫu có tổng khoảng cách DTW tới các mẫu còn lại nhỏ nhất. Với DTW barycenter averaging, khởi tạo trung tâm bằng medoid, căn chỉnh từng mẫu với trung tâm theo khoảng cách các điểm 3D rồi lấy trung bình các vector tư thế khớp với từng khung trung tâm. Thiết lập thực hiện tối đa năm vòng. Phép kiểm tra tiếp theo dùng $K=8$ để so sánh medoid với trung tâm DTW. Các phép so sánh này khảo sát mối quan hệ giữa sai số hình học sau căn chỉnh, mức chuyển động và số mẫu sinh. [DTW barycenter averaging, Petitjean và cộng sự](https://doi.org/10.1016/j.patcog.2010.09.013)
