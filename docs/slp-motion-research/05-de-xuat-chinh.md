# 5 · Chọn đồng thời mã thân và hai tay với xác suất biên cố định

[Đọc từ đầu](README.md) · [Tính mới và phản biện](04-tinh-moi.md) · [Thiết kế thử nghiệm](07-ke-hoach-thuc-nghiem.md) · [Mã kiểm tra toán học](11-kiem-tra-thuat-toan.md)

**Đề xuất nghiên cứu, chưa có kết quả SLP.** Câu hỏi trung tâm là khi đã biết câu và phần chuyển động hiện ra, liệu ba đầu dự đoán tốt từng phần có đang ghép sai chúng tại cùng một bước hay không. Phép thử quyết định giữ nguyên phân bố xác suất từng đầu, chỉ thay xác suất của các **tổ hợp**. Nếu có lợi trên ký hiệu hai tay và người xem hiểu đúng hơn, ta xác định được một nguồn lỗi có thể sửa mà không cần tăng kích thước LM hay đổi toàn bộ biểu diễn.

## 5.1 Ví dụ, cơ sở và dự đoán

Giả sử trong một đoạn, tay không thuận làm mặt tựa, tay thuận biểu diễn một đối tượng đặt lên đó. Hai cách thực hiện đều có thể hợp lệ với góc cẳng tay và hướng mặt tựa khác nhau. Ghép bàn tay của cách thứ nhất với cánh tay và bàn tay còn lại của cách thứ hai có thể làm sai quan hệ **trên–dưới** hoặc hụt điểm đích dù từng mảnh trông tự nhiên. Đây là tình huống giả định để thiết kế phép thử. [Nghiên cứu quan hệ hình tay–chuyển động](https://onlinelibrary.wiley.com/doi/full/10.1111/cogs.12944) và [Loos và cộng sự về cấu trúc đồng thời](https://pmc.ncbi.nlm.nih.gov/articles/PMC9815181/) cung cấp cơ sở ngôn ngữ học cho việc phân biệt hai tay cùng chuyển động, chuyển động luân phiên, một tay giữ và hai vai khác nhau. Không gán cho mọi ngôn ngữ cùng một quy tắc.

**Bằng chứng kiến trúc.** [SOKE, công thức 4](https://openaccess.thecvf.com/content/ICCV2025/papers/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.pdf) và [SignGPT, công thức 5](https://arxiv.org/abs/2609.21709v1) đều dùng tích xác suất theo phần ở cùng bước, sau khi đã chia sẻ ngữ cảnh. [MV-Sign, §4.1 và công thức 5](https://arxiv.org/abs/2611.07811v1) mã hóa chung 43 khớp, chỉ tách ở ba đầu lượng tử, nhưng vẫn tối ưu tổng log xác suất của từng luồng. [MaDiS, hàm generate](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/archs/masked_diffusion.py#L336-L416) lấy argmax ba lần rồi ghi cả ba vào các vị trí chọn theo độ tự tin của thân. Các mô hình này có học tương tác qua lịch sử hoặc tokenizer. Chỗ can thiệp chỉ là quyết định chung khi ngữ cảnh đã cố định.

**Điều chưa biết.** Phụ thuộc mạnh trong từ vựng không kéo theo phụ thuộc mạnh sau khi đã cho text và ngữ cảnh. [Kiểm tra ASL-LEX](08-kiem-tra.md) bác bỏ quy tắc đồng dạng cứng, chưa chứng minh nên đầu tư vào một mô hình ba chiều.

| Giả thuyết có thể sai | Quan sát sẽ ủng hộ | Điều khiến hạ hoặc bỏ giả thuyết |
|---|---|---|
| H1. Có lỗi ghép còn sót | Đúng từng phần khá thường xuyên, đủ ví dụ có mã đúng trong các lựa chọn nhưng tổ hợp cực đại sai, có lợi khi học ghép trên mẫu chưa thấy. | Lỗi chủ yếu do thiếu mã đúng, quên từ, sai nhịp toàn câu hoặc dữ liệu bắt dáng hỏng. |
| H2. Hai tay đổi quan hệ theo cánh tay | Cặp tay được ưa thích đảo khi thay mã thân và giữ text, ngữ cảnh, danh sách ứng viên. Mô hình tương tác ba chiều hơn mô hình mọi cặp trên ca kiểm được. | Mô hình từng cặp, hoặc chỉ điều kiện tay theo thân, đủ tốt. Bỏ thành phần ba chiều. |
| H3. Phụ thuộc có ích khi sinh tự do | Giảm lỗi nhận nhầm ở đoạn hai tay và không làm hỏng nhóm một tay hay mức tự nhiên. | Lợi chỉ ở NLL với lịch sử thật, ở bộ chấm cùng họ, hoặc khi chọn mẫu bằng tham chiếu. Dừng tuyên bố cải thiện dịch. |

## 5.2 Biến điều khiển và dòng dữ liệu

Mốc triển khai đầu là MaDiS công khai trên CSL-Daily khi đủ quyền dữ liệu, sau đó một hệ tự hồi quy kiểu SOKE không tra cứu. Với SEEL, dùng cùng phép can thiệp vào logits nếu có đủ mã hoặc tái lập đạt chuẩn. Giữ ba vocab riêng. Gọi $h$ là trạng thái **có sẵn trước khi quyết định** tại vị trí $u$ gồm biểu diễn câu, ngôn ngữ, lịch sử hoặc các vị trí đã hiện, bước giải mã và hidden state. Đầu ra $Y=(B,L,R)$ là mã chuyển động thân, tay trái và tay phải tại cùng vị trí. Trong hệ stride 4, một vị trí đại diện một đoạn ngắn, không phải một gloss.

$$
p_0(y\mid h)=p_B(b\mid h)\,p_L(l\mid h)\,p_R(r\mid h).
$$

- Lấy logits trước argmax. Giữ nguyên LM, tokenizer, decoder, từ điển và lịch mở mask cho thí nghiệm chính. Có một cặp thí nghiệm dùng xác suất gốc và một cặp hiệu chỉnh nhiệt độ trên tập riêng, cùng nhiệt độ cho hai vế trong từng cặp. Dùng nhiệt độ hữu hạn để lập bảng, **sau đó** mới lấy cực đại chung. Nếu đã hạ mỗi đầu về one-hot, không còn khối lượng để ghép.
- Giữ quyết định EOS và mặt nạ hợp lệ của baseline. Với MaDiS, nếu một đầu ở vị trí được chọn định ghi ký hiệu đặc biệt, giữ toàn bộ quyết định gốc của vị trí đó. Ở vị trí còn lại, điều kiện hóa mỗi phân bố lên các ID chuyển động hợp lệ, chuẩn hóa lại như nhau cho đối chứng và đề xuất. NLL chính đo trên ngữ cảnh có đích là bộ mã chuyển động hợp lệ. Báo riêng tỷ lệ bỏ qua, mất độ dài, dừng sớm. Với SOKE giữ dừng khi bất kỳ đầu nào báo EOS.
- Không có mô tả âm vị, pose thật, mốc đúng hay thời lượng đích làm đầu vào khi test. Nếu dùng pose ở huấn luyện để tạo nhãn phụ, phải báo riêng. Với rollout tự do, thay bộ mã ở bước này có thể đổi $h$ và cả lịch mở mask được chọn ở bước sau. Chỉ bảo toàn biên tại **cùng** $h$, không bảo toàn phân bố toàn câu.

### Sơ đồ can thiệp

~~~text
text, ngôn ngữ đích, các vị trí đã hiện
                │
        LM và tokenizer cố định
                │
           h, pB, pL, pR ────────────→ đối chứng chọn ba cực đại riêng
                │
       nhóm mã + đặc trưng động học
                │
       điểm tương thích giữa các phần
                │
       cân bằng bảng về ba biên đã có
                │
       chọn bộ mã chung → decoder cũ → pose → đánh giá mù
~~~

Có thể tắt toàn bộ thay đổi ở một vị trí và lấy đúng kết quả cơ sở. Đầu tiên kiểm tra đồng nhất từng ID khi tất cả điểm tương tác bằng 0.

## 5.3 Phân bố chung bảo toàn ba biên

Công thức sau là cách cụ thể hóa cho SLP các ý tưởng có trước về [bảng tần suất có biên cho trước](https://arxiv.org/abs/2303.08568v2), [chiếu KL trong Discrete Copula Diffusion, §4.1](https://arxiv.org/abs/2410.01949v2) và [iterative proportional fitting](https://arxiv.org/abs/2502.20264v2). Không yêu cầu coi ID là số có thứ tự hay khoảng cách giữa hai ID là khoảng cách vật lý.

### Bước 1. Gom đuôi nhưng không xóa xác suất

Ở mỗi luồng $i\in\{B,L,R\}$, mỗi mã thuộc top-$k$ tạo một nhóm riêng và mọi mã khác tạo nhóm đuôi. Gọi $g_i(v)$ là nhóm của mã $v$, $a=(g_B(b),g_L(l),g_R(r))$ và $r_i(j)=\sum_{v:g_i(v)=j}p_i(v)$. Loại nhóm rỗng. Với $k=6$ có nhiều nhất $7^3=343$ ô, so với $96\cdot192^2=3.538.944$ bộ trong codebook SOKE. Không cắt rồi coi top-6 là toàn bộ vocab. Trường hợp đuôi không đồng nhất có thể chia theo cụm hình tay học từ train, giữ đối chứng cùng số ô.

### Bước 2. Học điểm tương thích

Khởi đầu bằng mô hình cặp, sau đó mới cho phép thành phần ba chiều.

$$
S(a,h)=s_{BL}(a_B,a_L,h)+s_{BR}(a_B,a_R,h)+s_{LR}(a_L,a_R,h)+s_{BLR}(a_B,a_L,a_R,h).
$$

Mỗi $s_{ij}$ chỉ được nhìn hai ứng viên tương ứng và $h$ **không đổi** trên toàn bảng. Nếu cho $s_{LR}$ nhìn ứng viên thân hiện tại thì đó đã là tương tác ba chiều. Cho mọi thành phần nhìn cùng ngữ cảnh trước quyết định là hợp lệ. Chặn riêng biên độ từng thành phần, ví dụ $s_j=c_j\tanh(f_j)$ với $\sum c_j\le2$ cho bản đầu. Không chặn phi tuyến tổng ba hàm cặp vì có thể vô tình tạo thành phần bậc ba. Giữ biên độ tổng và ngân sách tham số tương đương giữa các ablation.

### Bước 3. Chiếu về các biên cố định

Đặt $R(a)=\prod_i r_i(a_i)$. Tìm bảng $Q$ dương có ba biên là $r_i$.

$$
Q_\theta=\arg\max_{Q:\;Q_i=r_i}\{\langle S,Q\rangle-\mathrm{KL}(Q\Vert R)\}.
$$

Với biên dương và điểm hữu hạn, $R$ là một nghiệm khả thi trong miền trong, và mục tiêu lõm nghiêm cho nghiệm duy nhất. Điều kiện dừng cho $\log Q(a)=\log R(a)+S(a)+\sum_i u_i(a_i)$, hấp thụ hằng số vào các $u_i$. Có thể giải bằng IPF, tức luân phiên đưa tổng mỗi lát về đúng biên. Viết $Z=\log R+S$. Lặp qua từng trục $i$ với quy tắc

$$
Z(a)\leftarrow Z(a)+\log r_i(a_i)-\mathrm{logsumexp}_{a' : a'_i=a_i} Z(a').
$$

Tính sai số trên **cả ba trục sau một vòng**. Một lần chuẩn hóa theo trục cuối có thể làm trục trước lệch. Khi $S=0$, nghiệm là $R$. Cộng điểm chỉ phụ thuộc từng mã vào $S$ không đổi nghiệm vì giá trị kỳ vọng của các hạng đơn biến cố định dưới ràng buộc biên. Đây cũng là một phép kiểm cài đặt.

### Bước 4. Mở về codebook gốc và chọn bộ

$$
q_\theta(y\mid h)=Q_\theta(a)\prod_i\frac{p_i(y_i\mid h)}{r_i(a_i)}.
$$

Trong mỗi nhóm, phân bố mã có điều kiện được giữ nguyên. Cộng qua hai luồng khác cho $Q_i(g_i(v))p_i(v)/r_i(g_i(v))=p_i(v)$. Đây là bảo đảm ở mức phân bố, sai số triển khai tùy độ hội tụ. Với một nhóm đuôi lớn, phương pháp không thể tự sắp xếp lại mã bên trong nhóm.

Để chọn MAP chính xác, tính $m_i(j)=\max_{v:g_i(v)=j}p_i(v)/r_i(j)$ và lưu ID đạt cực đại. Chọn ô tối đa hóa $Q(a)\prod_i m_i(a_i)$, rồi trả ba ID mạnh nhất trong ô. Chọn ô có $Q$ lớn nhất đơn thuần là sai khi nhóm đuôi chứa nhiều mã. Nếu muốn lấy mẫu, lấy ô theo $Q$ rồi lấy mã theo phân bố nội nhóm. Hai phép giải mã này cần báo riêng. Argmax của $q$ có thể thay đổi mã dù biên không đổi. Lấy argmax độc lập trên **biên** của $q$ sẽ luôn cho kết quả cũ nếu cùng quy tắc phá hòa.

Chi phí sau khi đã chọn top-k là $O(I(k+1)^3+\sum_i V_i)$ cho $I$ vòng cân bằng và mở nhóm, bộ nhớ bảng $O((k+1)^3)$ tại suy luận mỗi vị trí. Chưa tính mạng tính điểm, FK, LM, tìm top-k và lưu đồ thị gradient. Với bốn kênh số ô lên $7^4=2.401$. Không thêm mặt trước khi chứng minh lợi ích ở ba luồng.

**Đối chứng đơn giản hơn.** Chỉ tái phân bổ trong khối top-k, giữ nguyên từng xác suất ngoài khối. Đặt $m_i$ là tổng xác suất top-k, dùng biên trong khối $p_i/m_i$, nhân bảng đã chiếu với $\prod_i m_i$. Ngoài khối, ứng viên tốt nhất là một trong ba bộ có một mã ngoài mạnh nhất và hai mã cực đại toàn cục. [Phụ lục số](11-kiem-tra-thuat-toan.md) cho thấy cách này dễ bị hạn chế bởi khối lượng nhỏ, nên giữ làm đối chứng.

## 5.4 Phần dành riêng cho quan hệ thân–tay

**M0 để kiểm tra rẻ.** Chiếu $h$ về 128 chiều. Mỗi ứng viên dùng embedding 64 chiều từ codebook đã đóng băng qua phép chiếu học được. Đuôi dùng trung bình có trọng số theo $p_i$ trong nhóm và một cờ đuôi. Có thể nối log xác suất, hạng, thứ tự vị trí và mặt nạ ngữ cảnh. Mỗi cặp dùng MLP hai lớp với tích từng thành phần của hai embedding đã chiếu, hoặc tích vô hướng có điều biến theo $h$. Đây là đối chứng tổng quát.

**M1 kiểm tra quan hệ giải phẫu.** Chỉ dùng nếu M0 bộc lộ lỗi có thể sửa. Với decoder tách phần, tạo cửa sổ quanh $u$ dài ít nhất bằng receptive field thực của decoder. Điền hàng xóm đã hiện bằng ID của chính mô hình, chỗ còn che bằng lựa chọn nền tách gradient hoặc một token thay thế học trên train. Lúc huấn luyện không được lộ hàng xóm đích vốn bị che. Đổi từng ứng viên vào vị trí trung tâm rồi chạy decoder của phần tương ứng. Có thể batch tối đa $3k$ lần giải mã theo phần, lấy cả dải khung chịu ảnh hưởng của mã. Chạy FK với một hình thể chuẩn và quy ước xoay kiểm thử độc lập.

| Từ ứng viên nào? | Tín hiệu có thể tính ở suy luận | Vị trí trong hàm điểm |
|---|---|---|
| Thân | Hai hệ cổ tay, vector cổ tay–mặt, vận tốc và dấu đổi hướng, phương vai. Kiểm tra chính xác cổ tay nằm ở luồng nào trong codec. | Embedding ứng viên thân và hai hạng thân–tay. |
| Một tay cục bộ | Khoảng mở ngón, khoảng cách ngón cái với các đầu ngón, trục lòng bàn tay và biến đổi hình tay theo khung. | Đặc trưng tay trong hệ riêng. Không gán hướng tuyệt đối nếu chưa có biến đổi cổ tay. |
| Hai tay, chưa chọn thân | Quan hệ hình tay sau khi đưa về cùng quy ước giải phẫu, thay đổi khẩu độ đồng thời hay luân phiên. | $s_{LR}$ chỉ chứa đại lượng tính được khi chưa chọn $B$. Không ép cùng hình. |
| Cả ba ứng viên | Dùng FK đưa hai bàn tay vào hệ thân. Tính khoảng hở gần nhất giữa các vùng ngón–lòng bàn tay, vector có dấu theo hệ bàn tay đích, góc hai pháp tuyến, tiến gần–giữ–rời theo thời gian. | $s_{BLR}$ học sự phù hợp theo ngữ cảnh. Đây là nhánh kiểm tra có cần tương tác ba chiều hay không. |

Tiết kiệm bằng cách cache các điểm cục bộ theo ứng viên rồi biến đổi theo ma trận cổ tay, không chạy SMPL-X 343 lần. Nếu hình học mesh phụ thuộc toàn thân, đây chỉ là xấp xỉ. So sai khác với FK đầy đủ trên mẫu train giữ lại. Với decoder chung như MV-Sign, **không áp dụng mẹo tách** nếu chưa kiểm chứng. Dùng M0 hoặc giải mã thật các ứng viên của một tập con. Ở ô có đuôi, bỏ descriptor đòi hỏi hình học cụ thể và thay bằng cờ thiếu. Không dựng FK từ một ngón tay trung bình của nhiều tư thế rồi gọi đó là tiếp xúc.

Cho mạng dự đoán trọng số mềm trên các quan hệ cùng chuyển động, luân phiên, tay làm nền, độc lập và chưa rõ từ $h$. Chỉ gọi chúng là các vai có nghĩa nếu có nhãn train đã kiểm và xác nhận trên đoạn chưa thấy. Nếu chỉ học không giám sát, coi là biến ẩn. Nhóm tay đang nghỉ, chuyển tiếp và trường hợp không chắc chắn phải có lựa chọn không ưu tiên cấu hình nào. Với dữ liệu đơn mắt, dùng khoảng hở như một đặc trưng có độ tin cậy, không biến thành ràng buộc tiếp xúc cứng.

**M2 kiểm tra có thật sự cần cả ba.** Cho $s_{BLR}$ là MLP nhỏ trên đặc trưng ba phần và tương tác trilinear hạng thấp

$$
f_{BLR}(b,l,r,h)=\sum_{d=1}^{D}w_d(h)\,U_d(b)V_d(l)W_d(r)+f_{\rm geom}(b,l,r,h).
$$

Thử $D=8$ hoặc 16. Đối chứng cùng kích thước là mở rộng hạng ở các mạng cặp. Mô hình ba chiều không có đặc trưng hình học và mô hình cặp có đặc trưng hình học cần được báo riêng. Nếu thêm nhãn vai, cấp cùng nhãn phụ cho đối chứng cặp và đo lợi ích tăng thêm.

## 5.5 Học, suy luận và quyết định bỏ sớm

**Bước 0. Tách dữ liệu.** Dùng train để học LM và đầu ghép. Tách nhóm câu dành cho hiệu chỉnh nhiệt độ, chọn siêu tham số và kiểm tra cơ chế, không dùng test. Nếu baseline đã thấy cả train, ưu tiên một tập chưa dùng khi học LM hoặc dự đoán ngoài fold để kiểm tra overfit. Mọi bản so sánh dùng cùng tập. Khi chia nhỏ làm giảm số mẫu, ghi rõ khác biệt với baseline toàn dữ liệu và huấn luyện lại đối chứng trên phần tương ứng.

**Bước 1. Đo dư địa trước khi học.** Tại trạng thái cố định, gọi $p_i^{(1)},p_i^{(2)}$ là hai xác suất lớn nhất. Với mọi phân bố chung giữ các biên đó, nguyên lý hợp cho cận dưới xác suất bộ ba cực đại

$$
L=\max(0,\;p_B^{(1)}+p_L^{(1)}+p_R^{(1)}-2).
$$

Mọi bộ khác phải thay ít nhất một mã, nên xác suất của nó không thể vượt $U=\max_i p_i^{(2)}$. Nếu $L>U$ thì không thể đổi MAP, bất kể điểm ghép. Không suy ngược từ $L\le U$ rằng nhất định đổi được. Ghi tỷ lệ chứng nhận bất biến theo bước, kiểu hai tay và độ hiếm. Có thể bỏ tính điểm khi $L>U$ và chỉ cần argmax. Không bỏ nếu đang tính NLL hoặc lấy mẫu.

Còn một cận mạnh hơn khi dùng nhóm đuôi. Trong ô được chọn, chỉ mã xác suất cao nhất của từng nhóm có thể thắng. Vậy nếu bộ đúng có phần tử ngoài top-$(k+1)$, nó không thể là MAP của bản nhóm đuôi duy nhất, trừ trường hợp hòa được xử lý khác. Đếm tỷ lệ bộ đích đồng thời nằm trong tập khả đạt và đang bị chọn sai. Giao với điều kiện $L\le U$ cho cận trên **số lỗi khớp ID có thể sửa ở trạng thái cố định**. Nếu cận này nhỏ hơn hiệu ứng tối thiểu đã định, dừng phép thử khớp ID hoặc chuyển sang nguyên nhân khác. Không dùng cận này để chặn lợi ích ở mức người xem hay toàn câu. Một mã khác đích vẫn có thể đúng và một sửa sớm có thể đổi cả hậu tố.

**Bước 2. Học trên cùng ngữ cảnh.** Tạo các mẫu $h$ bằng mask kiểu MaDiS trên train hoặc tiền tố thật của hệ AR. Phân tầng theo tỉ lệ mask. Tạo thêm nhánh lộ lỗi hàng xóm bằng dự đoán của hệ nền, luôn giữ vị trí cần học bị che. Chỉ dùng các trường hợp vị trí và độ dài có nghĩa rõ. Không ghép cứng khung $t$ của một rollout tự do vào khung $t$ của tham chiếu khác thời lượng. Trên bộ đúng $y^*$, với $a^*=g(y^*)$,

$$
\mathcal L_{\rm joint}=-\log Q(a^*)-\sum_i\log\frac{p_i(y_i^*)}{r_i(a_i^*)}.
$$

Vì $p_i$ và phép chia nhóm đã đóng băng, khi học chỉ cần đạo hàm hạng đầu. Theo dõi cả NLL đầy đủ trên mọi vị trí hợp lệ để báo cáo, kể cả fallback. Có thể thêm $\lambda\,\mathrm{KL}(Q\Vert R)$ để tránh học ghép cực đoan. Luôn có bản $\lambda=0$. Huấn luyện qua các vòng IPF có gradient, tránh coi hệ số cân bằng là hằng khi cập nhật. Chỉ tối ưu đầu ghép. Với encoder trainable đây là bài toán khác, không gộp kết quả.

**Giá trị thử đầu tiên do báo cáo chọn.** $k=6$, biên độ tổng 2, log-space FP32, mục tiêu sai lệch L1 biên lớn nhất $10^{-5}$, kiểm sau 16 rồi 32 và 64 vòng. Dừng sớm khi đạt. Với batch dùng mask hội tụ hoặc số vòng cố định đã kiểm. Nếu còn sai, thử lại chính vị trí đó với độ chính xác cao hơn. Nếu thất bại, bỏ gradient ca đó, trả phân bố tích, tính vào mẫu số và log. Không cho phép “lợi ích” đến từ trôi biên. Mức này xuất phát từ [thử số G](11-kiem-tra-thuat-toan.md), cần đo lại trên logits thật.

~~~text
cho mỗi vị trí đã được thuật toán nền chọn tại bước hiện tại
    lấy h và ba logits từ cùng một lần chạy
    nếu nhánh đặc biệt, EOS hay không hợp lệ thì xử lý theo baseline
    chuẩn hóa p trên miền ID hợp lệ, lưu argmax gốc
    nếu chỉ cần MAP và cận bất biến chặt thì dùng argmax gốc
    lập nhóm và biên r, tính S theo phiên bản đang thử
    cân bằng Q bằng IPF và ghi sai lệch biên
    nếu không đạt dung sai thì quay về phân bố tích
    khi học, tính NLL ô của mã thật và cập nhật đầu ghép
    khi sinh, chọn cực đại chung có tính xác suất nội nhóm
ghi toàn bộ bộ ba sau khi đã chấm xong các vị trí của bước
tiếp tục lịch gốc và dùng decoder cũ
~~~

**Điểm triển khai dễ nhầm.** Chấm song song cùng ngữ cảnh trước bước, không lần lượt chèn dự đoán ở vị trí trước vào vị trí sau của cùng lô. Lưu mask thay vì suy độ dài từ chuỗi đích. Với baseline công khai, kiểm ID ngoài vocab, lỗi khi một luồng rỗng, padding, câu dài tối đa và hòa xác suất. Giữ cách xử lý các ca đó giống nhau. Nếu thử cho các nhánh cùng đọc ID thân vừa chọn, gắn nhãn “điều kiện nối tiếp” riêng.

## 5.6 Phép phân biệt giữa quan hệ cặp và ba chiều

Tại một $h$ cố định, lấy hai mã thân $b_0,b_1$, hai mã trái $l_0,l_1$ và hai mã phải $r_0,r_1$ thuộc các nhóm đơn. Với mỗi lựa chọn thân $b$, đặt

$$
W_b=\log\frac{q(b,l_0,r_0)q(b,l_1,r_1)}
{q(b,l_0,r_1)q(b,l_1,r_0)},\qquad
\Delta=W_{b_0}-W_{b_1}.
$$

Đây là log odds ratio có điều kiện và chênh giữa hai lát của một bảng phân loại, xem [mô hình liên hệ đồng nhất](https://web.stanford.edu/class/stats305b/notes/Loglinear.html). Trong $W_b$, mọi hàm riêng từng phần, mọi hạng thân–trái hoặc thân–phải, cũng như các hệ số cân bằng biên đều triệt tiêu. Nếu chỉ có cặp thì $W_b$ chỉ còn tương tác trái–phải độc lập với giá trị $b$, nên $\Delta=0$. Với tích độc lập thì cả hai $W_b=0$. Khi $W_b$ đổi dấu theo $b$ thì lựa chọn phối hợp chéo thay đổi. Điều này khác việc một ô MAP đơn lẻ thay đổi, vì hạng cặp với thân cũng có thể làm MAP đổi.

**Tạo bài kiểm tra tám tổ hợp, tuyệt đối không coi chuỗi tráo mặc định là sai.**

1. Lấy một tập riêng, không dùng để học. Chọn vị trí từ cấu hình đã khóa của baseline, phân tầng đều các loại vận động. Lưu toàn bộ tập lấy mẫu lẫn một tập giàu ví dụ khó. Chọn ứng viên khả tín bằng xác suất và ràng buộc giải phẫu trung lập với mô hình ghép. Không lọc bằng điểm $\Delta$ của mô hình đang so.
2. Giải mã cả 8 biến thể trong cùng ngữ cảnh, giữ lân cận, tốc độ, góc nhìn và avatar. Với phép kiểm cục bộ có thể cố định lân cận tham chiếu nhưng phải gắn nhãn oracle. Kiểm cả biến thể chỉ đổi một phần có tạo giật do biên decoder hay không. Loại theo quy tắc trước đăng ký, báo độ phủ và lý do loại.
3. Người ký am hiểu ngôn ngữ đích chấm từng biến thể theo thang tương thích với nghĩa đã định và tính tự nhiên riêng. Có lựa chọn “nhiều cách đều hợp lệ” và “không thể chấm”. Chia bộ tám qua người xem và trộn thứ tự, tránh học đáp án nhờ nhìn hết biến thể. Không lấy tự đánh giá của LM làm nhãn vàng.
4. Gọi $A_{bij}$ là xác suất được người chấm chấp nhận, $D_b=(A_{b00}+A_{b11}-A_{b01}-A_{b10})/2$. Tìm mẫu có $D_{b_0}$ và $D_{b_1}$ khác dấu đủ lớn, có bất định được lượng hóa. $D$ là chênh lệch tỷ lệ, $W$ là log odds của phân bố mô hình. Hai đại lượng không bằng nhau. Dùng dấu như kiểm tra hướng, không suy ra bậc tương tác thống kê từ $D$ một mình. Đối chiếu thêm mô hình logit với tương tác ba chiều trên đánh giá chấp nhận, hiệu ứng người và câu.
5. So tỉ lệ hướng đúng, xác suất bộ được chấp nhận, calibration và tỷ lệ có đáp án hợp lệ của M0/M1/M2. Tách tập phát hiện khỏi tập xác nhận. Thử tương tác giả với các vị trí từ hai câu không liên quan và điều kiện tráo. Nếu không tìm được đủ trường hợp hợp lệ, dừng nhánh ba chiều. Vẫn có thể kiểm tra kết hợp từng cặp trên rollout.

Tám tổ hợp là phép thăm dò cơ chế, không phải đánh giá chất lượng câu cuối. Khi làm trơn xác suất bằng trộn hai phân bố, thay $h$ giữa các ô, hoặc dùng hạng cặp phụ thuộc ứng viên thứ ba, kết luận đại số về $\Delta$ không còn tự động đúng. Bất kỳ $S_{BLR}$ có thể hấp thụ hiệu ứng bậc thấp. Nếu cần diễn giải thành phần ba chiều, báo $\Delta$ trên bảng cuối, không suy nghĩa từ độ lớn trọng số mạng.

## 5.7 Điều gì khiến đề xuất đáng viết thành bài?

- **Kết quả mạnh.** Chỉ thay tổ hợp nhưng giảm các lỗi phối hợp được xác nhận mù ở cùng bộ sinh. Có lợi sau giải mã tự do, không suy giảm nhóm một tay, thắng đầu ghép không dùng hình học và đối chứng điều kiện nối tiếp cùng chi phí. Tái hiện trên ít nhất hai ngôn ngữ hoặc hai họ sinh trước khi khái quát.
- **Kết quả hẹp.** Chỉ phần cặp cần thiết. Giữ mô hình cặp, báo bằng chứng chống nhu cầu ba chiều. Nếu chỉ tăng NLL theo nghĩa xấu hoặc giảm NLL mà không tăng độ hiểu, không gọi là tiến bộ SLP.
- **Kết quả âm có ích.** Nếu gần như mọi bộ đã có cực đại bất biến, hoặc phần lớn mã đúng không khả đạt, giới hạn nằm ở dự đoán biên, codec hoặc lựa chọn từ. Chuyển sang [hướng B hoặc C](06-huong-khac.md) dựa trên tầng mất thông tin. Không tiếp tục tăng hạng mô hình chỉ vì chưa thắng.

Nguồn rủi ro quan trọng nhất là **nhầm cải thiện xác suất với cải thiện giao tiếp**. [Phụ lục A–C](11-kiem-tra-thuat-toan.md) cho cả ví dụ dương lẫn phản ví dụ. [Kế hoạch thực nghiệm](07-ke-hoach-thuc-nghiem.md) quy định cách quyết định mà không nhìn test nhiều lần.
