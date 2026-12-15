# 1 · Biểu diễn quyết định mô hình được phép quên điều gì

[Đọc từ đầu](README.md) · [Chuyển sang SLP](02-slp.md) · [Cách rà soát](09-phuong-phap-ra-soat.md)

**Kết luận dùng để thiết kế thí nghiệm.** Chọn hệ tọa độ, đại lượng phải sinh và đại lượng chỉ dùng để tính lỗi là ba quyết định riêng. Một kênh hữu ích cho học biểu diễn có thể gây hại nếu buộc mô hình sinh phải dự đoán lại. Phải đo cả mất mát khi mã hóa, sai số khi sinh từ text, và thông tin còn đọc được sau khi dựng hình. Đây là suy luận thiết kế từ các kết quả dưới đây, chưa phải kết quả trên ngôn ngữ ký hiệu.

## 1.1 Hãy bắt đầu từ một sai số rất nhỏ

Giả sử thay đúng một đầu ngón tay trong 4 khung hình của chuỗi dài 100 khung, mỗi khung 50 điểm, dịch đi 30 mm. Trung bình khoảng cách trên toàn chuỗi chỉ tăng $4\times30/(100\times50)=0{,}024$ mm. Nếu khoảng hở ban đầu nhỏ, thay đổi có thể đảo trạng thái chạm. Đây là ví dụ số học, chưa nói việc chạm có làm đổi nghĩa ở một ngôn ngữ cụ thể hay không. Nếu phải chọn một codec, điểm lỗi trung bình ấy chưa cho biết nên giữ hay bỏ chi tiết này.

Đặt $Y$ là video hoặc tín hiệu quan sát, $X$ là chuyển động được ước lượng, $Z=E(X)$, $\tilde X=D(Z)$, $\hat X=D(G(c))$ với $c$ là đầu vào ngôn ngữ. Kiểm tra tuần tự bốn chỗ có thể hỏng.

| Chỗ cần kiểm tra | So sánh | Câu hỏi quyết định |
|---|---|---|
| Ước lượng | Video gốc với hình dựng từ $X$ | Người ký đã làm gì mà bộ bắt dáng không lưu được? |
| Biểu diễn | $X$ với $\tilde X$ bằng cùng renderer | Đã mất ở chuẩn hóa, giảm tần số, lượng tử hóa hay ở decoder? |
| Điều kiện ngôn ngữ | $\tilde X$ với $\hat X$ và thay đổi có kiểm soát trong $c$ | Mô hình có chọn đúng biến thể khi thông tin đầu vào thực sự phân biệt được chúng? |
| Hiển thị và chấm | Hai góc xem, cùng chuyển động, bộ chấm độc lập và người hiểu ngôn ngữ | Lợi ích còn tồn tại khi bỏ thiên lệch từ cách hiển thị hoặc bộ nhận dạng? |

Đây là các đối chiếu chẩn đoán. Không cộng chênh lệch của chúng như một phân rã nhân quả. Khi có nhiều đáp án đúng, việc khôi phục đúng một mẫu không đặt ra trần tuyệt đối cho mức dễ hiểu của mẫu mới.

## 1.2 Chọn tọa độ và chuẩn hóa

| Biểu diễn | Cơ chế và ưu thế | Lỗi cần cố tình tạo khi kiểm thử |
|---|---|---|
| Điểm 2D có độ tin cậy | Giữ phép chiếu quan sát được, có thể kiểm tra trực tiếp trên video. [MimicMotion](https://arxiv.org/abs/2406.19680v2) đưa độ tin cậy vào điều kiện và tăng trọng số vùng đáng tin. | Hai tay chồng lên nhau trong ảnh nhưng cách nhau theo chiều sâu. Bỏ điểm thiếu sẽ thiên lệch về đoạn dễ nhìn. |
| XYZ trong một hệ cố định | Không tích phân vận tốc gốc. Dễ đặt mục tiêu vị trí. [ACMDM](https://arxiv.org/abs/2505.19377v2), §3 và Bảng 1. | Đổi góc máy, tỉ lệ cơ thể, gốc, hướng. Kiểm tra trôi độ dài xương và hướng lòng bàn tay. |
| XYZ cục bộ + biến đổi gốc | Chuẩn hóa hình thể và hướng để dễ chia sẻ mẫu. [HumanML3D](https://openaccess.thecvf.com/content/CVPR2022/papers/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.pdf), §3 và phân tích của [Meng và cộng sự](https://arxiv.org/abs/2411.16575v2), §2. | Tích lũy lệch góc qua thời gian. Xóa vai, nghiêng đầu hoặc vị trí tương đối tay–mặt khi căn chỉnh độc lập từng phần. |
| Góc khớp + động học thuận (FK) | Với hình thể cố định, FK giữ cây xương. [SMPL-X](https://arxiv.org/abs/1904.05866v1) kết hợp thân, tay và mặt. Mesh cho phép tính khoảng cách đến bề mặt thay vì chỉ đến tâm khớp. | Đúng góc cục bộ chưa bảo đảm đúng điểm cuối. Sai góc vai nhỏ lan tới đầu ngón. Fit đơn mắt có thể sinh tiếp xúc giả. |
| Quan hệ giữa bộ phận | Khoảng cách, vị trí có hướng trong hệ đích, hướng pháp tuyến, thứ tự tiếp cận và rời. Xem [CG-HOI](https://arxiv.org/abs/2311.16097v2) và [FUSION](https://arxiv.org/abs/2601.03959v1). | Khoảng cách vô hướng có thể giống nhau khi phản chiếu, đổi bên hoặc đi vòng khác chiều. Chỉ lưu quan hệ thì không đủ để dựng cả động tác. |

**Xoay 6D.** [Zhou và cộng sự, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.pdf), §4, công thức 5–6, xây dựng ánh xạ liên tục từ ma trận xoay vào hai cột. Khi giải mã, đặt $u=a/\|a\|$, $v=\mathrm{norm}(b-u(u^\top b))$, $R=[u,v,u\times v]$. Lợi ích là tránh điểm cắt bắt buộc của một số tham số hóa thấp chiều cho toàn bộ SO(3). Nếu hai cột gần thẳng hàng thì phép trực chuẩn hóa vẫn kém điều kiện. Ghi tỉ lệ suy biến, quy ước hàng/cột và kiểm tra quay rồi quay ngược. Để tính lỗi góc dùng $\arccos(\mathrm{clip}((\mathrm{tr}(R^\top\hat R)-1)/2,-1,1))$. Không đồng nhất khoảng cách L2 trên 6D với góc thật.

**Thiết kế nên kiểm chứng cho ký hiệu.** Dùng một hệ thân tham chiếu xác định từ đoạn đáng tin, tách tỉ lệ người ký và camera, lưu chuyển động thân/đầu trong hệ đó. Tay có tọa độ cổ tay trong hệ thân, hướng bàn tay và cấu hình ngón cục bộ. Khi thử quan hệ tay–mặt, tính lại chúng bằng FK ở cùng thời điểm. So sánh với XYZ đơn giản sau cùng phép chuẩn hóa. Không căn chỉnh Procrustes riêng từng tay trước khi đo vị trí tay–mặt. Nếu chỉ có 2D, ghi rõ gần nhau **trên ảnh**. Để nguyên bên trái/phải, kiểm tra nhãn bên cơ thể so với bên ảnh trước mọi phép lật.

## 1.3 Hai kết quả tưởng mâu thuẫn về kênh dư thừa

[Guo và cộng sự, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.pdf) dùng mã đoạn ngắn, lấy mẫu độ dài từ text rồi sinh chuỗi mã bằng mô hình biến phân có điều kiện. Trong cách đóng gói HumanML3D thường dùng cho 22 khớp, có 4 giá trị chuyển động gốc và độ cao, 63 tọa độ cục bộ, 126 giá trị xoay 6D, 66 vận tốc và 4 cờ chân. Tổng là 263. Theo [MARDM](https://arxiv.org/abs/2411.16575v2), §2, nếu đường dựng chỉ đọc gốc và tọa độ thì 67 giá trị đã đủ cho **đường dựng đó**. Phép suy luận này không áp dụng nguyên xi khi cần xoay cổ tay hay biến dạng mặt của avatar.

| Thí nghiệm trong bài, cùng HumanML3D trong từng dòng | Kết quả FID sinh, thấp hơn tốt hơn | Điều có thể kết luận |
|---|---|---|
| [MARDM](https://arxiv.org/abs/2411.16575v2), Bảng 1, MoMask có rồi bỏ kênh dư | 0,116 → 0,200 | Trong cấu hình này kênh dư giúp VQ. Hình 2 cũng cho thấy khác biệt về phân bố sử dụng mã. |
| [ACMDM](https://arxiv.org/abs/2505.19377v2), Bảng 1, XYZ tuyệt đối, nối điều kiện, không AE, dự đoán $v$, có rồi bỏ kênh dư | 0,276 → 0,208 | Chỉ với cấu hình này bỏ kênh giúp. |
| [ACMDM](https://arxiv.org/abs/2505.19377v2), cùng bảng, đổi mục tiêu thành $x_0$ | 0,771 → 0,969 | Dấu của chênh lệch đảo chiều. |
| [ACMDM](https://arxiv.org/abs/2505.19377v2), giữ XYZ gọn, $v$, không AE, thay nối điều kiện bằng AdaLN | 0,208 → 0,121 | Cách đưa điều kiện cũng quan trọng. Không quy mọi cải thiện cho tọa độ. |

Không lấy trị tuyệt đối giữa hai bài để xếp hạng. [MARDM](https://arxiv.org/abs/2411.16575v2), Bảng 3–4, còn thay các chiều không phục vụ dựng hình và thay đầu vào bộ đánh giá. Điểm có thể dịch chuyển dù pose hiển thị tương đương. Với SLP, phép đối chứng trực tiếp là giải mã mọi mô hình về cùng đầu ra vật lý, tính lại kênh dẫn xuất bằng cùng mã, rồi chấm bằng hệ độc lập. Thử ba cách cho cùng một quan hệ như khoảng hở tay–cằm.

1. Không mô hình hóa quan hệ, chỉ tính để chấm.
2. Tính từ đầu ra và phạt trong loss, không thêm kênh sinh.
3. Dự đoán cả quan hệ, đo độ nhất quán giữa dự đoán và hình học sau giải mã.

Nếu (2) bằng (3), lý do dùng biến sinh riêng yếu đi. Nếu (3) tăng điểm chấm nội bộ nhưng FK không đổi, cần kiểm tra đường tắt trong evaluator.

## 1.4 Từ text đến motion, chọn mô hình theo dạng lỗi

**Mã rời rạc.** Với encoder $h=E(X)$ và codebook $e_k$, lượng tử hóa gần nhất cho $k^\*=\arg\min_k\|h-e_k\|^2$. Sai lệch do lượng tử hóa và sai lệch chọn mã từ text là hai hiện tượng khác nhau. [T2M-GPT](https://arxiv.org/abs/2301.06052v4), §3–4, dùng EMA và khởi tạo lại mã ít hoạt động, thêm nhiễu vào lịch sử token lúc học để giảm khác biệt với suy luận tự hồi quy. Khôi phục sử dụng codebook chỉ xử lý một phần vấn đề. Một mã được dùng đều vẫn có thể trộn hai hình tay dễ nhầm.

**Nhiều tầng và sinh song song.** [MoMask](https://arxiv.org/abs/2312.00063v1), §3, lượng tử hóa phần dư lần lượt, học Transformer hai chiều để điền lớp đầu với tỉ lệ mask thay đổi, sau đó dự đoán các lớp tinh chỉnh theo tầng. Nếu một đối lập chỉ còn ở lớp sâu, lớp đầu có thể đúng về thân nhưng sai về từ. Đo đường cong giải mã sau từng tầng cho người và đầu dò độc lập, kèm phép thay một tầng giữa hai đoạn đã căn cùng pha. Thay mã có thể tạo tổ hợp ngoài phân bố, vì vậy luôn cần đối chứng tráo giữa hai biến thể cùng nghĩa.

**Latent liên tục.** [MDM](https://arxiv.org/abs/2209.14916v2), §3–4, dự đoán $x_0$ nên dễ thêm loss vị trí, vận tốc, tiếp xúc chân trên mẫu sạch. Tác giả nêu không dùng các loss hình học ấy trong phần text-to-motion HumanML3D. Không viện kết quả bảng đó để khẳng định loss chạm giúp SLP. [MLD](https://arxiv.org/abs/2212.04048v3), §3, học VAE rồi mô hình hóa phân bố latent bằng diffusion có điều kiện. Trước khi tăng số bước khử nhiễu, cần xem khoảng hở đầu ngón còn tồn tại qua VAE hay đã mất vì nén.

**Flow.** [Flow Matching](https://arxiv.org/abs/2210.02747v2) học trường vector theo các đường xác suất có điều kiện. Với lựa chọn đường thẳng kiểu [Rectified Flow](https://arxiv.org/abs/2209.03003v1), lấy $\epsilon\sim\mathcal N(0,I)$, $x_t=(1-t)\epsilon+t x$, đích $u=x-\epsilon$. Tối thiểu hóa $\mathbb E\|v_\theta(x_t,t,c)-u\|^2$ cho trường xấp xỉ kỳ vọng có điều kiện. Ước lượng đầu sạch một bước là $x_t+(1-t)v_\theta$. Đây là nơi gắn loss FK, song tại $t$ nhỏ, trung bình nhiều cấu hình hợp lệ có thể không hợp lệ. So sánh đặt loss gần dữ liệu, đặt trên toàn miền và chỉ đặt sau tích phân. Phân biệt tham số hóa $v$ của diffusion trong Bảng 1 ACMDM với vận tốc đường thẳng ở đây.

**Lai và phân tầng ngữ nghĩa.** [DC-Motion](https://arxiv.org/abs/2606.14721v2), phần phương pháp, đưa phần dư liên tục sau VQ sang diffusion có điều kiện trên cấu trúc rời rạc. [SpeechTokenizer](https://arxiv.org/abs/2308.16692v2), §3, chưng cất đặc trưng HuBERT vào tầng RVQ đầu. [SeMoCo](https://arxiv.org/abs/2608.24334v2), §3, đưa teacher truy hồi TMR theo cửa sổ vào một VQ ngữ nghĩa riêng, song song với RVQ động học. Ba cơ chế này khác nhau về nơi đặt thông tin. Teacher học từ chú thích cả câu có thể bỏ qua chính chi tiết quyết định từ. Thử teacher đông cứng, teacher xáo nhãn trong nhóm tốc độ tương tự, và cùng trọng số loss nhưng chỉ dùng nhãn hình học.

**Điều kiện một phần.** [CondMDI](https://arxiv.org/abs/2405.11126v2) học với mẫu keyframe thưa, dày và một phần khớp, đối chiếu với điền dữ liệu hay guidance lúc lấy mẫu. [MotionMaestro](https://arxiv.org/abs/2609.37495v1) đưa mask quan sát vào cả lúc học tokenizer. Cả hai gợi ý huấn luyện khi thiếu đoạn mặt hoặc một tay. Cần tách mask do cảm biến khỏi động tác giữ yên thực sự, và tránh đưa keyframe lấy từ đích vào nhánh công bố text-only.

### Cách so sánh chi phí nén

Với tốc độ $f$ khung/giây, stride $s$, $L$ tầng rời rạc có $K_\ell$ giá trị, cận dung lượng danh định ở chế độ mã có độ dài cố định là

$$
B_{\rm fix}=\frac{f}{s}\sum_{\ell=1}^L\lceil\log_2 K_\ell\rceil
$$

bit/giây, chưa tính mốc thời gian, độ dài, mã dùng chung hay điều kiện phụ. Với nhiều bộ phận, cộng theo từng luồng và tốc độ. Báo cả độ dài thực trên từng câu, entropy có điều kiện từ mô hình ước lượng trên tập giữ lại, số bước đánh giá mạng, thời gian và bộ nhớ. Với latent liên tục, báo chiều, tốc độ, số bit lưu trữ, sai số khi lượng tử thử và chi phí suy luận. Không gán một bit-rate entropy tùy ý cho số thực. Số vị trí token có thể che khuất nhiều chỉ mục trong một vị trí, như [KATok](https://arxiv.org/abs/2612.01596v1), §3 và chú thích Bảng 1.

## 1.5 Thời gian, đồng vận động và học từ chú thích yếu

**Nội dung và nhịp.** [KATok](https://arxiv.org/abs/2612.01596v1), bản 1 ngày 01/12/2026, tham số hóa đường đi theo độ dài cung, lấy mẫu trên trục tiến độ, lượng tử hóa nội dung bằng FSQ, dự đoán thời gian đi qua các khoảng tiến độ bằng luồng khác. [VFRTok](https://arxiv.org/abs/2505.12053v3) thay đổi tốc độ khung giữa encoder và decoder cho video. Đây là hai thay đổi khác nhau. Một cơ chế học nhịp thực hiện, một cơ chế học tính bền với tốc độ lấy mẫu.

Đặt $s(t)=\sum_{i=2}^t\|x_i-x_{i-1}\|$. Một hold hoàn hảo làm $s$ phẳng, còn rung của detector làm $s$ tăng giả. Khi một tay giữ vị trí và tay kia chuyển động, $s$ toàn thân không cho biết tay nào giữ. Bài thử tốt phải có giữ tĩnh, lặp, chuyển động ngón nhỏ và giảm khung hình thật. Lưu cả thời gian tuyệt đối, độ dài đoạn bằng không và nhãn thiếu quan sát. Không ép hai câu có số lần lặp khác nhau thành một bằng warping.

**Bài học từ tiếng nói.** [FastSpeech 2](https://arxiv.org/abs/2006.04558v8), §2, đưa trường độ, cao độ, năng lượng vào nhánh điều biến. [VITS](https://arxiv.org/abs/2106.06103v1), §2.2, ước lượng căn chỉnh đơn điệu và học trường độ ngẫu nhiên. [F5-TTS](https://arxiv.org/abs/2410.06885v3) nối ký tự đệm cho khớp độ dài và để flow học căn chỉnh nội bộ. Đây là các đối chứng từ tường minh tới ngầm định. Đơn điệu chỉ hợp lý sau khi đã có thứ tự đơn vị đích, không nên áp lên từng từ của ngôn ngữ nguồn khi dịch.

**Từ mục tiêu phát âm đến chuyển động.** [Goldstein, Byrd và Saltzman](https://sail.usc.edu/~lgoldste/ArtPhon/Papers/GBS_2006.pdf), chương 7, mô tả các mục tiêu co hẹp với cửa sổ kích hoạt có thể chồng nhau và động học tiến tới mục tiêu. Một phép chuyển có thể thử là dự đoán khi nào một quan hệ cần được thỏa, rồi cho nhiều cấu hình khớp cùng thỏa nó. Đây là phép tương tự cơ chế. Muốn gọi một quan hệ là đơn vị ngôn ngữ phải có bằng chứng riêng cho ngôn ngữ ký hiệu đích.

**Dịch có giám sát yếu.** [FineMoLA](https://arxiv.org/abs/2608.01392v1), §3, dùng chi phí $1-\cos$ giữa khung và cụm, ràng buộc tổng hàng/cột và Sinkhorn có entropy. Biên đều có thể buộc gán cả từ không có biểu hiện riêng hoặc cả khung chuyển tiếp. Đối chứng nên có ô bỏ qua và căn chỉnh không ép cân bằng. [MoCHA](https://arxiv.org/abs/2603.23684v2) chỉ ra ích lợi của việc chuẩn hóa chú thích theo nội dung có thể nhìn thấy ở truy hồi chuyển động. Trong SLP, tự động bỏ từ chức năng vì chúng không hiện rõ bằng tay có rủi ro xóa cả nghĩa được mã hóa qua mặt. [MRBench](https://arxiv.org/abs/2608.07993v1) và [T2MBench](https://arxiv.org/abs/2602.13751v1) gợi ý phân tầng mức chi tiết và đo ngoài phân bố. Cần phân biệt lỗi do câu yêu cầu chi tiết không quan sát được với lỗi mô hình bỏ sót chi tiết có thể thấy.

## 1.6 Sinh người, tương tác và ràng buộc

### Tách ba nhiệm vụ có thể nhìn giống nhau trên video

| Nhiệm vụ | Cơ chế đã có | Điều cần giữ hoặc thử khi chuyển sang ký hiệu |
|---|---|---|
| Sinh thân, tay, mặt | [Motion-X](https://arxiv.org/abs/2307.00818v2) tự động chú thích pose toàn thân và mô tả từ video. [MotionCraft](https://arxiv.org/abs/2407.21136v3) tiền huấn luyện text rồi thích nghi điều kiện khác, mô hình hóa đồ thị tĩnh, quan hệ động và thời gian. | Giữ prior giải phẫu. Đo chuyển giao âm bằng test riêng cho ngón và mặt. Nhãn tự động không có giá trị ngang nhãn chuyên gia. |
| Cử chỉ đi kèm lời nói | [EMAGE](https://arxiv.org/abs/2401.00374v5), §4, học bốn VQ-VAE theo vùng và huấn luyện từ audio với cử chỉ bị che, trộn tín hiệu nội dung và tiết tấu. | Học bù phần thiếu và kiểm tra luồng nào phụ thuộc luồng nào. Audio có đồng hồ chung với cử chỉ. Text nguồn khi dịch sang ký hiệu thường không cấp đồng hồ đó. |
| Hoạt họa từ ảnh hoặc pose | [MimicMotion](https://arxiv.org/abs/2406.19680v2) điều kiện hóa theo độ tin cậy, tăng loss vùng và ghép latent theo cửa sổ. [OmniHuman-1](https://arxiv.org/abs/2502.01061v3) trộn điều kiện mạnh/yếu, giảm tần suất điều kiện mạnh để tận dụng dữ liệu nhiều loại. | Giữ renderer cố định khi so phương pháp sinh pose. Đo xem nó có tự sửa hoặc bịa ngón, miệng hay không bằng tái trích pose và người xem. |
| Học 3D từ 2D | [VideoMDM](https://arxiv.org/abs/2606.13364v1), §3.4, dùng lifter làm teacher nhiễu, lỗi chiếu lại có trọng số chiều sâu với giả thiết về camera. [MoVT](https://arxiv.org/abs/2609.14965v1) nối codebook 2D–3D qua ánh xạ thuận nghịch và cặp đồng bộ. | Camera chủ yếu chính diện phá vỡ giả thiết phủ đều phương vị. Tách chênh lệch trái/phải khỏi chênh lệch trước/sau. Không dùng chứng minh kỳ vọng trên nhiều góc làm bảo chứng cho một camera. |

Khảo sát thực nghiệm [Nagy và cộng sự](https://arxiv.org/abs/2511.01233v4), §3.1, cho thấy ở cử chỉ lời nói, đánh giá vẻ thật và khớp nội dung có thể lẫn nhau. Hoán đổi điều kiện trong cùng hệ sinh giúp giảm thiên kiến thích hệ dựng đẹp. Sang SLP cần đổi cả kích thích và câu hỏi. Hỏi người ký hiểu nội dung gì trước khi cho xem gợi ý, sau đó mới hỏi chuyển động có tự nhiên không.

### Khi nào cần giải một bài toán hình học?

- [Villegas và cộng sự](https://arxiv.org/abs/2109.07431v1) truyền tiếp xúc khi đổi hình thể, dùng tối ưu trong không gian encoder để sửa kết quả mạng. Đầu vào có sẵn hành động nguồn. Sinh từ câu phải tự chọn điểm đích, thời điểm và cả việc có cần chạm hay không.
- [CG-HOI](https://arxiv.org/abs/2311.16097v2) sinh chung chuyển động người, vật và tín hiệu tiếp xúc, dùng khoảng cách dự đoán để hướng dẫn lấy mẫu. [JointHOI](https://arxiv.org/abs/2607.01768v1) sinh bản đồ gần nhau biến đổi theo thời gian cho từng tay và ép đồng thuận với hình học. Tự nhất quán chưa chứng minh đúng ý. Mô hình hoàn toàn có thể chọn nhầm má rồi chạm rất chính xác.
- [FUSION](https://arxiv.org/abs/2601.03959v1) đặc biệt gần với ý tưởng lập kế hoạch. Mô hình prior toàn thân vô điều kiện và tối ưu nhiễu được dùng với ràng buộc đỉnh lưới theo thời gian do LLM trích từ lệnh tự tương tác. Mô tả trực tiếp hành động có thể nói rõ chạm vào đâu. Một câu cần dịch thường không nêu đích giải phẫu của từng ký hiệu.
- [MimicIK](https://arxiv.org/abs/2606.15148v2) đưa FK vào loss khi sinh biến thiên góc từ đích tay robot. [HardFlow](https://arxiv.org/abs/2511.08425v3), Thuật toán 1, đặt ràng buộc trên mẫu cuối của quá trình sinh và giải bài toán điều khiển. Thời gian tích phân của flow và thời gian thực hiện trong clip là hai trục khác nhau. Ràng buộc trên mẫu cuối có thể áp cho nhiều khung trong clip. Với nhãn suy đoán, cần cho phép vi phạm có phạt hoặc bỏ qua, tránh biến sai số gán nhãn thành ràng buộc cứng.

### Điều rút ra trước khi đọc đối chứng SLP

Có ít nhất bốn khả năng cho cùng một lỗi đầu ngón. Dữ liệu gốc không đủ rõ, codec không phân biệt được hai đích, mô hình ngôn ngữ không chọn đúng đích, hoặc decoder và renderer không thực thi được. Lần lượt thay một thành phần bằng tín hiệu đúng do người kiểm, giữ nguyên phần còn lại, sẽ có giá trị chẩn đoán cao hơn đổi cả kiến trúc. Các nhánh có tín hiệu đúng lấy từ đích chỉ dùng để chẩn đoán.

Để xem cơ chế nào đã có trong chính lĩnh vực, đọc [sáu bài mốc và các bài cạnh tranh](02-slp.md) rồi [đối chiếu tính mới](04-tinh-moi.md).
