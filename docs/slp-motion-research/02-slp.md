# 2 · Từ text đến ký hiệu, sáu bài mốc và các đối thủ gần nhất

[Đọc từ đầu](README.md) · [Biểu diễn ngoài SLP](01-bieu-dien-va-sinh-chuyen-dong.md) · [Đọc số liệu đúng giao thức](03-do-luong.md)

**Phạm vi.** SLP ở đây ưu tiên dịch câu viết thành chuỗi chuyển động ký hiệu 3D liên tục. ASL, CSL, DGS và BSL lần lượt là ngôn ngữ ký hiệu Mỹ, Trung Quốc, Đức và Anh. SLT dịch ngược từ ký hiệu sang văn bản. SLR nhận dạng ký hiệu. Gloss là nhãn quy ước cho một đơn vị ký hiệu. Một đầu ra giống dáng người, một đầu ra khớp một bản tham chiếu và một đầu ra được người ký hiểu đúng là ba mục tiêu có thể tách rời.

## 2.1 Phân loại bằng điều kiện lúc suy luận

| Tuyến | Thứ hệ thống đã biết khi bắt đầu | Ví dụ | Cần kiểm tra thêm |
|---|---|---|---|
| Text → motion | Text và ngôn ngữ đích | MaDiS, M3T, SEEL, LaCRoS | Độ dài do mô hình sinh hay đã cho trước? Có dùng gloss, nhãn phụ hoặc dữ liệu ngoài khi học? |
| Text + tra cứu → motion | Text và bộ nhớ tham chiếu | SOKE đầy đủ, SignSparK SR | Tra theo từ hay gloss dự đoán? Có khai thác cùng bản quay với test? |
| Gloss → motion | Đã có thứ tự gloss đích | Sign Stitching ở khâu ghép | Gloss thật và gloss dự đoán là hai thí nghiệm khác nhau. |
| Keyframe → motion | Đã biết một phần tư thế và lịch thời gian | SignSparK KF2P | Keyframe lấy từ clip đích chỉ dùng làm trần chẩn đoán cho khâu nội suy. |
| Tái tạo hay đổi hình thể | Có video, pose hoặc mã hóa của chính đích | SMPL-FX fitting, DexAvatar | Không suy ra khả năng chọn ký hiệu từ câu. |
| Pose → RGB | Đã có chuyển động điều khiển | [Diverse Signer Avatars](https://arxiv.org/abs/2508.15988v1) | Kiểm tra tính trung thực của renderer, phân biệt với chất lượng dịch. |

Khi bài viết là “gloss-free”, cần ghi riêng **huấn luyện** và **suy luận**. Dùng gloss làm giám sát CTC lúc học, dùng segmentor huấn luyện có nhãn, và tra gloss dự đoán lúc test tiêu thụ ba loại tài nguyên khác nhau. Cũng cần gắn cờ nếu không xác định được nguồn độ dài. Bảng trên không mặc định độ dài của tất cả hệ text-only đều do mô hình dự đoán.

## 2.2 Những vấn đề đã được đặt từ trước

- [Saunders và cộng sự, Progressive Transformers + MDN](https://arxiv.org/abs/2103.06982v1), phần counter decoding và công thức 16, đưa tiến độ vào giải mã, thay một ước lượng điểm bằng hỗn hợp Gauss. Mẫu hợp lý cho từng khung chưa đảm bảo lựa chọn nhất quán suốt câu. [Mixed SIGNals](https://arxiv.org/abs/2107.11317v2) tách dịch có giám sát gloss và kết hợp các đơn vị chuyển động. Vì vậy ý tưởng “lập kế hoạch rồi hoạt họa” đã có tiền lệ.
- [Ham2Pose](https://arxiv.org/abs/2211.13613v3) nhận ký pháp HamNoSys, tinh chỉnh từ từ thành pose. Đây là cách thử liệu một mô tả dưới cấp từ **được cung cấp sẵn** có hữu ích. [Sign Stitching](https://arxiv.org/abs/2405.07663v2) chuẩn hóa, cắt ghép, lọc và thay đổi nhịp ví dụ từ điển. Nó là đối chứng cần có khi muốn chứng minh giá trị của học chuyển tiếp.
- [Neural Sign Actors](https://arxiv.org/abs/2312.02702v2) dùng diffusion trên đồ thị giải phẫu SMPL-X từ dữ liệu How2Sign. [SignAligner](https://arxiv.org/abs/2506.11621v1) đồng sinh và hiệu chỉnh các nguồn pose, tay và thân trước khi dựng video. [Text2Sign Diffusion](https://arxiv.org/abs/2509.10845v1) chuyển diffusion sang mã ẩn với đầu vào text. Từng thay đổi khung xương, không gian sinh hay ghép nhiều nguồn quan sát đều có tiền lệ.
- [T2S-GPT, ACL 2024](https://aclanthology.org/2024.acl-long.183.pdf) dùng VQ thích nghi mật độ thông tin và dự đoán mã lẫn trường độ. [DARSLP](https://arxiv.org/abs/2504.06610v3) học latent riêng cho mặt, tay trái, tay phải và thân, dự đoán không tự hồi quy, chính quy hóa phân bố theo kênh. [SignLLM](https://arxiv.org/abs/2405.10718v3) nghiên cứu cả đa ngôn ngữ, đầu vào dạng câu hỏi và ưu tiên mẫu. Không dùng các bài này làm bằng chứng cho một chuẩn 3D thống nhất.

## 2.3 Signs as Tokens (SOKE)

**Đọc theo** [Zuo và cộng sự, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.pdf), §3.1–3.4, Hình 3–4, Bảng 1–4 và §4.3. Đây là bài được hiểu từ tên “Sign As Token”.

**Dữ liệu và mã.** Với CSL-Daily và PHOENIX-2014T, nhóm kết hợp OSX, WiLoR và tối ưu chiếu lại với điểm 2D. How2Sign dùng fit từ Neural Sign Actors. Mỗi khung có 133 tham số gồm 11 khớp thân trên, 30 khớp tay ở dạng xoay ba chiều và 10 hệ số biểu cảm. DETO tách ba VQ-VAE cho thân và mỗi tay, codebook 96/192/192, embedding 512. Có hệ số mặt trong biểu diễn đầu vào không đồng nghĩa mặt có một từ vựng độc lập đủ giàu.

**Mô hình sinh.** mBART nhận câu, mã ngôn ngữ và, trong cấu hình đầy đủ, mã ký hiệu từ điển. Khi một mục có nhiều ví dụ, SOKE giữ ví dụ có lỗi tái tạo thấp nhất. Ở bước $u$, embedding các phần trước được trộn, ba đầu dự đoán đồng thời. Phương trình 4 xấp xỉ phân bố bộ ba bằng tích có điều kiện trên cùng lịch sử. Các tay vẫn chia sẻ hidden state, nhưng khi đã cố định hidden state, mô hình không biểu diễn trực tiếp mọi tương quan giữa ba lựa chọn tại cùng bước. Dừng khi có đầu sinh EOS.

**Bằng chứng nội bộ.** Bảng 2, How2Sign, cột Avg DTW-PA-JPE, tuần tự không tra cứu 4,64, đa đầu không tra cứu 4,17 và đa đầu có tra cứu 3,34. Bảng 4 có lợi cho tách ba vùng. Nghiên cứu người dùng hỏi độ khớp với text, gồm 5 người ký ASL và 4 người ký CSL. Đọc cột cẩn thận. Các số 2,35 / 1,71 / 1,38 xuất hiện ở cột **Hand** trong Bảng 1–2 dù phần văn mô tả như trung bình.

**Đối chứng để vượt bài.** Cùng từ điển, giữ hoặc thay cách chọn ví dụ. Cùng số bước, so đầu độc lập với dự đoán có điều kiện giữa hai tay. Tách lỗi không tra được từ, chọn nhầm nghĩa và chuyển tiếp kém. Không gán lợi ích của từ điển cho kiến trúc tokenizer.

## 2.4 SignSparK

**Đọc theo** [Low và cộng sự, v4](https://arxiv.org/abs/2603.10446v4), §3, Bảng 3–8. FAST dùng hai luồng tay MANO từ WiLoR để dự đoán nhãn bắt đầu, bên trong và bên ngoài ký hiệu (BIO) với CE và CTC. Mỗi đoạn lấy đầu, giữa, cuối. NLF cho thân, WiLoR cho tay, TEASER cho mặt FLAME gồm 50 hệ số biểu cảm và xoay hàm 6D. Dữ liệu đa ngôn ngữ có cả một phần BOBSL.

**Cơ chế.** Với mask $M$, giữ khung đúng tại mốc, các vị trí khác nhận điểm trên đường từ nhiễu tới dữ liệu. U-Net nhận thời điểm, tín hiệu điều khiển, text. Việc bỏ điều kiện khi học cho phép chạy khi thiếu mốc. Có loss dựng lại một bước và khớp vận tốc khung hình. Cần kiểm tra mã khi tái lập vì công thức 3 in đích $x_1-C_t$ trong khi công thức 4 dùng $x_t+(1-t)v_t$. Trên vị trí không neo, $x_1-C_t=(1-t)(x_1-x_0)$, khác vận tốc không đổi của công thức 1. Đây là lưu ý về ký hiệu toán học, không kết luận phần mềm sai.

**Ba tuyến phải tách.** Bảng 3 có GF không keyframe và SR với text→gloss dự đoán→tra ba mốc mỗi gloss, chèn cách nhau 8 khung. Bảng 4 là KF2P. Trên CSL-Daily, DTW-PA-JPE tay ở hai tuyến Bảng 3 lần lượt là 2,00 và 1,37. Không diễn giải mức chênh này thành lợi ích nội suy ở cùng thông tin. Bảng 6 cho thấy chọn mốc theo đoạn tốt hơn ngẫu nhiên về tái tạo. Không chứng minh ba mốc tối ưu cho mọi loại đối lập. Phần người dùng gồm 6 người Điếc và 10 người nghe ký BSL, chấm lựa chọn về tự nhiên và khớp thị giác.

**Câu hỏi mở.** Một sự kiện đầu ngón ngắn giữa hai mốc có bị bỏ qua không? So mốc dự đoán với mốc oracle và mốc đều, cùng ngân sách, đo trực tiếp tỷ lệ giữ được sự kiện trong đoạn ngắn.

## 2.5 M3T

**Đọc theo** [Symeonidis-Herzig và cộng sự, v2](https://arxiv.org/abs/2603.23617v2), §3.1–3.4, §4.2–4.4, Bảng 1–4. Vấn đề đầu tiên là **chất lượng nhãn**. Bài chỉ ra mặt gần như bất động ở một số fit cũ. SMPL-FX dùng đầu FLAME với 100 chiều biểu cảm, điều khiển mí và hình học răng. Cần phân biệt khả năng của mô hình người với số hệ số và chất lượng thực mà bộ fit cung cấp.

**Cách học.** Ba FSQ-VAE huấn luyện riêng cho thân, tay dùng chung qua phản chiếu và mặt. FSQ làm tròn từng chiều bị chặn trên lưới mức hữu hạn, không học từng vector codebook như VQ. Mỗi 4 khung sinh bốn chỉ mục với dung lượng 100/150/150/216. mBART trung bình embedding, bốn đầu tạo mã, dừng chung khi một luồng báo EOS. Ở huấn luyện LM, lấy ngẫu nhiên batch sinh hoặc dịch ngược với xác suất ngang nhau. Dừng chung có thể cắt phần cuối của một luồng chậm.

**Bằng chứng.** BT BLEU-4 CSL-Daily của cùng hệ chấm tăng 4,74 → 5,80 khi thêm mục tiêu SLT, mốc pose tham chiếu 7,11, xem Bảng 2. Bảng 1 có ngoại lệ quan trọng. Lỗi PA tay trên PHOENIX là 1,46, cao hơn SOKE 1,38. Mỗi hệ được chấm theo bộ fit riêng. Hình 5 dùng 16 người, 6 cặp video để hỏi biểu cảm và chất lượng tổng thể.

**Chỗ cần kiểm toán.** Bảng 4, NMFs-CSL tập dễ nhầm, M3T Top-1 58,3% so với BEST 49,0%. Tuy nhiên §3.4 nói rõ đầu dò đọc hidden state liên tục ngay **trước FSQ** của clip thật. §4.3 nói rõ không chạy bộ phân loại đó trên đầu ra sinh. Không thể suy từ con số này rằng chỉ mục rời rạc, clip dựng lại hay câu sinh ra đã giữ đối lập. So với hệ BEST cũng thay đổi nhiều yếu tố cùng lúc. Cần kiểm tra ngay trên một encoder với mặt thật, mặt bị tráo có kiểm soát và đầu ra sau lượng tử hóa.

## 2.6 MaDiS

**Đọc theo** [Zuo và cộng sự, v2](https://arxiv.org/abs/2601.19577v2), §3, Bảng 1–6, Hình 6–7. Bài giữ tokenizer ba phần SOKE, thay cơ chế mô hình ngôn ngữ. Qwen3-0.6B-Base được mở attention hai chiều để học masked diffusion trên token. Khi chọn một vị trí, các phần cơ thể tại vị trí đó được che đồng thời.

- **Tiền huấn luyện.** Mask cả text lẫn motion trên ba bộ dữ liệu. Dự đoán ID bằng CE có trọng số theo tỉ lệ mask, chiếu hidden về vector codebook bằng smooth L1, qua decoder đông cứng để khôi phục chuyển động. Có giám sát hình học dù thao tác sinh là rời rạc.
- **Tinh chỉnh.** Tách theo từng bộ, giữ text hiện. UTC bắt quá trình mở mask phải đi qua hai trạng thái phủ đều tại một phần tư và một nửa số token đã hiện. Trong từng giai đoạn chọn theo độ tin cậy. MoP học trọng số mềm giữa các embedding có nguồn từ codebook cho thân và hai tay. Đây là trộn thông tin vào, chưa phải phân bố chung chính xác của mọi kết hợp đầu ra.
- **Suy luận.** Mặc định 100 vị trí, tương ứng tối đa 400 khung, 25 bước, cắt theo EOS. Đánh giá cần tách mẫu bị giới hạn độ dài, tính cả chi phí giải mã. Hình 6 cho thấy số bước ít hơn cũng đổi chất lượng.

**Bằng chứng giới hạn.** Bảng 3, CSL-Daily, hai mốc đều đạt DTW-JPE tay 7,96 so với 8,44 khi mở đoạn liền nhau ở cùng hai mốc. Bảng 6 đánh giá truy hồi của SiCLIP trên dữ liệu đánh giá của encoder, không phải kết quả sinh ở Bảng 1. SiBLEU tính trùng n-gram ID, chỉ so được nếu dùng cùng từ vựng và cách mã hóa. Hình 7 dùng 5 người ký CSL chuyên nghiệp và 15 mẫu mỗi hệ với text hiện sẵn. Tương quan ở đó không bảo đảm đầu dò phân biệt được một lỗi ngón cục bộ trong ngữ cảnh mới.

**Bài thử.** Đối chiếu che đồng bộ với che riêng từng kênh, giữ tổng số token bị che. Lấy đoạn cùng nghĩa hoặc khác đúng một thuộc tính, đo dự đoán có dùng luồng còn hiện để phục hồi nội dung thật không. Tránh ngộ nhận độ tự tin cao ở token thường gặp là độ quan trọng ngôn ngữ.

## 2.7 SignNMFlow

**Đọc theo** [He và cộng sự, v1](https://arxiv.org/abs/2609.33339v1), công thức 5–13, Thuật toán 1, Phụ lục C.5, D.1 và Bảng 3–5. Bài tập trung vào đường vận chuyển trong **thời gian sinh mẫu**, không phải đường đi của tay giữa hai khung video.

1. Mỗi khớp là quaternion đơn vị với quy ước dấu, các khớp tạo thành tích các mặt cầu $S^3$. Kênh biểu cảm vẫn Euclid. Phân bố nguồn quay dùng bán cầu theo quy ước, nguồn biểu cảm là Gaussian.
2. Phân cụm pose huấn luyện, lấy trọng số tần suất, khoảng cách kernel và scatter trong không gian tiếp để xây $G(x)=m(x)(S(x)+\rho I)^{-1}$. Năng lượng trong bài dùng $\dot x^\top G(x)^{-1}\dot x$. Không tự đảo ma trận một lần nữa khi triển khai.
3. Từ đường trắc địa, thêm hiệu chỉnh tiếp tuyến học được, $x_t=\mathrm{Exp}_{x_0}(t\,\mathrm{Log}_{x_0}x_1+t(1-t)\epsilon_\theta)$. Hệ số $t(1-t)$ giữ hai đầu. Tối thiểu hóa năng lượng, đóng băng mạng hiệu chỉnh, học bộ sinh dự đoán đích, chuẩn hóa lại từng quaternion.
4. Khi lấy mẫu, mỗi bước ước lượng lại đích, cắm đích vào công thức đường đi neo theo nguồn ban đầu. Phụ lục dùng 5 bước. Cần tính cả mạng hiệu chỉnh khi báo chi phí.

**Bằng chứng quan trọng.** Bảng 3, CSL-Daily, DTW-JPE All theo đúng cách tính của bài, 6D tuyến tính 20,08 → chỉ đổi sang quaternion tuyến tính 21,25 → đường trắc địa 18,31 → thêm hiệu chỉnh 16,86. Bảng 5 cho thấy đích sạch tốt hơn vận tốc trong hai cấu hình được thử. Hình 4, 5 người ký CSL × 18 mẫu, chọn giữa ba hệ dựa vào cả text và độ chân thực, 81,11% lựa chọn cho SignNMFlow. 90 lựa chọn có cấu trúc lặp theo người và câu.

**Điều còn thiếu.** Mật độ của tư thế trong train không phải xác suất đúng của một ký hiệu trong câu. Thử riêng các cấu hình hiếm và nhóm hay bị che. Không gọi việc thêm đường trắc địa là mới. Không kết luận mô hình được cấp độ dài thật chỉ vì chưa tìm thấy mô tả rõ bộ dự đoán độ dài trong bản này.

## 2.8 SEEL

**Đọc theo** [Zuo và cộng sự, v1](https://arxiv.org/abs/2611.33588v1), §3.2–3.4 và phụ lục A, B. Đây là đối thủ bắt buộc cho bất kỳ đề xuất nào chọn token theo chất lượng sau giải mã. Giữ kiến trúc tokenizer kiểu SOKE và bộ sinh kiểu MaDiS. Khởi tạo tokenizer ngẫu nhiên, LM từ Qwen3-0.6B-Base. Huấn luyện chung trên từng bộ, không cần tiền huấn luyện riêng trên ký hiệu.

### Hai chiều truyền tín hiệu

| Thành phần | Thao tác | Gradient đi đâu? |
|---|---|---|
| Reconstruction-aware generation (REG) | Ở vị trí bị che, ghép 8 ứng viên gồm 1 mã tham chiếu, 4 mã xác suất cao, 2 lân cận và 1 ngẫu nhiên. Thay từng ứng viên vào ngữ cảnh tham chiếu cố định. Đánh giá lỗi khớp 3D tương đối với chậu trong cửa sổ 16 khung. Loại mã tệ hơn tham chiếu quá biên, softmax âm lỗi rồi CE. | Dừng gradient qua điểm và phân bố đích. Cập nhật bộ sinh. Đây là xếp hạng ứng viên theo lỗi hình học cục bộ. |
| Generation-aware tokenization (GET) | Vị trí hiện cấp kỳ vọng vector theo khoảng cách encoder–codebook cho bộ sinh. Vị trí bị che dùng kỳ vọng theo phân bố bộ sinh để giải mã, vị trí hiện tại decoder vẫn dùng mã tham chiếu đã tách gradient. Đo L1 đầu ra. | Giữ nguyên tham số bộ sinh và decoder trong phép tính này, cho gradient đi qua đầu vào tới encoder ở ngữ cảnh hiện. Không thay toàn bộ các phép lượng tử của pipeline bằng kỳ vọng. |
| Học cơ sở | Tái tạo, commitment, EMA codebook và CE token. | Duy trì đường học bình thường. Khi test chỉ dùng bộ sinh với mã cứng và decoder. |

**Bằng chứng nội bộ.** Bảng 2 trên CSL-Daily, với bộ sinh không tiền huấn luyện thêm trên ký hiệu. Số dưới đây giữ nguyên đơn vị tác giả báo cáo.

| Cấu hình | MPJPE tái tạo ↓ | PPL sinh ↑ | DTW-JPE All ↓ | SiCLIP R@1 ↑ |
|---|---:|---:|---:|---:|
| Hai giai đoạn | 43,54 | 68,90 | 13,81 | 31,49 |
| E2E dùng STE trực tiếp | 45,95 | 53,21 | 14,41 | 30,58 |
| REG | 43,54 | 82,98 | 12,38 | 36,64 |
| GET | 40,19 | 106,54 | 11,73 | 37,47 |
| REG + GET | 38,62 | 121,16 | 10,86 | 41,84 |

PPL ở đây là số mã hiệu dụng theo tần suất sử dụng, lấy trung bình nhân giữa các phần, khác perplexity dự đoán của LM. Bảng S1 báo 38,15 GPU-giờ cho hai giai đoạn, 44,05 cho REG và 66,20 cho cả hai trên cấu hình của họ. Do đó cần so cả cùng số bước lẫn cùng chi phí. §4.1 có 6 người ký CSL chuyên nghiệp chấm độ đúng và khớp text trên 25 mẫu cho mỗi hệ, điểm 7,20/10 cho SEEL. Không quy đổi điểm đó thành tỉ lệ hiểu câu.

**Giới hạn có thể kiểm chứng.** REG chấm một lần thay thế với hàng xóm đúng. Khi sinh, hàng xóm có thể cùng sai. Lỗi joint trung bình có thể xếp một mã sai thuộc tính lên cao hơn một mã đổi phong cách. GET giải mã kỳ vọng, trong khi $D(\mathbb E Z)$ thường khác $\mathbb E D(Z)$. Đây là ba giả thuyết về lỗi có thể xảy ra. Bài đã kiểm chứng lợi ích thực tế của REG và GET, nên phải trực tiếp đếm số trường hợp xếp hạng sai trước khi sửa chúng.

## 2.9 Các đối thủ làm thay đổi câu hỏi nghiên cứu

### Token ngữ nghĩa đã được thử theo nhiều cách

| Bài | Đặt tín hiệu ngôn ngữ ở đâu? | Hệ quả cho tuyên bố mới |
|---|---|---|
| [Uni-SLTP](https://arxiv.org/abs/2608.09045v1), §3.2–3.3 | Tầng đầu SR-RVQ nhận CTC và tương phản. Dừng gradient tái tạo trực tiếp qua mã đầu, để phần dư hấp thụ chi tiết. Một mô hình tự hồi quy sinh hai chiều. | Cần ghi rõ có giám sát gloss. Không lấy việc tách nghĩa và tái tạo làm đóng góp duy nhất. |
| [SeRV](https://arxiv.org/abs/2609.05742v2), §3.2–3.3, §6 | Tương phản câu ở tầng 0, so token text với tổng các lớp đã lượng tử hóa bằng phép lấy max hai chiều. GPT sinh theo bước và độ sâu. ASL trên How2Sign và OpenASL. | Bản gốc không mô hình hóa biểu cảm mặt, không giám sát trực tiếp hình tay hay hướng. Bản tái triển khai thêm mặt ở bài khác là hệ khác. |
| [SRVQ](https://arxiv.org/abs/2611.06781v2), phần SRV Quantizer | Text và gloss hướng tầng ngữ nghĩa, sau đó sinh mã động học. Dùng bộ sinh mask và điều kiện theo từ. | Khác SeRV dù tên rất gần. So cả tài nguyên nhãn, khả năng khôi phục và khả năng sinh. |
| [SIGNTOK](https://arxiv.org/abs/2611.23944v2), công thức 5–11 | Latent liên tục, các đầu phụ về động học, câu và từ. Token từ lấy ở đầu vào mBART, so cửa sổ với từ, cho phép cửa sổ khớp ô rỗng. Sau đó dùng SignFlow trong latent. | Tăng truy hồi cùng câu khác người ký chưa loại hết thông tin về người ký. Máy chấm Uni-Sign trên PHOENIX còn giảm 7,12 → 6,79 so với sinh trong pose. |
| [LaCRoS](https://arxiv.org/abs/2612.15280v1), §3 | Tách bốn kênh kể cả mặt, chuyển cổ tay về mã tay. Từng đoạn thường 5 khung ở 25 fps, chiếu lên 4 cơ sở cosine. Huấn luyện lượng tử phần dư với dropout, căn lớp thô với tập từ nội dung không thứ tự. LM chỉ sinh lớp thô và độ dài, decoder nhỏ bổ sung hai lớp. | Phải vượt cách dùng từ, lớp thô và loss FK khuỷu/cổ tay ở cùng tài nguyên. Giám sát nội dung theo tập từ không phân biệt mọi thay đổi thứ tự, vai hay phạm vi ngữ pháp. |

**Phản ví dụ mạnh nhất cho tối ưu tái tạo.** [LaCRoS, Bảng 3–5](https://arxiv.org/abs/2612.15280v1), CSL-Daily, tăng từ 2 lên 8 lớp tinh chỉnh nâng BLEU-4 qua Uni-Sign của **tái tạo** từ 15,9 lên 18,2, nhưng điểm **sinh** giảm từ 7,00 xuống 5,53. Thêm dung lượng giải mã có thể thêm quyết định khó dự đoán. Phải đo sự đánh đổi này trực tiếp. So sánh cùng Llama-1B phù hợp hơn lấy hệ 3B có thêm 1,55 triệu clip huấn luyện LM làm đối chứng kiến trúc. Ngay cả với cùng LM vẫn phải kiểm soát chiến lược lấy mẫu, đặc biệt greedy so với top-k.

**Không bỏ qua kết quả âm.** Theo §3.2, các cách cắt biên theo ký hiệu hoặc biên học không thắng cách cắt cố định trong các cấu hình được báo. §5.2 cho biết gắn loss FK giúp thân nhưng tăng lỗi mặt. §5.4 có 10 người so clip nào giống tham chiếu hơn, 74% lựa chọn cho hệ lớn có tiền huấn luyện khi gộp ba đối thủ. Đây là phép đo độ giống một mẫu, không phải thử hiểu mù.

### Lịch sinh, ghép kênh và tín hiệu vật lý

- [SignPR, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_SignPR_A_Progressive_Vector-Quantized_Diffusion_Framework_for_Sign_Language_Production_CVPR_2026_paper.pdf) phân rã tinh chỉnh cấu trúc từ ngữ nghĩa tới vùng cơ thể, kết hợp diffusion theo khối có thứ tự và sửa đoạn trước. [BLANC](https://arxiv.org/abs/2610.24109v1), §3.2–3.3, dùng stride thân 4 và mỗi tay 2. Teacher phát hiện biến đổi đa tỉ lệ, phân hoạch phủ kín bằng quy hoạch động, học dự đoán độ dài khối và dừng, sinh song song trong khối, tinh chỉnh tay có điều kiện trên thân. Phụ lục, công thức 37, đã so trạng thái sự kiện với text bị tráo trong batch. Đây là đối thủ cho cả đa tốc độ, lịch thích nghi, ghép kênh và huấn luyện phản thực.
- [SignGPT](https://arxiv.org/abs/2609.21709v1) tái dùng đặc trưng lượng tử phân cấp theo phần làm embedding cho LM chung hai chiều, dự đoán nhiều token bất đối xứng. [HybridSign, ACL 2026](https://aclanthology.org/2026.acl-long.31.pdf) kết hợp dự đoán nhân quả với tinh chỉnh bằng flow và attention xét độ tin cậy điểm 2D. [ILRSLP](https://openaccess.thecvf.com/content/ICCV2025W/MSLR/papers/Kiziltepe_Iterative_Latent_Refinement_for_Robust_Non-Autoregressive_Sign_Language_Production_ICCVW_2025_paper.pdf) lặp tinh chỉnh latent theo vùng. Cần so thời gian đến khung đầu riêng với thông lượng và chất lượng khi đã sinh xong.
- [FGDM, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_Focal-General_Diffusion_Model_with_Semantic_Consistent_Guidance_for_Sign_Language_CVPR_2026_paper.pdf) xử lý gloss→pose với GCN thích nghi cho chi tiết cục bộ và Transformer cho toàn cục. [SignRR](https://arxiv.org/abs/2608.28568v3) bắt đầu bằng đoạn thật truy hồi rồi tinh chỉnh cả câu qua RVQ theo vùng. [Motion is the Choreographer](https://arxiv.org/abs/2508.04049v1) cũng dùng từ điển động tác và chuyển sang quỹ đạo liên tục. Đổi sang text→pose cần tính cả lỗi ở đầu vào gloss hoặc từ điển.
- [SLP dùng quaternion và học tương phản](https://arxiv.org/abs/2508.14574v1) đã xử lý biến thiên giữa người ký. [PIDiffSign, v2](https://arxiv.org/abs/2607.14836v2), §4–5, nghiên cứu đầu ra FK qua hướng và chiều dài xương trên tuyến gloss, với prior động lực học. Lợi ích động lực học phụ thuộc dữ liệu và backbone. Tác giả báo cả lần huấn luyện sụp về pose trung bình. [Fauré và cộng sự, GenSign 2026](https://openaccess.thecvf.com/content/CVPR2026W/GenSign/papers/Faure_The_Impact_of_VAE_Design_on_Latent_Pose_Representations_for_CVPRW_2026_paper.pdf), Hình 5–6, cho thấy khác biệt độ biến thiên và số chiều hữu hiệu của latent đáng xem xét khi lỗi dựng không dự đoán tốt chất lượng sinh. Đây là phân tích trên ít cấu hình.
- [SOT](https://arxiv.org/abs/2611.33818v1), công thức 7–10, ghép nhiễu và mục tiêu trong batch bằng Hungarian trên chi phí pose cộng sai khác DCT có trọng số tần số. Đây là ghép mẫu lúc học flow, khác bài toán căn từ vào khung. [SignFML](https://arxiv.org/abs/2612.11238v1), §3–4.7, huấn luyện AE, prior, flow đa tỉ lệ, dự đoán độ dài và phạt khoảng cách đặc trưng SLT khi $t>0{,}3$. Thử nhiều bộ dịch ngược và độ mượt đầu ra. Kết quả chỉ trên một miền dự báo thời tiết.

### Âm vị, mặt và bắt dáng đã có những gì?

| Đường nghiên cứu | Tiền lệ đã đọc | Không được suy rộng |
|---|---|---|
| Dùng thuộc tính làm điều kiện | [Hong và Košecká](https://arxiv.org/abs/2603.17388v2) thêm thuộc tính ASL-LEX cho từ đơn. CLIP với mô tả tự nhiên phục hồi nhiều so với chuỗi ký pháp, nhưng độ chính xác 0,794 vẫn thấp hơn gloss-only 0,838 dù FID tốt hơn. [HandMDM](https://openaccess.thecvf.com/content/CVPR2026/papers/Bensabath_Text-Driven_3D_Hand_Motion_Generation_from_Sign_Language_Data_CVPR_2026_paper.pdf) dùng mô tả tay, vị trí đầu/cuối và chuyển động rút từ tài nguyên ký hiệu. | Biết mô tả cơ thể hoặc gloss ở đầu vào dễ hơn tự dịch ý. Nhãn từ điển dạng chuẩn có thể sai với biến thể thật. |
| Dấu hiệu ngoài tay trong sinh | [Zhang và cộng sự, CHI 2025](https://arxiv.org/abs/2502.05661v1), §3–5, dùng LLM cho cấu trúc tay và ngoài tay, ghép pose, sửa biểu cảm rồi tạo video. 30 người Điếc hoặc khiếm thính tham gia. Bản có biểu cảm được đánh giá tích cực hơn nhưng chênh lệch điểm bản dịch người xem cung cấp giữa hai bản có/không biểu cảm chưa rõ, $p=0{,}364$. [Lacerda và cộng sự](https://arxiv.org/abs/2307.06124v1) đã nghiên cứu nhịp và mouthing trong hoạt họa LGP. | “Thêm mặt” và đánh giá cảm nhận đều đã có. Không đủ bằng chứng để suy ra đúng phạm vi câu hỏi hay phủ định từ độ động của mặt. |
| Nguồn nhãn 3D | [SGNify](https://arxiv.org/abs/2304.10482v1), §3, dùng ràng buộc đối xứng và ổn định hình tay theo lớp ký hiệu, có xử lý tự tiếp xúc. [DexAvatar](https://arxiv.org/abs/2512.21054v1) dùng prior cơ sinh học thân/tay. [KeepSign](https://arxiv.org/abs/2612.17011v1) tách xử lý hình tay nhòe và miệng bị che. [SignAvatars](https://arxiv.org/abs/2310.20436v3) cung cấp tài nguyên nhiều kiểu điều kiện, [MySign](https://arxiv.org/abs/2611.11115v1) nghiên cứu mocap từ đơn BIM. | Dùng prior để *ước lượng* chuyển động thật chưa chứng minh prior giúp *chọn* động tác từ văn bản. Chấm trên chính nhãn do prior làm sạch có thể thiên vị nó. |
| Biến thiên ngôn ngữ và quan sát | [Imai và cộng sự](https://arxiv.org/abs/2510.23842v2) phân tích thay đổi vận động qua các lần nhắc lại thuật ngữ trong ASL. [Kuznetsova và Kimmelman](https://arxiv.org/abs/2403.10367v2) chỉ ra khó khăn theo dõi lông mày bằng MediaPipe và OpenFace trong dữ liệu khảo sát. | Không làm phẳng mọi biến thiên cùng từ. Không lấy phần thiếu vì che khuất làm âm tính. |
| Kết xuất | [LMT](https://openaccess.thecvf.com/content/WACV2024/papers/Xie_Sign_Language_Production_With_Latent_Motion_Transformer_WACV_2024_paper.pdf) học mã ẩn video trực tiếp từ gloss. [SignRefine](https://arxiv.org/abs/2609.08496v1) tinh chỉnh cục bộ tay/mặt trong mô hình video từ điểm 2D. | Độ sắc nét, danh tính và chuyển động nguồn là các biến riêng. Dùng cùng avatar, tốc độ và góc nhìn cho thử nghiệm ngôn ngữ. |

## 2.10 Hai đính chính ở mức triển khai

Khi đọc lại bản mã tác giả, có hai điểm cần ưu tiên hơn suy đoán chỉ từ văn bản bài.

1. [SignSparK, hàm huấn luyện, dòng 220–263](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/signspark/rflow.py#L220-L263) dùng đích $x_1-x_0^{\mathrm{neo}}$. Nguồn đã thay bằng đích tại mốc, các khung khác vẫn là nhiễu. Như vậy đích bằng 0 tại mốc và $x_1-x_0$ ở nơi khác. Đó là phiên bản nên tái lập khi dùng mã này. [Tác giả cũng ghi](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/README.md#L74) bộ fit phát hành đã tối ưu lại điểm tiếp xúc và checkpoint học trên lượng dữ liệu lớn hơn 15 lần. Không gộp với số trong paper.
2. MaDiS mô tả SiBLEU-4. [Hàm trong bản mã đã kiểm](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/generation.py#L16-L36) dùng trùng khớp từng ID có cắt theo tần suất và phạt chuỗi ngắn. Bản đó không kiểm tra cụm bốn ID. Không suy ngược bản mã nào đã tạo các bảng đã xuất bản. [Phần 3](03-do-luong.md) theo dõi cả chiều truy hồi, đường DTW và thử trường hợp biên.
