# 4. Tính mới và tài liệu

Rà soát này **chưa đầy đủ**. Hai bài gần nhất được đọc phần phương pháp và ablation; các bài khác lấy từ tổng quan trước (`docs/slp_redesign/02_tong_quan_tai_lieu.md`).

## 4.1 Hai công trình gần nhất

| | [LIGHT](https://arxiv.org/abs/2603.25734) | [Semantic-First Diffusion](https://arxiv.org/abs/2512.04926) | Ở đây |
|---|---|---|---|
| Bài toán | Người cầm vật, từ text | Sinh ảnh | Câu → ký hiệu |
| Phần có nhịp riêng | Thân + tay đi trước, vật đi sau | Latent ngữ nghĩa trước, chi tiết sau | Thân → cổ tay → bàn tay |
| Nhịp riêng dùng để | Tạo hướng dẫn, bằng một nhánh chạy thêm | Thứ tự sinh | Thứ tự sinh |
| Theo chuỗi động học | Không nêu | Không | Có |
| Đưa tư thế 3D lại cho mạng giữa các bước | Không nêu | Không | Có |
| Xuất phát từ | Nhiễu | Nhiễu | Bản phác của chính mạng |
| Đối chứng cùng nhịp / lệch nhịp | Không thấy | FID 5,24 → 3,03 (tác giả không ghi rõ hàng đầu là độ lệch 0) | Chưa chạy (`together`) |

Phụ lục D của LIGHT chỉ đọc được qua bản tóm tắt.

## 4.2 Từng ý tưởng: đã có ở đâu?

| Ý tưởng | Đã có | Nhận là mới được không? |
|---|---|---|
| Mỗi phần một nhịp khử nhiễu | LIGHT, Semantic-First | **Không** |
| Luồng riêng cho từng bộ phận, có trao đổi | [GestureLSM](https://arxiv.org/abs/2501.18898), [TalkFlow](https://arxiv.org/abs/2610.40972) | **Không** |
| Flow xuất phát từ kết quả hồi quy | [PMRF](https://arxiv.org/abs/2410.00418) cho ảnh; [CSFM](https://arxiv.org/abs/2602.05951) với điểm xuất phát học được | **Không** |
| Phản hồi tư thế 3D giữa các bước | Có sẵn trong V23 của ta; chưa tìm kỹ ở bài khác | Chưa rõ |
| Neo theo ký hiệu, không gloss | Chưa thấy bài ghép kế hoạch theo thời gian với bộ sinh ngang mức SEEL | Có thể, cần tìm kỹ hơn |
| Cho mạng biết điều kiện đáng tin đến đâu, lúc sinh hỏi mức cao | [Coherence-Aware Diffusion](https://arxiv.org/abs/2405.20324), CVPR 2024: điểm cho cả mẫu, hoặc cho từng điểm ảnh của bản đồ ngữ nghĩa; [MIRO](https://arxiv.org/abs/2510.25897) với điểm thưởng | **Không**, riêng cơ chế này đã có |
| Mẫu chuyển động lấy từ dữ liệu làm điểm xuất phát của flow | [OpenFlyV2](https://arxiv.org/abs/2610.39287): tâm cụm K-means cho quỹ đạo máy bay không người lái (mục 4.7) | **Không**, riêng ý "xuất phát từ mẫu" đã có |
| Mẫu *theo từng ký hiệu*, cân theo bằng chứng gióng chéo, không gloss, ghép nối theo thời gian; bằng chứng báo cho mạng theo *từng ký hiệu* | Chưa thấy trong 9 lượt tìm (26/12) | Có thể, cần tìm kỹ hơn |
| Thứ tự theo chuỗi cánh tay, khép vòng bằng 3D | Không thấy trong một lần tìm | Có thể, **nếu** thí nghiệm cho thấy có ích |

## 4.3 Luận điểm có thể dùng cho paper

> Flow trong các hệ sinh ký hiệu dựa trên mạng ngôn ngữ có thể thoái hoá thành hồi quy lặp. Tách việc chọn ký hiệu khỏi việc tạo hình, và cho flow vận chuyển bản phác theo chuỗi cánh tay với phản hồi 3D, trả lại vai trò cho flow.

| Phần của luận điểm | Bằng chứng hiện có |
|---|---|
| Flow thoái hoá thành hồi quy lặp | Có, trên V23, hai bộ dữ liệu. Chưa kiểm trên hệ thống của người khác |
| Neo theo ký hiệu mang nội dung | Có, hai bộ, có đối chứng |
| Flow vận chuyển bản phác có ích | **Yếu.** Hồi quy một bước đạt gần bằng cả mô hình (docs/03, mục 3.5). Vòng 14: lợi 0,059 Hand, không thêm ký hiệu. Không đủ làm ý chính |
| Thứ tự theo chuỗi cánh tay có ích | **Chưa có** |
| Vượt SEEL | **Chưa có** |

## 4.4 Phải công bố

- Dãy ký hiệu CSL đến từ 5 mBART train chéo trên tập train; PHOENIX, How2Sign dùng danh sách từ chức năng và bộ rút gốc từ.
- Khởi tạo từ checkpoint V23. V23 không đọc gloss (kiểm mã ngày 26/12; checkpoint có trước mọi mã dùng gloss trong thư mục đó).
- **Kho mẫu ký hiệu được tra theo tên lúc sinh.** Không gọi là "không tra cứu gì". Nói rõ: trung bình từ tập train, ít nhất 5 clip mỗi mục, không từ điển ngoài, không clip thật lúc sinh; và luôn có hàng không có kho mẫu (`anchor`) trong bảng chính. Số liệu: `bank_facts.py`.
- Tên ký hiệu lấy từ chính câu văn sau khi bỏ từ chức năng là "pseudo-gloss" theo nghĩa của [Sign2GPT](https://arxiv.org/abs/2405.04164) (ICLR 2024), bài vẫn được gọi là gloss-free.
- Bộ mã hoá chuyển động **và mạng sinh V23** học chung trên tập train của ba bộ, rồi mới học riêng từng bộ. MaDiS cũng học trước chung (200 epoch) rồi học riêng; SEEL thì không ("Without pretraining on sign language data", 150 epoch mỗi bộ).
- **Độ dài clip.** SEEL dùng nguyên cơ chế của MaDiS: khung 100 token, độ dài do token kết thúc câu quyết định (phụ lục A của họ). Đầu ra MaDiS đã phát hành dài 0,99 / 0,82 / 0,64 lần thật. SEEL không nêu tỉ lệ của mình, nên chỉ được viết "có thể", không được viết là sự thật.
- Bộ đọc train bằng gloss chỉ để chấm và chọn thiết kế trên validation.
- Các phép đo dùng gloss thật (oracle) chỉ để chẩn đoán.
- Có dùng công cụ AI trong nghiên cứu, viết mã và đọc tài liệu.

## 4.5 Tài liệu cho hai hướng tiếp theo (26/12, đang làm tiếp)

Đọc toàn văn qua bản HTML; phần phụ lục của SignRR và phần cuối của ReMoDiffuse, MoRAG chỉ qua bản tóm tắt. ReMoDiffuse, MoRAG là sinh chuyển động người nói chung.

| | [SignRR](https://arxiv.org/abs/2608.28568) | [SemRAG](https://arxiv.org/abs/2611.18189) | [ReMoDiffuse](https://arxiv.org/abs/2304.01116) | Hướng B |
|---|---|---|---|---|
| Đầu vào lúc sinh | **Gloss** | Câu văn, **độ dài clip cho sẵn** | Câu văn; công thức xếp hạng có dùng độ dài mong muốn | Câu văn |
| Thứ được đưa vào | Một đoạn thật cho mỗi gloss, nối lại | Một câu train gần nghĩa | Cả clip, 1–3 clip | Vài lần ký thật của mỗi ký hiệu |
| Cách đưa vào | Đầu vào của RVQ-VAE | Cross-attention, có cổng theo thời gian | Cross-attention | Cross-attention |
| Loại clip của chính nó khi train | Không nêu | Có | Không nêu | Có |
| Nhiều mẫu hơn thì sao | Không thử | **Kém dần** (Hình 3a, không có số) | FID 0,186 / **0,155** / 0,217 với 1 / 2 / 3 | Chưa biết |

**Rút ra**

- Chưa thấy bài nào cho mạng *chú ý vào nhiều lần ký thật của cùng một ký hiệu*, không gloss. Mới là kết quả của vài lượt tìm, chưa phải khẳng định tính mới.
- Hai bài có thử số mẫu đều cho thấy nhiều mẫu hơn không tự nhiên tốt hơn.
- **Rủi ro về so sánh công bằng.** Nếu lúc sinh mạng nhìn vào clip thật của tập train thì phương pháp thuộc nhóm truy hồi, không còn cùng loại với MaDiS, SEEL, SignNMFlow.
  Muốn giữ hàng chính là câu văn → chuyển động thì clip thật chỉ được dùng **lúc train**: dạy mạng, rồi bỏ đi khi sinh.
- Vì vậy hướng A (một mạng vừa viết dãy ký hiệu vừa phác chuyển động) được xét trước; hướng B chỉ xét ở dạng "chỉ dùng lúc train".

**Kế hoạch có được chuyển động cuối dạy lại không?** Câu hỏi quyết định tính mới của hướng A. (Đọc HTML; phần cuối mỗi bài chỉ qua bản tóm tắt.)

| | Kế hoạch là gì | Chuyển động cuối có dạy lại phần viết kế hoạch? |
|---|---|---|
| [ActionPlan](https://arxiv.org/abs/2603.13500) | Latent chữ theo khung, nhãn hành động của BABEL | Bài không nêu. Hai phần chung một mạng nên loss chuyển động có chạm vào trọng số chung |
| [Latent Motion Reasoning](https://arxiv.org/abs/2512.24100) | Token thô 4 khung, căn theo câu | Không nêu |
| [MoTok](https://arxiv.org/abs/2603.19227) | Token chuyển động rời rạc | Không nêu; loss tái tạo chỉ dạy bộ mã hoá |
| [SignFML](https://arxiv.org/abs/2612.11238), [A2V-SLP](https://arxiv.org/abs/2602.11861) | Không có dãy ký hiệu, không có thời lượng từng ký hiệu | – |

Không bài nào thử dãy đúng (oracle) để biết trần của phần lập kế hoạch. Mới tìm vài lượt nên chưa đủ để khẳng định tính mới.

**Hai bằng chứng bên ngoài khớp với chẩn đoán của ta**

- [SRVQ](https://arxiv.org/abs/2611.06781), mục 4.2: chỉ sinh tầng ngữ nghĩa cho DTW **tốt hơn** nhưng truy hồi **kém hơn** bản đầy đủ (PHOENIX: Body 4,70 so với 5,33; R@1 57,5 so với 70,3), và tác giả nói dáng trung bình hợp với thứ DTW thưởng.
- [Diagnosing Collapse](https://arxiv.org/abs/2606.01643): hồi quy từ câu văn co về trung bình (độ đa dạng 0,34–0,55 so với thật), khuếch tán thì không, nhưng cả hai đều ít bám câu trên How2Sign (0,95–0,98; 1 là như câu ngẫu nhiên).
  Thước đo này đáng dùng thêm: nó chỉ ra đúng chỗ hỏng của How2Sign.

## 4.6 Vì sao cần thước đo nội dung ngoài DTW (26/12)

[Diagnosing Collapse in Sign Language Production](https://arxiv.org/abs/2606.01643) (Hong và Košecká) chỉ ra rằng FID không đổi khi tráo đầu ra giữa các câu. Trên How2Sign, mô hình khuếch tán của họ có khoảng cách ghép đúng chỉ nhỏ hơn ghép tráo khoảng 2 % (ρfaith 0,98). Họ đề nghị báo cáo ρdiv và ρfaith cạnh FID và BLEU dịch ngược.

Phép thử của ta (Uni-Sign chọn câu đúng giữa các câu cùng video) cùng mục đích nhưng khác cách đo: so câu với câu trong cùng video, có đối chứng tráo dãy, đối chứng nhớ clip (14 %) và đối chứng danh tính người ký. Khi viết paper nên báo cáo cả ρdiv, ρfaith để so được với bài này. (Bài này mới đọc một phần, chưa đọc hết.)

**Cập nhật 27/12.** Đã tính bản theo khung hình của thước này (phụ lục G của họ) cho mọi hệ, xem docs/03 mục 3.8d. Hai khác biệt so với bài gốc: ta dùng toàn bộ validation và 8 câu khác cho mỗi clip (họ dùng 40 cặp trên test), và thêm hai cách nhìn riêng cho cánh tay và bàn tay. Vì vậy số của họ (0,86 trên PHOENIX, 0,76 trên CSL cho khuếch tán; người thật 0,74 và 0,59) chỉ để tham khảo. ρdiv và ρfaith cần train một autoencoder nhỏ cho mỗi bộ, chưa làm.

## 4.7 Mẫu làm điểm xuất phát, và từ không được ký (26/12, tìm thêm 5 lượt)

Đọc một phần bản HTML của mỗi bài; các dòng đánh dấu * chỉ dựa trên bản tóm tắt của công cụ đọc.

| | [OpenFlyV2](https://arxiv.org/abs/2610.39287) | [CSFM](https://arxiv.org/abs/2602.05951) | [CNP-Flow](https://arxiv.org/abs/2610.05349) | Ở đây |
|---|---|---|---|---|
| Bài toán | Bay theo lời dẫn | Câu → ảnh | Video, lập quỹ đạo robot | Câu → ký hiệu |
| Điểm xuất phát | Một trong 4 tâm cụm K-means, cộng nhiễu * | Phân bố chuẩn học được theo điều kiện | Phân bố chuẩn học được theo điều kiện | Mẫu của từng ký hiệu trong câu, cộng nhiễu |
| Mạng dự đoán phần sửa so với mẫu ở đầu ra | Không, chỉ xuất phát từ đó * | Không thấy nêu | Không thấy nêu | Có |
| Nhiều mẫu nối nhau theo thời gian | Không, một mẫu mỗi quỹ đạo * | Không | Không | Có |
| Cân mẫu theo độ tin cậy | Không thấy nêu | Không thấy nêu | Không thấy nêu | Có |
| Bỏ phần của chính clip đang học | Không thấy nêu * | – | – | Có |

TP-Flow (arXiv 2609.27780) cũng dùng mẫu theo nhiệm vụ nhưng **đã bị tác giả rút**, nên không dùng làm căn cứ.

**Từ trong câu mà người ký bỏ qua.** Vấn đề này đã được nêu ở bài toán *dịch* ký hiệu: [Reconsidering Sentence-Level SLT](https://arxiv.org/abs/2406.11049) ghi nhận 5 % clip không chứa nội dung của câu, và nhiều clip nữa thiếu một phần (đọc qua kết quả tìm, chưa đọc toàn văn).
Ở bài toán *sinh*, chưa thấy bài nào ước lượng từng từ có được ký hay không rồi dùng nó để dạy mạng.

**Phát biểu an toàn cho paper lúc này.** Không nói "lần đầu dùng mẫu làm điểm xuất phát" hay "lần đầu báo độ tin cậy cho mạng". Có thể nói: *ước lượng không cần gloss xem từng từ có được ký hay không, rồi dùng ước lượng đó vừa để dựng mẫu ký hiệu vừa để điều khiển mức bám dãy ký hiệu, tách riêng cho tay và thân.* Cần đọc toàn văn các bài gần nhất trước khi khẳng định.

## 4.8 Hai điều đã có người làm, không được nhận là mới (tra ngày 27/12)

- **DTW thưởng cho clip ngắn.** [SRVQ](https://arxiv.org/abs/2611.06781) (bảng 6, "Length sensitivity of DTW") cắt bớt phần cuối của chính đầu ra của họ: giữ 50 % thì DTW Body/Hand *giảm* từ 6,787/8,535 xuống 6,534/8,351 trên CSL và từ 5,330/6,920 xuống 4,852/6,274 trên PHOENIX, trong khi R@1 rơi từ 82 xuống 43 % và từ 70 xuống 16 %.
  [SeRV](https://arxiv.org/abs/2609.05742) nói rõ chi phí của giao thức SOKE cộng dồn, không chia theo độ dài đường. Phần của ta chỉ là: đo độ nhạy trên ba bộ, kéo các hệ có đầu ra về cùng độ dài, và luôn in tỉ lệ độ dài.
  [Direct Translation between Sign Languages](https://arxiv.org/abs/2605.20588) (bản 2, 9/2026, phụ lục A.4, bảng 11) đo trên chính ba bộ này: hạng tương quan giữa độ dài clip thật và DTW-PA-MPJPE cộng dồn là 0,935 (How2Sign), 0,863 (CSL-Daily), 0,928 (PHOENIX); chia cho độ dài clip thật thì còn −0,16, −0,20, −0,08. Họ viết rõ rằng chia cho độ dài thật chưa phải chuẩn hoá đúng theo đường, và không lưu độ dài đầu ra nên không tính được bản đúng. Bảng 3.8c của ta chính là bản đúng đó (chia cho số cặp khung trên đường). Bài đó cũng không báo tỉ lệ độ dài sinh/thật.
- **DTW làm loss.** Soft-DTW là của Cuturi và Blondel (2017); đã dùng để train sinh ngôn ngữ ký hiệu trong [Hybrid Autoregressive-Diffusion SLP](https://arxiv.org/abs/2507.09105). `protocol_loss` của ta chỉ khác ở chỗ là đúng sai số của bài toán (ba đường riêng, tìm chính xác, gradient theo Danskin) thay cho một loss ghép nhiều hạng. Gọi là lựa chọn để đơn giản hoá, không gọi là đóng góp mới.

## 4.9 Mạng viết dáng ký hiệu theo tên và độ chắc (27/12; các bài dưới đây mới chỉ đọc qua kết quả tìm, chưa đọc toàn văn)

| Bài | Giống | Khác với ở đây |
|---|---|---|
| [CGFM](https://arxiv.org/abs/2507.07192) (dự báo chuỗi thời gian, 2025) | Lấy đầu ra của một bộ dự báo phụ làm phân bố xuất phát; flow học phần dư | Một dự báo cho cả chuỗi; không có đơn vị ký hiệu, không có độ chắc |
| [CSFM](https://arxiv.org/abs/2602.05951), [CNP-Flow](https://arxiv.org/abs/2610.05349) | Phân bố xuất phát học được theo điều kiện | Phân bố chuẩn cho cả mẫu; không ghép theo thời gian từ nhiều đơn vị |
| [PrediFlow](https://arxiv.org/abs/2512.13903) (dự đoán chuyển động người) | Dự đoán thô rồi flow học phần sửa | Xuất phát từ nhiễu chuẩn; bản thô không gắn với từ |
| [Skeletons in Flow](https://arxiv.org/abs/2609.32231) | Phân bố xuất phát theo điều kiện, có mức nhiễu chỉnh được | Dự đoán chuyển động, không có ngôn ngữ |
| [Text2Sign Diffusion](https://arxiv.org/abs/2509.10845), [A2V-SLP](https://arxiv.org/abs/2602.11861) | Sinh ký hiệu không gloss, coi gióng thời gian là khó khăn chính | Không ước lượng từ nào thật sự được ký |

Ba lượt tìm hôm nay không thấy bài sinh ký hiệu nào vừa ước lượng từng từ có được ký hay không, vừa dùng nó làm điều kiện cho mạng sinh. Đây là kết quả tìm kiếm có giới hạn, **không phải bằng chứng là chưa ai làm**.

**Phát biểu dự kiến cho paper, nếu vòng 51 đạt:** *Mỗi từ của câu được viết thành một dáng ký hiệu theo tên và theo độ chắc là nó được ký; độ chắc được đo không cần gloss bằng một mạng gióng chưa thấy clip. Flow chỉ học phần câu này khác với dáng đó. Không có kho chuyển động, không truy hồi.*

## 4.10 Loss theo chuỗi xương, và cách chấm có mốc đối chứng (tra ngày 27/12, 02:40)

**Đã có người làm:**

| Bài | Nội dung liên quan | Hệ quả |
|---|---|---|
| [Auditing the Evaluation of SLP with Known-Content Controls](https://neurips.cc/virtual/2026/poster/175052) (Pelykh, Mercanoglu Sincan, Bowden; workshop NeurIPS 2026; mới đọc tóm tắt, bản đầy đủ trên OpenReview không mở được) | In điểm của mọi hệ cạnh điểm của các mốc biết trước nội dung (âm, theo mức, dương); chỉ ra hệ có thể được điểm tốt mà không mang nội dung | Việc đặt hàng "chuyển động trung bình" và "clip thật của câu khác" cạnh hệ của ta **không phải ý mới**; làm theo và trích dẫn |
| [BackTranslation2.0](https://arxiv.org/abs/2606.28673) (ECCV 2026) | Thước dựa trên ngôn ngữ học, kiểm với người chấm; dữ liệu ký hiệu Anh | Trích dẫn khi nói về giới hạn của DTW |
| [SignFML](https://arxiv.org/abs/2612.11238) (BMVC 2026) | Không gloss, flow matching trong latent, U-Net hai tỉ lệ, chỉ PHOENIX với khung xương 178 điểm; thước "Total Distance" (quãng đường cổ tay so với thật) để bắt lỗi "lazy motion"; CFG 6,0 nâng BLEU dịch ngược | Khác bài toán chấm (không có SMPL-X, không DTW-JPE) nên không so số được. Biên độ và tốc độ mà ta in là cùng ý với Total Distance; trích dẫn |
| [Geometry-Aware Losses](https://arxiv.org/abs/2509.23011) (2025) | Loss theo khớp cha: tăng trọng số ngón tay, ràng buộc độ dài và hướng xương | Đo bộ phận trong hệ của bộ phận mang nó là ý đã có trong ước lượng tư thế và cả SLP |
| [SignFLIP](https://arxiv.org/abs/2609.35225) (2026) | Loss bàn tay tính từ cổ tay, để ngón tay không bị trung bình hoá | Đúng dạng mà ta vừa thấy **bị lách bằng cách gập ngón** khi hướng lòng bàn tay không chắc |

**Chưa thấy bài nào nêu** (tìm có giới hạn, không phải bằng chứng là chưa ai làm): sai số bàn tay tính từ cổ tay thưởng cho ngón gập khi hướng lòng bàn tay không chắc; và một loss DTW mà đơn vị của từng phần là khoảng cách giữa hai câu khác nhau, có trừ sai số tới clip của câu khác.

**Phát biểu dự kiến, nếu vòng 48c đạt:** *Tối ưu thẳng thước DTW-JPE cho điểm tốt nhất nhưng bằng hai mẹo: động tác nhỏ lại và ngón tay gập lại. Chúng tôi đo mỗi bộ phận từ bộ phận mang nó, tính bằng đơn vị "một câu khác", và trừ đi phần gần với câu khác; một hệ số thay cho khoảng 25.*

## 4.11 Động tác co nhỏ, và so các hệ ở cùng biên độ (tra ngày 27/12, 03:32; mới đọc qua kết quả tìm)

| Bài | Nội dung liên quan | Hệ quả |
|---|---|---|
| [Saunders và cộng sự, 2021](https://arxiv.org/abs/2103.06982) | Nêu rõ hiện tượng: học hồi quy thì ra trung bình của nhiều dáng đúng, động tác nhạt đi. Chữa bằng mạng phân biệt và mạng mật độ trộn | Hiện tượng "co về trung bình" **không phải phát hiện của ta**; trích dẫn |
| [Disentangle and Regularize](https://arxiv.org/abs/2504.06610) (2025) | Tách latent theo bộ phận và chuẩn hoá theo kênh, cũng để giảm co về trung bình | Bài gần nhất về tách bộ phận; ta tách ở mạng flow, không ở codec |
| [Blau và Michaeli, 2018](https://arxiv.org/abs/1711.06077) | Độ méo và độ tự nhiên đánh đổi nhau với mọi thước độ méo | Khung để đọc bảng: DTW-JPE là độ méo; biên độ và nội dung là độ tự nhiên |

Hai lượt tìm không thấy bài sinh ký hiệu nào dùng số hạng giữ độ trải của chuyển động cùng loss DTW, hay so các hệ sau khi đưa về cùng biên độ và cùng độ dài. Tìm có giới hạn, không phải bằng chứng là chưa ai làm.

## 4.12 Cỡ động tác theo thang thời gian, và dáng ký hiệu theo ngữ cảnh (tra ngày 27/12, 06:19 và 07:25; mới đọc tóm tắt, trừ GARD đã đọc các đoạn liên quan)

| Nguồn | Nói gì | Khác ở đây |
|---|---|---|
| [Toda và Tokuda, Interspeech 2005](https://www.isca-archive.org/interspeech_2005/toda05b_interspeech.html) | Giọng tổng hợp bằng HMM bị làm mượt quá; thêm một số hạng phạt khi phương sai của đường tham số nhỏ hơn thật ("global variance") | Số hạng cỡ trên cả clip (`--size 1`) là cùng ý, cho chuyển động ký hiệu và cho từng bộ phận |
| [Takamichi và cs., Interspeech 2015](https://www.isca-archive.org/interspeech_2015/takamichi15_interspeech.pdf) | Phương sai toàn cục chưa đủ; ràng buộc "modulation spectrum", tức độ mạnh của dao động ở từng nhịp, ngay trong lúc học | `--size-lags`: quãng đường đi được trong 4, 8, 16, 32 khung. Loss DTW lo *đi đâu*, số hạng này chỉ lo *đi bao xa* ở từng nhịp |
| [Free-T2M, arXiv 2501.18232](https://arxiv.org/abs/2501.18232), [Frequency-Aware T2M, arXiv 2611.35805](https://arxiv.org/abs/2611.35805) | Phạt sai lệch của các thành phần tần số thấp (DCT) giữa chuyển động sinh và thật | Họ so từng thành phần kể cả pha, nên khi không chắc vẫn thưởng cho cử động nhỏ; ở đây chỉ so độ lớn |
| [GARD, arXiv 2606.21234](https://arxiv.org/abs/2606.21234) | Sinh từng gloss, điều kiện là gloss trước và chuyển động trước; WER PHOENIX 76,2 → 73,9 nhờ gloss trước (Bảng 2 của họ) | Cần gloss. Ở đây dáng theo hai hàng xóm giúp người viết dáng nhưng không giúp cả mạng (vòng 58), nên không dùng |

Không được nhận là mới: ý "giữ phương sai" và "theo thang thời gian" có từ tổng hợp tiếng nói. Có thể nói: chưa tìm thấy bài nào dùng nó cho sinh ngôn ngữ ký hiệu, nơi thước đo DTW thưởng cho động tác co lại (3.8h); câu này cần tìm thêm trước khi viết vào bài.

## 4.13 Mạng phê bình và đường cân bằng sai số – giống người (tra ngày 27/12, 08:00 và 11:10)

**Đã có người làm, phải trích dẫn:**

| Nguồn | Nói gì | Quan hệ với ta |
|---|---|---|
| [Blau và Michaeli, 2018](https://arxiv.org/abs/1711.06077) | Với mọi thước sai số, giảm sai số tới mức nào đó thì bắt buộc xa phân bố thật | Khung lý thuyết. DTW-JPE là "sai số" |
| [Freirich và cộng sự, 2021](https://arxiv.org/abs/2107.02555) | Với sai số bình phương, các điểm tối ưu nằm trên đoạn thẳng từ trung bình có điều kiện tới bản vận chuyển của nó; giá tăng theo bình phương phần đã đi | Đo được trên CSL: trộn một nửa tốn 0,26 phần giá, lý thuyết 0,25 |
| [Posterior-Mean Rectified Flow](https://arxiv.org/abs/2410.00418) | Dự đoán trung bình trước, rồi một flow **chỉ nhìn trạng thái của chính nó** đưa về phân bố thật | *(Sửa 27/12, 15:35)* Bản trước viết "đúng dạng pha 1 của `form1`" là **sai**: flow đó được nhìn bản phác và câu, nên là lấy mẫu. Chỉ bước vận chuyển ở mục 4.14 mới đúng dạng này |
| [PeriodWave-Turbo](https://arxiv.org/abs/2408.08019), [Flow2GAN](https://arxiv.org/abs/2512.23278) | Tinh chỉnh một mạng flow đã học bằng loss đối kháng, ít bước, cho tiếng nói | Gần nhất về kỹ thuật; ta dùng cho chuyển động ký hiệu, cạnh loss DTW |
| [R3GAN](https://arxiv.org/abs/2501.05441) | Loss tương đối theo cặp với phạt gradient hai phía | Loss của mạng phê bình |
| [VQGAN](https://arxiv.org/abs/2012.09841), công thức 7 | Trọng số của loss đối kháng = tỉ số giữa gradient của loss tái tạo và của loss đối kháng ở lớp cuối bộ giải mã | Lực của mạng phê bình của ta cũng tính theo gradient của sai số, đo ở latent. **Không mới** |
| [ESRGAN](https://arxiv.org/abs/1809.00219), mục 3.4 | Trộn trọng số của mạng học theo sai số với mạng tinh chỉnh bằng GAN từ nó: "continuously balance perceptual quality and fidelity without re-training the model" | Đúng là "núm chỉnh" của ta (`soup.py`). **Không mới** |
| [Saunders và cộng sự, 2020](https://arxiv.org/abs/2008.12405), [2021](https://arxiv.org/abs/2103.06982) | Sinh ký hiệu với mạng phân biệt **có điều kiện là câu** để chống động tác nhạt | "Dùng mạng phân biệt cho SLP" **không mới**. Khác: của ta không được biết câu, nên không thể thưởng hay phạt nội dung, và lực của nó tính theo lực của sai số |
| [EMDM](https://arxiv.org/abs/2312.02256), [MotionPCM](https://arxiv.org/abs/2501.19083), [MoLA](https://arxiv.org/abs/2406.01867) | Loss đối kháng trong sinh chuyển động từ văn bản | Mục đích là ít bước hoặc latent tốt hơn |
| [A2V-SLP](https://arxiv.org/abs/2602.11861) (2/2026) | Chống dáng trung bình bằng cách dự đoán cả trung bình lẫn phương sai của latent từng bộ phận rồi lấy mẫu | Không đo khoảng cách tới chuyển động thật, không nói tới cái giá ở DTW |
| [Known-Content Controls](https://neurips.cc/virtual/2026/175052) (workshop NeurIPS 2026) | In điểm của các mốc biết trước nội dung cạnh điểm của hệ | Các hàng "tư thế đứng im", "người ký thứ hai", "clip train thật" trong bảng của ta theo tinh thần này |

**Có thể nhận, nếu số trên PHOENIX và How2Sign giữ được** (tìm có giới hạn, không phải bằng chứng là chưa ai làm):

1. Đo đường cân bằng sai số – giống người cho sinh ký hiệu trên ba bộ, bằng hai thước (một thước không dùng mạng), và chỉ ra phần lớn khoảng cách nằm *trong* từng ký hiệu, không ở chọn sai ký hiệu.
2. Cho thấy nửa đầu của đường đó gần như miễn phí, và nội dung không giảm khi đi dọc nó.
3. Một pha cuối với hai số hạng, "đúng" và "giống người", trong đó phần thứ hai không được biết câu.

**Không được nói:** "lần đầu dùng loss đối kháng cho SLP", "nội dung tăng nhờ phê bình" (SiCLIP không xác nhận), "giống người nhất" (theo FGD thì SignNMFlow gần hơn).

## 4.14 Flow chỉ vận chuyển, không lấy mẫu (tra ngày 27/12, 15:00–15:35 và 17:50; chín lượt tìm, bốn bài đọc bản HTML)

**Ý.** Mạng thứ nhất học theo sai số nên cho ra *trung bình* của mọi chuyển động mà câu có thể có: đúng ký hiệu nhưng nhỏ và mượt. Flow thứ hai không được biết câu, dãy ký hiệu hay bản ước lượng; nó chỉ thấy trạng thái của chính nó, nên chỉ học được đường ngắn từ phân bố các bản ước lượng tới phân bố chuyển động thật.

| Nguồn | Tầng thứ hai được nhìn gì | Quan hệ với ta |
|---|---|---|
| [PMRF](https://arxiv.org/abs/2410.00418) (khôi phục ảnh) | Chỉ `Z_t` và `t`; điểm đầu = trung bình + nhiễu 0,025–0,1 | **Nguồn của kỹ thuật, phải trích dẫn.** Bài có đối chứng "flow được nhìn bản trung bình" và chứng minh nó "precisely the same MSE as sampling from the posterior" (mục 2.2). Đối chứng `told` của ta là cùng phép thử, đo thêm thứ ảnh không có: số ký hiệu còn đọc được |
| [PrediFlow](https://arxiv.org/abs/2512.13903) (đoán chuyển động tiếp theo) | Chuyển động đã thấy **và** bản đoán đầu; đi từ nhiễu thuần, sinh phần còn thiếu | Cấu trúc gần nhất trong bài toán chuyển động, nhưng là lấy mẫu có điều kiện |
| [FactorizedHMR](https://arxiv.org/abs/2605.14854) (dựng người từ video) | Mỏ neo thân + ảnh, máy quay | Tách theo *bộ phận* (thân hồi quy, còn lại sinh), không theo tần số |
| [SignSparK](https://arxiv.org/abs/2603.10446) (ký hiệu) | Câu + khung hình chính | Chống co về trung bình bằng khung hình chính cho trước |
| [Motion Calibration / DMC](https://arxiv.org/abs/2602.18199) (2/2026, chuyển động từ câu; đọc bản HTML, thiếu phần bảng) | Chuyển động cần sửa **và câu văn** | Mạng sửa sau cho các hệ có sẵn, học trên clip thật bị làm hỏng *nhân tạo* (dời dọc, làm mượt Gauss) chứ không trên đầu ra của mạng ước lượng; có câu làm điều kiện; mục tiêu là chân không trượt, không xuyên sàn. Không nói tới vận chuyển hay đường sai số – giống người |
| [ProbTalk](https://arxiv.org/abs/2404.00368) (cử chỉ theo tiếng nói; đọc qua kết quả tìm) | Bản đoán đầu | Tầng hai làm rõ phần tần số cao, có điều kiện |
| Postnet bằng flow trong tiếng nói, ví dụ [LTA-L2S](https://arxiv.org/abs/2509.25670), [TechSinger](https://arxiv.org/abs/2502.12572) (đọc qua kết quả tìm) | Phổ thô của tầng trước | Có điều kiện là bản thô, đúng trường hợp mà đối chứng của ta cho thấy làm mất nội dung |
| Siêu phân giải tách tần số, ví dụ [FiDeSR](https://arxiv.org/abs/2603.02692) (đọc qua kết quả tìm) | – | "Tần số thấp giữ đúng, tần số cao cho giống thật" **đã có** ở ảnh |

**Đã có, không nhận là mới:** ước lượng rồi vận chuyển (PMRF); trộn tần số thấp của bản này với tần số cao của bản kia (ảnh).

**Có thể nhận** (chín lượt tìm không thấy bài nào làm bước hai *không điều kiện* cho chuyển động người hay ký hiệu; chưa phải bằng chứng là chưa ai làm):

1. Chỉ ra bằng đối chứng rằng *flow có điều kiện làm mất ký hiệu*: cùng dữ liệu, cùng điểm đầu, cùng mạng, chỉ thêm quyền nhìn bản ước lượng thì nội dung 37,5 → 22,2 % (PHOENIX). Các hệ sinh ký hiệu bằng flow đang làm đúng việc này.
2. Tách theo *thứ mà câu không nói*: phần chậm của thân và tay là dáng riêng của người ký (đo được: biết người ký thì Body giảm 0,45) nên giữ ở trung bình; phần nhanh và hình bàn tay thì vận chuyển. Một con số (Hz) đi dọc cả đường sai số – giống người, không phải học lại.
3. Đường đó nằm dưới MaDiS và SignNMFlow ở cả hai trục cùng lúc, trên PHOENIX và CSL.

**Không được nói:** "lần đầu vận chuyển bản trung bình", "tối ưu" (chỉ đúng với sai số bình phương và khi flow tìm được đường vận chuyển tối ưu; thước của ta là DTW).
