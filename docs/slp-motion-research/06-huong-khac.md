# 6 · Hai đề xuất khác cho hai nguyên nhân lỗi khác nhau

[Đọc từ đầu](README.md) · [Đề xuất A](05-de-xuat-chinh.md) · [Thứ tự thực nghiệm](07-ke-hoach-thuc-nghiem.md)

Không ghép cả ba thành một mô hình ngay từ đầu. **B** đáng làm khi một thay đổi nhỏ ở tay làm người xem đọc sang từ khác hoặc codec làm mất chi tiết dù tổ hợp đúng. **C** đáng làm khi động tác tay và biểu cảm riêng đều thấy được nhưng người xem hiểu sai quan hệ giữa các phần của câu. Hai hướng này cần bằng chứng ngôn ngữ tốt hơn hướng A.

## 6.1 B · Giữ đối lập ngôn ngữ qua nén và sinh

**Câu hỏi.** Cùng một mức sai số hình học, có thể giảm lỗi làm người xem đổi nghĩa mà vẫn chấp nhận biến thể hợp lệ giữa người ký không? Trọng tâm là phát hiện **đổi quyết định về nghĩa** ở từng tầng. Tăng trọng số đồng loạt cho mọi ngón tay sẽ phạt cả thay đổi vô hại.

### Những mảnh đã có

- [ZeroSpeech, ABX](https://zerospeech.com/tasks/task_1/metrics/) so hai lớp âm qua mẫu thứ ba, có phiên bản khác người nói. [Phonological Perception](https://arxiv.org/abs/2606.28667v1), §3–4, đã dùng cặp tối thiểu ASL, kiểm biến thể khi chuyển từ ASL Citizen sang Sem-Lex. [Sem-Lex](https://arxiv.org/abs/2310.00196v1) và [nghiên cứu đa nhiệm âm vị](https://arxiv.org/abs/2310.00195v1) cung cấp bài toán nhận dạng thuộc tính. Không thể nhận việc dùng cặp tối thiểu hay ABX là mới.
- [M3T, §3.4](https://arxiv.org/abs/2603.23617v2) thử đặc trưng trước lượng tử. [SeRV, §6](https://arxiv.org/abs/2609.05742v2) nêu giới hạn không giám sát trực tiếp hình tay và hướng. [LaCRoS](https://arxiv.org/abs/2612.15280v1) đo cả tái tạo lẫn sinh và đã thử thay tay/cổ tay giữa các hệ. [SIGNTOK](https://arxiv.org/abs/2611.23944v2) dùng câu lặp của nhiều người và hỗ trợ nhiều mẫu dương.
- [MinPair](https://arxiv.org/abs/2611.32549v2) đã dùng thay đổi mô tả một thuộc tính có đo trên motion và so lỗi denoiser ở cùng nhiễu. [SignDPO](https://arxiv.org/abs/2604.18034v1) dùng nhiễu cấu trúc và lựa chọn vùng quan trọng cho chiều dịch ký hiệu→text. [MaDiS](https://arxiv.org/abs/2601.19577v2) và [SEEL](https://arxiv.org/abs/2611.33588v1) đã đi từ token về motion khi học. [SignFML](https://arxiv.org/abs/2612.11238v1) đưa đặc trưng dịch ngược vào loss.
- [wSignGen](https://aclanthology.org/2024.findings-emnlp.584.pdf), [bài điều kiện hóa âm vị](https://arxiv.org/abs/2603.17388v2) và [HandMDM](https://openaccess.thecvf.com/content/CVPR2026/papers/Bensabath_Text-Driven_3D_Hand_Motion_Generation_from_Sign_Language_Data_CVPR_2026_paper.pdf) xử lý từ đơn hoặc mô tả tay trực tiếp. ASL-LEX mô tả dạng từ điển, không đảm bảo đúng biến thể trong một câu. [ASL-MTP](https://arxiv.org/abs/2604.27232v4) có cặp bản dịch viết của một clip, khác với hai clip đối lập.

**Phần muốn kiểm chứng** là ràng buộc lựa chọn mã theo khoảng cách tới ranh giới giữa hai cách hiểu đã xác nhận, cho phép nhiều biến thể cùng nghĩa, đồng thời đo nơi ranh giới này bị vượt qua trên đường từ video tới sinh tự do. Cần so với REG, tăng trọng số ngón, học tương phản text và loss nhận dạng có cùng nhãn.

### B0. Tạo tập đối chiếu đáng tin

1. Làm **một ngôn ngữ** trước. Với ASL có thể thử nhóm hình tay, vị trí và chuyển động trên ký hiệu đơn, sau đó xác nhận trên đoạn chứa từ trong câu. [Yin và cộng sự](https://arxiv.org/abs/2606.28667v1) nêu 259 cặp được chọn trên ASL Citizen, 178 cặp sau đối chiếu Sem-Lex. [README của họ](https://github.com/kayoyin/sign-phonology#datasets) còn ghi liên kết CSV cặp tuyển chọn đang chờ bổ sung ở lần kiểm tra. Không coi danh sách ấy đã sẵn sàng. Dự phòng lọc ứng viên theo [ASL-LEX](https://asl-lex.org/instructions.html) và để người ký kiểm lại từng video. Với CSL, [NMFs-CSL](https://ustc-slr.github.io/datasets/2020_nmfs_csl/) dùng cho nhánh ngoài tay, không thay thế nhãn ASL.
2. Với mỗi đối lập $A/B$, thu mẫu chuẩn $a,b$ từ cùng một người nếu có, mẫu $x_A,x_B$ từ người khác. Giữ phương ngữ và nghĩa từ phù hợp, không ghép chỉ vì trùng gloss. Tạo tập dương gồm nhiều cách thực hiện được chấp nhận của **cùng biến thể mục tiêu**, cặp âm chỉ khác thuộc tính quan tâm, cặp khó phân xử và nhóm không phải cặp tối thiểu. Không dùng “không có nhãn” làm âm. Hai người ký đánh dấu độc lập, ghi bất đồng, phân xử hoặc giữ nhãn không chắc.
3. Chia theo người, nguồn video và họ cặp trước khi học đầu dò. Nếu cần chia theo lớp chưa thấy, dùng đặc trưng thuộc tính thay vì đầu phân loại đóng theo ID từ. Tách rõ phép thử cùng từ khác người, tổ hợp thuộc tính mới và từ hoàn toàn mới.
4. Chọn các cửa sổ trong train có bằng chứng thị giác đúng từ, dùng bộ căn đã học riêng và duyệt mẫu. Đánh dấu dấu hiệu có thể biểu đạt bằng kênh khác. Dùng gloss chỉ khi có, ghi là giám sát phụ. Với test câu, dùng người xác định mốc **sau** sinh. Không cắt ra một đoạn đẹp nhất bằng tra đáp án.
5. Không lấy toàn bộ cặp hiếm làm train. Một pilot đề xuất 30–50 họ cặp, mỗi phía có ít nhất hai hiện thực độc lập nếu sẵn. Nếu không đạt, chỉ làm đo mô tả và ghi rõ thiếu độ phủ. Chưa có cỡ mẫu đủ lực thống kê cho xác nhận đến khi đo phương sai.

### B1. Tìm tầng làm đổi nghĩa

Đo từ cùng clip qua các tầng sau. Đầu dò từng không gian phải được khống chế năng lực, chia theo người, kiểm thêm điểm từ **cùng** đầu dò đọc tín hiệu đã giải mã khi có thể.

| Tầng | Đầu vào thực sự | Cách diễn giải khi hỏng |
|---|---|---|
| Video → pose fit | Video và avatar dựng từ fit chuẩn | Người xem mất đối lập ngay ở đây thì ưu tiên bắt dáng, góc nhìn hoặc nhãn. Kiểm tra [KeepSign](https://arxiv.org/abs/2612.17011v1), [MV-Sign](https://arxiv.org/abs/2611.07811v1), [SGNify](https://arxiv.org/abs/2304.10482v1). |
| Trước → sau lượng tử | Hidden, vector codebook được chọn, tổng sau từng mức | Không dùng giá trị số ID làm khoảng cách. Nếu hidden đã hỏng, tăng codebook có thể vô ích. |
| Giải mã | Cùng decoder và cùng góc nhìn từ mã thật | Phân biệt đọc được từ mã với đọc được từ chuyển động. So khôi phục sau khi bỏ một kênh hoặc đổi bitrate. |
| Sinh có ngữ cảnh đúng → tự do | Vị trí che được dự đoán và câu sinh từ text | Tách thiếu thông tin trong nguồn khỏi chọn sai token khi đã có thông tin. Ở câu mới đo cả bỏ từ, thay từ, lặp từ. |

Với $a,x$ cùng lớp và $b$ khác lớp, định nghĩa lỗi $e=\mathbf1[d(a,x)>d(b,x)]+\tfrac12\mathbf1[d(a,x)=d(b,x)]$. Đảo A/B rồi trung bình hai hướng, macro theo họ cặp. $d$ có thể là khoảng cách đặc trưng căn theo cùng một trục thời gian, hoặc chi phí hình học theo thuộc tính đã khóa. Không dùng DTW tự do để chấm khác số lần lặp. Báo thêm chuyển **đúng→sai** và **sai→đúng** trên cùng mẫu, chênh lệch người ký, và khoảng tin cậy theo cụm. Probe trước lượng tử dễ hơn không tự chứng minh lượng tử làm hỏng vì các không gian có thước đo khác nhau. Đối chứng bỏ lượng tử qua cùng decoder, kiểm tra lệch phân bố và lặp lại bằng người xem trên cùng renderer.

### B2. Học chi phí nhầm nghĩa khi thay mã

Gọi $\mathcal P$ là các ví dụ hợp lệ và $\mathcal N$ là các ví dụ diễn đạt nghĩa đối lập trong ngữ cảnh tương thích. Trích đặc trưng $\phi_j$ tại vùng và pha của thuộc tính $j$. Với vị trí dùng tọa độ trong hệ thân, với hình tay dùng góc tương đối hoặc điểm cục bộ, với lặp dùng số và thứ tự đỉnh, với mouthing dùng đặc trưng đọc môi được kiểm trên đúng ngôn ngữ. Chuẩn hóa sai số theo độ phân tán giữa các bản đúng trong train, có cận dưới để tránh chia cho gần 0. Đóng băng $\phi$ hoặc dùng đặc trưng giải tích, tuyệt đối không dùng evaluator cuối.

Ở một vị trí huấn luyện, thay ứng viên $k$ vào cùng ngữ cảnh và giải mã **mã cứng** ra đoạn $x_k$. Cố định ngân sách ứng viên và cửa sổ như REG của SEEL cho đối chứng đầu, sau đó thử cửa sổ phủ toàn bộ sự kiện. Với mỗi thuộc tính đủ tin cậy, tính $d_+(k)$ và $d_-(k)$ là trung bình khoảng cách tới $r$ láng giềng gần nhất trong hai tập mẫu cân bằng, bỏ mẫu đích và cùng bản quay. Chọn $r$ cố định theo số mẫu tối thiểu. Không so một tập có hàng trăm mẫu với một tập chỉ có một mẫu.

$$
E(k)=\alpha d_{\rm geom}(x_k,x_{\rm ref})
+\lambda\sum_j w_j\,[m_j+d_{+,j}(k)-d_{-,j}(k)]_+.
$$

- $w_j$ gộp độ tin cậy của mốc, nhãn và tín hiệu quan sát, cố định theo ví dụ và thuộc tính, không phụ thuộc vào ứng viên để tránh thưởng cho động tác tự che. Nếu hai phía đều xa mọi mẫu thật, nằm ngoài miền hoặc không xác nhận được đối lập, tắt hạng đó cho cả tập ứng viên và ghi lại tỷ lệ. Áp dụng kiểm tra khả thi vật lý riêng để tránh tư thế phi lý lọt qua.
- Chọn $m_j$ từ phân bố khoảng cách giữa biến thể hợp lệ và cặp âm trên train hay tập hiệu chỉnh. Hạng hinge hết phạt khi đã cách ranh giới đủ xa. Không có động lực đẩy một ngón ra thật xa chỉ để “tăng khác biệt”. Khi có nhiều cách ký dùng vùng khác nhau, chia theo kiểu hiện thực và chỉ so trong họ tương thích. Chưa có ánh xạ thì để unknown.
- Chuyển $E$ thành nhãn mềm $q(k)\propto\exp(-E(k)/\tau)$ trên danh sách đã khóa. Dừng gradient qua điểm. Tối ưu CE với $q$ cộng CE nền trên toàn vocab. Giữ cùng biên lọc hình học và đề xuất ứng viên như SEEL ở bản so trực tiếp. Ghi tỷ lệ bộ lọc loại ứng viên đúng nghĩa. Không đổi GET đồng thời. Huấn luyện có thể dùng cặp nhãn, nhưng khi suy luận chỉ cần text.
- Nếu B1 xác định thông tin đã mất trước LM, chuyển hạng hinge về **sau decoder của tokenizer** và học cùng loss tái tạo ở bitrate cố định. Dùng ST của VQ thông thường trong bước codec và kiểm phân bố ID sau huấn luyện, thử latent liên tục hoặc FSQ làm đối chứng. Nếu lớp trước lượng tử ổn mà lớp sau không ổn, so lượng tử ưu tiên giữ đối lập với tăng số mức có cùng số bit thật. Không mong mô hình sinh chữa lỗi mà decoder không thể biểu đạt.

**Ví dụ số giả định.** Hai mã có cùng lỗi chuẩn hóa hình học 0,2. Với $m=0{,}3$, mã X có $(d_+,d_-)=(0{,}15,0{,}80)$, mã Y có $(0{,}40,0{,}25)$. Hạng phạt lần lượt 0 và 0,45. Nếu Y chỉ là một biến thể đúng ngoài từ điển, phạt Y là sai. Do đó phép thử quyết định cần thêm cặp **đổi phong cách nhưng giữ nghĩa** và người ký mới, không chỉ mẫu đối lập.

### B3. Cách bác bỏ

Đối chiếu lần lượt loss khớp thuần, tăng trọng số vùng, phân loại thuộc tính đơn, REG, REG cộng dương đa mẫu không âm, phiên bản đủ, và hoán đổi nhãn âm trong cùng nhóm khoảng cách. Với cùng độ lớn nhiễu và cùng vùng, đo tỷ lệ bộ chấm chọn đúng trong cặp đổi nghĩa so với giữ nghĩa, độ nhạy theo người ký, lỗi ABX sau giải mã và hiểu mù cả câu. Nếu chỉ tăng accuracy của chính teacher, hoặc tăng phân biệt nhờ phóng đại cử động và khiến bản đúng tự nhiên bị bác nhiều hơn, dừng. Nếu cải thiện chỉ ở từ đơn thì báo giới hạn đó. Không công bố như cải thiện text→câu.

## 6.2 C · Dự đoán phạm vi ngữ pháp của dấu hiệu ngoài tay

**Câu hỏi.** Nếu hai mệnh đề đều có các ký hiệu tay hợp lệ, người xem có hiểu đúng mệnh đề nào là câu hỏi hay điều kiện không? Một vector ghi “có nhướn mày” không giải quyết được câu hỏi này. Cần dự đoán dấu hiệu thuộc cụm nào và được thực hiện từ khi nào tới khi nào. Một sắc thái tình cảm có thể cùng xuất hiện với dấu hiệu ngữ pháp, nên không gán thẳng một action unit (AU) thành một nghĩa.

### C0. Phân biệt phần đã biết và phần muốn thử

- [Schnepp và cộng sự](https://www.scitepress.org/Papers/2013/42170/42170.pdf), Bảng 1, đã tổ chức nhiều track có thể chồng lấn với mốc và đường cường độ, kể cả khi tín hiệu cùng tác động lên lông mày. [Kacorri và Huenerfauth](https://aclanthology.org/P16-1196.pdf) học quỹ đạo mặt và đầu bằng Continuous Profile Models và căn vào cụm tay thuộc miền cú pháp đã biết. [Công trình về DTW cho mặt](https://aclanthology.org/W15-5106.pdf) và [luận án của Kacorri](https://terpconnect.umd.edu/~hernisa/pub/2016-cuny-kacorri.pdf) còn nghiên cứu phương pháp đánh giá. Animation có nhiều track, đồng bộ thời gian và kiểm tra người dùng đều có lịch sử lâu dài.
- [Vahdani và cộng sự](https://arxiv.org/abs/2005.00253v1) kiểm tra lỗi thời điểm giữa các thành tố ngữ pháp và kênh mặt, đầu, tay ở chiều nhận dạng. [ASL-MTP](https://arxiv.org/abs/2604.27232v4) mô tả việc dùng chú thích theo thời gian của ASLLRP để tạo cặp bản dịch tiếng Anh. [Zhang và cộng sự](https://arxiv.org/abs/2502.05661v1) đã dùng LLM suy dấu hiệu ngoài tay và kiểm tra người dùng. Do đó ngay cả “dự đoán NMM từ câu” cũng không đủ mới.
- [Mô hình KSL có điều kiện ngoài tay](https://www.mdpi.com/1424-8220/26/13/4245) gom bốn nhóm metadata dạng nhiều nhãn. [SignFAU](https://www.mdpi.com/2076-3417/16/21/10979) đưa cường độ 18 AU vào biểu diễn. Dùng chung bộ dịch chỉ thấy landmark, mức tăng BLEU-4 8,37 → 8,85 chưa rõ về thống kê theo bài. [SIGNER](https://arxiv.org/abs/2506.07460v2) có chuỗi gloss và trường độ ước lượng, điều kiện hóa cục bộ theo thời gian. [BLANC](https://arxiv.org/abs/2610.24109v1) học lịch khối theo thay đổi động học. Các yếu tố này là đối chứng mạnh hơn bản bỏ mặt.
- [Nghiên cứu thay đổi tốc độ trong ASL](https://pmc.ncbi.nlm.nih.gov/articles/PMC2837852/) và [cấu trúc đồng thời](https://pmc.ncbi.nlm.nih.gov/articles/PMC9815181/) cho lý do kiểm tra nhiều kênh. Không đặt quy tắc chung cho ASL, CSL, DGS. Độ tin cậy đo lông mày phải kiểm riêng, xem [thử nghiệm MediaPipe/OpenFace](https://arxiv.org/abs/2403.10367v2).

**Giả thuyết còn lại.** Khi giữ nguyên tín hiệu tay, kiểu, tổng thời lượng và cường độ biểu cảm, dự đoán một **tập khoảng thời gian hợp lệ gắn với cụm đích** sẽ giảm lỗi gán nghĩa sang cụm bên cạnh, so với điều kiện toàn câu, profile căn cứng, hoặc chỉ dùng duration. Đòi hỏi kiểm tra bằng diễn giải của người ký trong ca mà ngữ pháp thực sự phân biệt được. Không mặc định mọi câu hỏi chỉ có một tín hiệu mặt hợp lệ.

### C1. Kiểm tra điều kiện cần bằng can thiệp trên chuyển động thật

1. Chọn ASL trước, có cố vấn dùng ASL. Từ tư liệu được cấp phép hoặc thu mới có đồng thuận, chọn các câu gồm ít nhất hai cụm đủ độc lập. Đánh dấu liệu người ký có thể chuyển phạm vi hỏi hoặc điều kiện giữa hai cụm mà vẫn giữ được chuỗi tay hợp lệ. Hai cố vấn làm riêng. Loại ca buộc phải đổi tay ra khỏi phép cô lập, nhưng ghi tỷ lệ và giữ trong đánh giá câu đầy đủ.
2. Gán nhãn từng sự kiện gồm chức năng, kênh, cụm đích, khoảng chấp nhận cho onset/offset, apex nếu xác định được, có thể vắng, cường độ và chất lượng quan sát. Phân biệt mouthing từ vựng, cử động miệng không vay lời nói, mắt, mày, đầu và biểu cảm tình cảm. Cho nhãn không xác định. Không lấy thiếu đo vì tay che mặt làm nhãn “không diễn đạt”.
3. Dựng bốn bản từ cùng một chuỗi. Bản đúng, bản bỏ dấu, bản dịch sang cụm sai có độ dài tương thích, và bản dịch nhỏ vẫn trong biên được chấp nhận. Giữ hình thể và camera cố định. Với thao tác dời, giữ tích phân cường độ và thời lượng, kiểm jerk tại điểm nối, dùng chuyển biên tương đương cho bản đúng. Không để người xem đoán bằng vết ghép.
4. Đặt câu hỏi về nghĩa cụ thể **trước** khi hỏi tự nhiên. Nếu người ký không phân biệt bản đúng với bản sai phạm vi ở video chuẩn do hiện tượng không tạo khác biệt, loại hiện tượng đó. Nếu phân biệt được ở video gốc nhưng không ở bản dựng, sửa biểu diễn/renderer trước khi huấn luyện mô hình sinh. Đây là điểm dừng tiết kiệm nhất của C.

### C2. Mô hình hóa từ câu tới khoảng thời gian

**Đầu vào và điểm neo.** Encoder nhận text và ngôn ngữ. Một bộ sinh tay đã khóa dự đoán $T$ khung, các trạng thái và $J$ đoạn đích. Bản có gloss dự đoán dùng duration theo [SIGNER](https://arxiv.org/abs/2506.07460v2). Bản không gloss dùng tín hiệu đoạn từ mô hình tay hoặc ranh giới động học như [BLANC](https://arxiv.org/abs/2610.24109v1). Một đoạn động học không mặc nhiên là một cụm cú pháp. Học thêm đầu dự đoán ranh giới cụm từ dữ liệu gán nhãn. Không ràng buộc thứ tự từ tiếng Anh bằng thứ tự tay. Đối chứng cấp mốc đúng chỉ là oracle.

**Đầu sự kiện.** Dùng một tập query theo kênh, mỗi query chọn một chức năng hoặc vắng, đoạn bắt đầu $i$, đoạn kết thúc $j\ge i$, độ dịch hai biên, cường độ và tham số đường cong. Đặt phân bố phân loại trên các khoảng hợp lệ $[s,e]$ thuộc lưới khung có giới hạn độ dài theo train. Để giảm chi phí, chọn các đoạn $i,j$ trước rồi học offset quanh biên theo mili giây. Phải cho phép bắt đầu sớm và kết thúc muộn. Không ép các kênh dùng chung ranh giới. Giới hạn $0\le s\le e<T$. Nhiều query có thể chồng nhau. Ghép một-một các query và sự kiện có nhãn theo kênh, chức năng và độ phủ thời gian.

**Giám sát có khoảng dung sai.** Với $\mathcal I_m$ là tập cặp biên được chấp nhận cho sự kiện $m$ và $f_m$ là chức năng, dùng

$$
\mathcal L_{\rm span}=-\sum_m w_m\log\sum_{(s,e)\in\mathcal I_m}p_\theta(f_m,s,e\mid h_{\rm tay},c).
$$

Với nhãn vắng tin cậy dùng xác suất vắng. Với vùng chưa gán nhãn không phạt vắng hay có. $w_m$ được xác định từ độ tin cậy quan sát và đồng thuận trước khi sinh. Tập $\mathcal I_m$ là **hợp** các khoảng được duyệt, tránh ghép onset của một cách ký với offset của một cách ký không tương thích. Kiểm tra phiên bản dùng phân bố nhãn theo từng người, vì chỉ tối đa hóa tổng khối lượng có thể dồn toàn bộ xác suất vào một cách duy nhất.

**Sinh.** Lấy khoảng được chọn, xây cổng thời gian trơn $g_m(t)=\sigma((t-s_m)/\tau)\sigma((e_m-t)/\tau)$. Trộn các embedding chức năng có trọng số $g_m(t)$ với hidden tay để dự đoán FLAME/AU và chuyển động đầu. Dùng residual quanh chuyển động nền, có ràng buộc độ trơn và ngưỡng khả thi cho kênh xung đột. Nếu đầu nằm trong luồng thân, tách rõ mà không dịch cổ tay ngoài ý muốn. Với phép can thiệp đầu tiên chỉ đổi phần mềm mặt, lưu hash tọa độ tay để xác nhận giữ nguyên. Giai đoạn sau cho phép đồng điều chỉnh đầu–thân nhưng báo riêng.

Huấn luyện bằng tổng loss khôi phục các vùng nhìn được, $\mathcal L_{\rm span}$, lỗi cường độ và loss so sánh ứng viên phạm vi đúng với phạm vi sai đã được xác nhận. Cụ thể, dùng $[\delta-\log p(\mathcal I_{\rm đúng})+\log p(\mathcal I_{\rm sai})]_+$ với hai tập có kích cỡ so sánh được và cùng chức năng. Bỏ hạng này khi cả hai cách đều có thể đúng. Để tránh chênh train/test, trộn mốc dự đoán ngoài fold với mốc chuẩn ở huấn luyện, đo riêng mức suy giảm khi thay oracle bằng dự đoán.

### C3. Thí nghiệm ra quyết định

| Cấu hình so sánh | Điều được giữ nguyên | Kết quả quyết định |
|---|---|---|
| Mặt trung tính, mặt mạng nền, điều kiện toàn câu, profile đặt theo cụm, mô hình khoảng | Chuyển động tay, dữ liệu, kênh nhìn được, renderer | Tỷ lệ diễn giải đúng cụm và nghĩa toàn câu ở test mù |
| Khoảng là một điểm biên chính xác, khoảng có dung sai, cộng cặp âm cùng thời lượng | Cùng số query, số tham số và nhãn | Độ nhạy với sai phạm vi, độ ổn định trước lệch nhỏ vẫn hợp lệ |
| Khớp theo mặt thật, mốc cụm thật, mốc cụm dự đoán và text-only | Cùng bộ đoạn đã đánh dấu | Tách hiệu quả do có thông tin tương lai hoặc nhãn đúng |
| Mặt đúng nhưng trễ, mặt tráo cùng loại câu, hoán đổi biểu cảm cảm xúc | Cùng độ dài, mức chuyển động, không lộ vết ghép | Bộ chấm và người có phản ứng với **nội dung** hay chỉ phản ứng với độ động? |

Báo riêng macro-F1 sự kiện, IoU theo chức năng, sai số biên tính đến tập hợp khoảng hợp lệ, tỉ lệ sai cụm, phần trăm không xác định do che khuất và tỷ lệ hiểu đúng. Với nhiều khoảng cùng chức năng, dùng ghép tối đa tổng IoU một-một. Không tối ưu hoặc chọn mô hình bằng bộ dịch ngược bỏ mặt. Nếu cử động mày đẹp hơn nhưng khoảng tin cậy vẫn bao gồm suy giảm hiểu đúng có ý nghĩa thực tiễn, kết quả về nghĩa chưa được xác lập. Nếu chỉ cải thiện mốc biên, báo đó là cải thiện định thời.

## 6.3 Phân bổ công sức

- Có logits và decoder tách phần, chưa có người gán nhãn. Bắt đầu bằng kiểm tra khả năng đổi quyết định của **A**. Dừng ở kết luận kỹ thuật nếu chưa có kiểm tra nghĩa.
- Có từ điển, video được phép sử dụng, người ký hỗ trợ xác nhận và cặp nhầm đáng tin. Ưu tiên **B** nếu đường cong sau nén mất đối lập. Chọn một thuộc tính đạt trần quan sát tốt trước, không gom mọi dạng âm vị vào một loss.
- Có nhãn theo thời gian, người ký đồng thiết kế và một hệ mặt đủ biểu cảm. Ưu tiên **C** nếu thí nghiệm giữ nguyên tay ở C1 có hiệu lực. Tính mới gắn với suy phạm vi và đối chứng dịch phạm vi có kiểm soát.
- Nếu cả ba thất bại ở đầu vào do text không chỉ ra nghĩa, xem lại ngữ cảnh hội thoại và dịch trước khi tối ưu chi tiết tay. Nếu thất bại ở bộ fit, [mô hình đa góc nhìn](https://arxiv.org/abs/2611.07811v1) và [phục hồi vùng bị che](https://arxiv.org/abs/2612.17011v1) là những đối chứng thực sự, không gán lợi ích cho generator.
