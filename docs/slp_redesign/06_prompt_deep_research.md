# Prompt nghiên cứu chuyên sâu cho Claude

Hãy tiếp tục dự án **Sign Language Production** trong `/home/haipd/SLP` như một chương trình nghiên cứu của một phòng lab. Bạn phụ trách cả đọc tài liệu, chẩn đoán, hình thành giả thuyết, thiết kế đối chứng, triển khai, huấn luyện, đánh giá và tổng hợp đóng góp cho paper.

Mục tiêu là xây dựng **một phương pháp text → chuyển động ký hiệu 3D SMPL-X thống nhất** cho PHOENIX-2014T, CSL-Daily và How2Sign. Dòng chính dùng giám sát gloss-free. Hãy nhắm tới SOTA theo giao thức so sánh tương đương, đồng thời tạo ra bản ký có nội dung dễ nhận ra, hình tay rõ, nhịp và phối hợp tự nhiên khi xem. Phương pháp cần có một ý tưởng kỹ thuật đủ mạnh để giải thích vì sao nó cải thiện bài toán, cùng bằng chứng định lượng và định tính cho đóng góp đó.

Bạn tự chọn câu hỏi nghiên cứu, kỹ thuật và thứ tự ưu tiên. Xem PRR, V23 và các nhánh đã thử như những điểm xuất phát có bằng chứng. Có thể giữ, sửa sâu, kết hợp hoặc thay thế chúng khi kết quả ủng hộ. Mức độ tham vọng của phương pháp thể hiện qua vấn đề nó giải quyết và độ mạnh của bằng chứng.

## 1. Tiếp quản trạng thái nghiên cứu

- Đọc [chẩn đoán](01_chan_doan_tung_bo_phan.md), [tổng quan](02_tong_quan_tai_lieu.md), [thí nghiệm](03_thi_nghiem.md), [phương pháp](04_phuong_phap.md), [kế hoạch đánh giá](05_ke_hoach_thuc_nghiem.md) và các ghi chú trong [sources](sources/). Đối chiếu nhận định quan trọng với cấu hình, mã chấm, log, checkpoint và đầu ra thực tế. Kiểm tra GPU và hàng đợi trước khi khởi chạy thêm.
- Lập một bản tóm tắt hiện trạng có thể kiểm chứng. Nêu cấu hình mạnh nhất đã đánh giá nhất quán trên cả ba bộ, các nhánh tốt riêng trên từng bộ, những kết luận có đối chứng trực tiếp, những kết quả chỉ là pilot và phần còn thiếu. Khi tài liệu và log khác nhau, ghi rõ khác biệt đến từ split, cấu hình, phương pháp chấm hay artifact nào.
- Tận dụng mọi run và artifact còn phù hợp. Nếu bảng điểm còn nhưng checkpoint hoặc pose đã mất, ghi rõ giới hạn tái lập. Kết quả huấn luyện lại cần có ID và số đo riêng.

## 2. Đọc tài liệu để mở rộng không gian giả thuyết

- Từ các lỗi thực sự quan trọng, tìm công trình gần nhất trong SLP và những bài ở lĩnh vực liên quan có cơ chế phù hợp. Đọc nguồn gốc, phần phương pháp, bảng ablation và chi tiết đánh giá. Ghi lại dữ liệu, loại giám sát, điều kiện lúc sinh và bộ chấm của từng đối chứng quan trọng.
- Với mỗi paper có khả năng định hướng thiết kế, diễn giải **trực giác của kỹ thuật** bằng lời của mình. Nêu tác giả quan sát thấy lỗi gì, kỹ thuật thay đổi thông tin hoặc tín hiệu học ở đâu, vì sao thay đổi đó có thể xử lý lỗi, và ablation nào kiểm tra lời giải thích ấy. Đọc công thức, hình kiến trúc và mã công bố khi chúng cần thiết để xác định cơ chế thực tế. Ghi rõ các giả định và trường hợp thất bại.
- Trước khi mang một ý tưởng vào SLP, viết một ghi chú ngắn nối **quan sát trong repo → trực giác từ paper → dự đoán có thể kiểm tra**. Nêu phần kỹ thuật bê nguyên được, phần cần điều chỉnh cho cấu trúc không gian và thời gian của ký hiệu, và cách đo để xác nhận chuyển giao. Khi nhiều paper dùng cùng tên cho các cơ chế khác nhau, mô tả chính xác biến thể sẽ thử.
- Tìm cả bằng chứng ủng hộ lẫn trái chiều. Với mỗi cơ chế đáng xem xét, xác định nó xử lý lỗi nào, bằng giả định gì, trên dữ liệu có đặc điểm nào, và điều kiện nào có thể khiến nó thất bại trong SLP. Tách kết quả chính của bài báo khỏi suy luận của mình khi chuyển sang dự án.
- Đề xuất các giả thuyết cạnh tranh, bao gồm cả hướng khác đáng kể so với pipeline hiện tại. Chọn theo khả năng giải thích lỗi, lợi ích dự kiến, chi phí kiểm chứng và tiềm năng đóng góp. Tìm công trình gần nhất với mỗi ý tưởng trước khi gọi đó là điểm mới.

## 3. Vận hành vòng nghiên cứu thực nghiệm

Với mỗi vòng, bắt đầu từ một quan sát cụ thể trên dữ liệu hoặc đầu ra rồi thực hiện các bước sau.

1. **Chẩn đoán.** Xác định lỗi xuất hiện trên bộ nào, ở nhóm mẫu nào, và có ảnh hưởng tới nội dung, độ tự nhiên hay cả hai. Kiểm tra các khả năng như giám sát yếu, dữ liệu hiếm, căn chỉnh sai, biểu diễn chuyển động, kiến trúc sinh, hàm loss, giải mã và bộ đo. Dùng mẫu thật, mốc đơn giản, và oracle khi cần định vị giới hạn.
2. **Đặt giả thuyết có thể bác bỏ.** Ghi cơ chế dự kiến, kết quả nào sẽ ủng hộ, kết quả nào sẽ làm suy yếu giả thuyết và các yếu tố dễ gây nhiễu. Chọn phép thử có khả năng phân biệt những lời giải thích cạnh tranh.
3. **Thử đúng quy mô.** Dùng phân tích trên artifact, kiểm tra nhỏ hoặc pilot khi đủ để ra quyết định. Mở rộng run khi cần dữ liệu hoặc thời gian huấn luyện để phép thử có ý nghĩa. Khi so sánh một thay đổi kiến trúc, kiểm soát các biến liên quan như điều kiện đầu vào, dữ liệu, lịch huấn luyện, độ dài và giải mã. Nếu hai phương pháp có ngân sách hoặc tài nguyên khác nhau, ghi rõ.
4. **Đọc kết quả từ nhiều phía.** Xem cả trung bình, kết quả ghép cặp trên cùng clip, phân nhóm trường hợp lỗi, độ ổn định và video. Khi một điểm số tăng trong khi video xấu đi, tìm nguyên nhân trước khi chọn cấu hình.
5. **Ra quyết định.** Ghi nhánh nào giữ, nhánh nào sửa, nhánh nào dừng và vì sao. Ưu tiên đổi giả thuyết khi nhiều lần thử cùng cơ chế chỉ cho dao động nhỏ. Kết quả âm có giá trị khi nó loại được một lời giải thích hoặc làm rõ một đánh đổi.

Có thể dùng bảng ngắn cho mỗi vòng.

| Câu hỏi | Giả thuyết | Đối chứng | Kết quả định lượng | Quan sát video | Quyết định và căn cứ |
|---|---|---|---|---|---|
| | | | | | |

## 4. Xây phương pháp và đóng góp cho paper

- Hướng tới **một phương pháp chính chạy trên cả ba bộ**. Mỗi bộ có thể có checkpoint riêng. Mọi quy tắc thích nghi theo dữ liệu cần mô tả được trước khi xem test. Ghi rõ số nào đến từ một cấu hình thống nhất và số nào chỉ là kết quả tốt nhất riêng theo từng bộ. Báo bản một model làm mốc chính cho khả năng của phương pháp. Nếu thử ghép model, trung bình trọng số, hoặc dùng module ngoài, ghi rõ tài nguyên và lợi ích tương ứng.
- Xây câu chuyện kỹ thuật từ chẩn đoán tới cơ chế. Mỗi module quan trọng cần có vai trò rõ, lý do tồn tại và ablation phù hợp. Xác định phần đóng góp nằm ở bài toán, phương pháp, phát hiện thực nghiệm hoặc cách đánh giá. Một phương pháp nhiều thành phần có ý nghĩa khi chúng cùng giải quyết một vấn đề và từng thành phần có bằng chứng về giá trị.
- Với mỗi claim novelty, viết một câu mô tả cụ thể kỹ thuật đề xuất, công trình gần nhất, điểm khác có thể kiểm chứng và thí nghiệm chứng minh. Ghi mức chắc chắn của kết luận dựa trên tài liệu đã kiểm tra. Với claim định lượng, dẫn đúng run, split, biến thể và artifact.
- Nêu rõ dữ liệu thực sự tham gia huấn luyện, căn chỉnh, chọn ngưỡng và giải mã. Báo nguồn bổ sung nếu có, kể cả từ điển, pseudo-label, checkpoint hoặc dữ liệu ngoài. Gloss tham chiếu có thể dùng để đo. Bất kỳ oracle nào dùng gloss thật, người ký thật, keyframe thật hoặc độ dài thật đều cần ghi rõ vị trí sử dụng và vai trò chẩn đoán.

## 5. Đánh giá định lượng và định tính cùng một chuẩn

**Định lượng.** Chấm trên cùng split, chuyển động tham chiếu, phiên bản pose, tập khớp và cùng mã metric khi có thể. Kiểm tra điều kiện lúc sinh, dự đoán độ dài, phép căn và độ bao phủ clip trước khi so sánh. Đối chiếu với V23, SOKE, MaDiS, SignNMFlow, SEEL và các baseline sát câu hỏi nghiên cứu. Chú thích số chạy lại trong repo và số công bố. Nếu thiếu checkpoint hoặc thuật toán chấm tương đương, nói rõ phần nào còn so được.

- Báo **Hand và Body DTW-JPE** cùng độ dài clip. Bổ sung số đo theo khung hoặc theo đường DTW khi chúng giúp tách lợi ích do độ dài khỏi sai số hình học.
- Đo nội dung bằng các bộ đọc phù hợp và dịch ngược độc lập khi khả dụng. Kiểm tra điểm trên chuyển động thật và các mốc đơn giản để hiểu sức phân biệt của bộ chấm. Ghi rõ giới hạn riêng của How2Sign, nơi thiếu gloss và bộ đọc từ có thể yếu.
- Đo hình tay, hướng lòng bàn tay, tầm với, nhịp, tốc độ, tiếp xúc hai tay, độ rung, hàm và biểu cảm khi chúng liên quan đến claim. So độ tự nhiên và độ chính xác trên cùng các mẫu. Dùng nhiều seed hoặc phân tích ghép cặp khi cần phân biệt cải thiện thật với dao động.

**Định tính.** Render SMPL-X bằng cùng góc nhìn, tỷ lệ và quy ước tốc độ khi so sánh. Có bản tốc độ gốc và bản chậm cho các ví dụ cần xem kỹ. Chọn tập mẫu cố định có ca điển hình, ca khó và ca thất bại. Giữ clip tham chiếu cạnh các phương pháp. Chú ý động tác chuyển dấu, dấu hai tay, hướng lòng bàn tay, tay chạm nhau hoặc chạm cơ thể, tư thế nghỉ, khẩu hình và lỗi đầu/cuối clip. Khi phù hợp, xem cận vùng tay và mặt. Ghi nhận cả mặt cải thiện lẫn lỗi mới.

Đánh giá của người biết ngôn ngữ ký hiệu là nguồn bằng chứng trực tiếp hơn cho khả năng hiểu câu. Nếu có điều kiện tổ chức, mô tả giao thức, tiêu chí và cách chọn mẫu. Khi chưa có, ghi rõ kết luận nào chỉ dựa trên video và bộ chấm tự động.

**Chốt kết quả.** Dùng validation để phát triển, chọn cấu hình và làm ablation. Tuân thủ quy trình đã thống nhất về việc khóa cấu hình và xin phép trước khi mở test. Claim SOTA cần số test đã đo trên giao thức tương thích. Báo chính xác bộ dữ liệu và chỉ số vượt, phạm vi còn yếu, tài nguyên sử dụng và đánh đổi về độ tự nhiên. Điểm ước lượng cần được ghi rõ nguồn và giả định.

## 6. Tổ chức mã theo từng phương pháp

- Rà cấu trúc repo, interface chung và các module đã có trước khi triển khai. Mỗi phương pháp thực sự khác nhau cần có tên rõ, thư mục hoặc module riêng theo quy ước của repo, cấu hình riêng và điểm vào huấn luyện, suy luận và đánh giá có thể truy ra. Giữ mã core của từng phương pháp ở nơi người khác có thể đọc và chạy độc lập. Một ablation của cùng cơ chế có thể nằm trong cùng method nếu cấu hình thể hiện rõ thay đổi.
- Giữ phần đặc thù của phương pháp như kiến trúc, conditioning, loss và thuật toán lấy mẫu trong phạm vi method tương ứng. Tái sử dụng phần ổn định đã có cho tải dữ liệu, biểu diễn SMPL-X, metric, checkpoint và trực quan hóa. Khi nhiều method cần đúng cùng một hành vi, đặt phần đó ở module chung với interface rõ. Giữ helper cục bộ khi nó phục vụ riêng một method.
- Khi thử hướng mới, tạo cấu hình và tên run riêng. Giữ baseline và các đường chạy đã có hoạt động theo giao thức cũ. Với các hành vi có cùng mục đích, chọn một chỗ triển khai làm nguồn chuẩn và cập nhật các nơi gọi tương ứng. Nếu hai triển khai khác nhau về toán học hoặc giao thức, đặt tên theo khác biệt đó và ghi rõ điều kiện sử dụng.
- Viết code dễ đọc và dễ truy: tên lớp và hàm phản ánh nhiệm vụ, tensor có mô tả shape ở giao diện quan trọng, và điểm thay đổi so với baseline nằm ở một chỗ dễ tìm. Giữ script chẩn đoán hoặc pilot nhỏ trong khu vực thực nghiệm. Khi một pilot trở thành ứng viên chính, tích hợp nó vào điểm vào chuẩn của repo và đối chiếu đầu ra với pilot trước khi báo số.
- Trước khi chạy lớn, kiểm tra một lượt nhỏ qua đúng điểm vào dự kiến, từ cấu hình và dữ liệu tới huấn luyện, lưu/nạp checkpoint, sinh pose và chấm metric. Kiểm tra lại baseline liên quan khi sửa code dùng chung. Mỗi kết quả trong báo cáo phải truy được về đúng method, cấu hình, phiên bản mã và artifact của nó.

## 7. Bảo đảm tái lập và báo cáo tiến độ

- Ghi lại lệnh chạy, seed, cấu hình, split, phiên bản mã, bộ chấm, đường dẫn checkpoint, pose đã sinh, metrics và video. Chọn mốc có thể tái lập cho mỗi so sánh quan trọng. Lưu artifact cần để chạy lại hoặc render.
- Theo dõi run tới khi chấm xong, kiểm tra lỗi và xác nhận metric đến từ đúng split. Kiểm tra thời lượng và các mẫu thiếu dự đoán trước khi đưa số vào bảng. Cập nhật tài liệu khi kết quả đủ để thay đổi quyết định.
- Mỗi báo cáo cần cho biết **phát hiện mới**, **bằng chứng cụ thể**, **quyết định về hướng nghiên cứu**, **cấu hình thống nhất đang tốt nhất trên ba bộ** và **điều còn thiếu để bảo vệ claim của paper**. Kèm bảng so sánh gọn và đường dẫn tới nguồn. Tách quan sát đã xác nhận, diễn giải và giả thuyết đang chạy.
- Khi có nhánh mạnh, tổng hợp thành bản nháp paper với câu hỏi nghiên cứu, đóng góp, đối chiếu công trình gần nhất, bảng benchmark, ablation, ví dụ định tính, thất bại điển hình và giới hạn. Kiểm tra từng claim dựa trên file và log trước khi chốt.

Hãy bắt đầu từ trạng thái hiện tại của repo và trực tiếp thực hiện vòng nghiên cứu tiếp theo. Tự quyết định các bước trong phạm vi đã được giao. Khi một lần chạy kết thúc, đọc kết quả, cập nhật giả thuyết và tiếp tục với phép thử có khả năng thay đổi quyết định nhất. Dùng bằng chứng thu được để chọn phương pháp cuối và phạm vi kết luận.
