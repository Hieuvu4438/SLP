# 3 · Khi nào một hệ sinh ký hiệu tốt hơn?

[Đọc từ đầu](README.md) · [Chi tiết thuật toán](02-slp.md) · [Đối chứng và lịch thử](07-ke-hoach-thuc-nghiem.md) · [Kiểm tra số và dữ liệu](08-kiem-tra.md)

**Đích chính là người ký hiểu đúng nội dung mà không nhìn câu nguồn.** Nếu chỉ có bộ chấm tự động, kết luận dừng ở chính phép đo đó. Ba mức bằng chứng cần ghi riêng là số tác giả báo cáo, hành vi của mã công khai ở một commit, và phép kiểm tự thực hiện trên dữ liệu công khai hoặc ví dụ số học. Không có thí nghiệm huấn luyện lại SLP trong báo cáo này.

## 3.1 Các mốc định lượng khả dụng

### Giao thức SMPL-X kiểu SOKE trong SEEL

Trích [SEEL, Bảng 1](https://arxiv.org/abs/2611.33588v1), v1. Tất cả ô ghi **DTW-JPE All ↓ / SiCLIP R@1 ↑** theo cách tính của bài. SignSparK ở đây được nhóm SEEL chạy lại trên fit SOKE, không cấp keyframe. Các ô thuộc cùng bảng, chưa phải so sánh đồng ngân sách huấn luyện.

| Hệ trong bảng SEEL | CSL-Daily | How2Sign | PHOENIX-2014T |
|---|---:|---:|---:|
| SignSparK chạy lại | 12,13 / 36,84 | 12,84 / 32,48 | 9,28 / 58,76 |
| MaDiS | 11,93 / 38,61 | 12,59 / 34,27 | 9,40 / 57,94 |
| SEEL | 10,86 / 41,84 | 10,93 / 36,05 | 8,47 / 62,46 |

Trong bảng này, SEEL hơn MaDiS 3,23 điểm phần trăm R@1 trên CSL-Daily, 1,78 trên How2Sign và 4,52 trên PHOENIX. Đó là **độ lớn tham khảo**, không có khoảng tin cậy cho các hiệu số từ bảng. Chênh lệch ở PHOENIX giữa SignSparK và MaDiS cũng nhắc rằng thứ tự ở corpus này không tất yếu giống corpus kia. Tránh dùng dòng SOKE không rõ trạng thái từ điển làm đối chứng text-only nếu chưa xác minh.

**Không cộng Body và Hands để dựng lại All.** §4 của SEEL định nghĩa All theo gốc chậu trên cả thân, tay và mốc mặt. Điểm riêng của tay trong mã MaDiS căn lại gốc tại cổ tay. Cả tập điểm, gốc và đường warping đều có thể khác. Cần lấy mã đánh giá All đúng phiên bản hoặc công bố công thức riêng và chấm lại mọi đối thủ.

### Hai đường kiểm chứng độc lập khác

| Nguồn | Mốc có thể tái lập theo bài | Tại sao tách? |
|---|---|---|
| [SignNMFlow, Bảng 1, 3](https://arxiv.org/abs/2609.33339v1) | CSL-Daily đơn ngữ, Body/Hand DTW-JPE 5,73/7,43, DTW-PA-JPE 5,10/1,30, BT BLEU-4 15,14. All 16,86 ở ablation. | Cùng nhãn All chưa chứng minh cùng tập khớp, đơn vị, quy tắc gộp hay độ dài với SEEL. Không xếp 16,86 cạnh 10,86 rồi tính phần trăm thắng. |
| [LaCRoS, Bảng 1 và 5](https://arxiv.org/abs/2612.15280v1) | Llama-1B, fit chung trong khối tokenizer, Uni-Sign BT BLEU-4 theo thứ tự ASL/CSL/DGS là 2,36 / 7,00 / 11,0. Greedy là 2,70 / 8,19 / 12,0. Pose tham chiếu là 12,5 / 22,7 / 19,0. | Đầu vào Uni-Sign là điểm 2D chiếu từ mesh. Đừng so xuyên sang BT của SOKE. Bài tái triển khai hai tokenizer và điều chỉnh SeRV, còn MaDiS/SignSparK dùng checkpoint bên ngoài. |

Một kết luận được phép là vẫn có khoảng cách giữa sinh và pose thật dưới Uni-Sign, đặc biệt ở ASL. Không gọi tỉ số BLEU sinh/pose thật là phần trăm người hiểu đúng. Khi thử vượt mốc, chọn **một dòng trong một khối làm đích trước khi mở test**. Bảng mới phải có baseline tự chạy lại cùng điều kiện, không chỉ số trích.

## 3.2 Kiểm toán mã chấm công khai

### Hình học và thời gian

Đã đọc [MaDiS, bộ gộp kết quả](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/generation.py#L88-L120), [hàm DTW](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/dtw.py#L8-L84) và [danh sách khớp](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/utils/human_models.py#L32-L59). Với một vùng $p$, chi phí cặp khung trong mã có dạng

$$
C^p_{ij}=\frac{1}{|J_p|}\sum_{k\in J_p}\left\|(\hat x_{ik}-\hat x_{i0})-(x_{jk}-x_{j0})\right\|_2,\qquad
D_p=\min_{\pi\in\Pi}\sum_{(i,j)\in\pi} C^p_{ij}.
$$

Ký hiệu 0 chỉ gốc trong tensor tương ứng, trước chọn khớp. Thân dùng 12 điểm thân trên/đầu, mỗi tay dùng 21 điểm từ mesh với gốc riêng. Mã xếp ba ma trận chi phí thành batch, mỗi ma trận có đường tối ưu riêng, sau đó trung bình hai chi phí tay. Tổng dọc đường không chia số cặp khung. [BLANC, phương trình 43–44](https://arxiv.org/abs/2610.24109v1) mô tả quy ước cộng dồn tương tự. Trong [SOKE, dòng 148–171](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/metrics/t2m.py#L145-L172), tên biến vẫn mang hậu tố PA ngay cả khi tham số căn chỉnh chỉ bỏ tịnh tiến. Kiểm tra hàm thực sự được gọi.

**Hệ quả có thể tính tay.** Nếu một tay dịch nguyên khối thì chi phí nội tại tay ở trên bằng 0. Thân vẫn có thể phát hiện cổ tay sai. Nếu hai kênh đạt đỉnh ở cùng một khung trong câu thật nhưng mô hình cho một kênh trễ hai khung, hai đường DTW riêng có thể đều đạt 0. [Kiểm tra trong phần 8](08-kiem-tra.md) cho ví dụ. Dùng thêm một đường dùng chung chọn theo chi phí vùng có trọng số cố định và chấm lại mọi vùng trên đường ấy. Giữ cả chỉ số **không warping** cho lệch đồng bộ, thời lượng, số lần lặp, thời điểm bắt đầu/kết thúc. Không sửa số chính thức rồi giữ nguyên tên.

### Token và truy hồi

1. [Bài MaDiS, §3.4 và §4](https://arxiv.org/abs/2601.19577v2) gọi điểm là SiBLEU-4. [Bộ sinh mã](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/archs/madis.py#L210-L251) trả danh sách ID nguyên, [đường gọi](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/generation.py#L122-L169) đưa ID trực tiếp vào [hàm đếm](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/generation.py#L16-L36). Phiên bản này tính precision unigram cắt theo tần suất, cộng số đếm theo corpus rồi nhân hệ số phạt độ dài. Có thể đạt 100 khi đảo cả chuỗi. Báo **điểm theo mã gốc** và **BLEU 1–4 trên cùng codec đánh giá** ở hai cột riêng, công khai smoothing, cách xử lý EOS và đoạn dưới bốn mã.
2. Với SiCLIP, [mã lập ma trận](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/models/madis.py#L248-L322) broadcast text theo trục đầu, pose theo trục sau. Việc gộp token trong nhánh có tên logits_per_pose vẫn để ma trận theo thứ tự **text × pose**. [Đường gọi test](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/models/madis.py#L357-L360) và [hàm xếp hạng](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/clip.py#L20-L37) xếp theo từng hàng, chỉ tính đúng khi trúng đường chéo. Theo nhánh mã đó, truy vấn là text, khác với cách gọi sign-to-text trong bài. Kiểm tra chiều bằng ma trận bất đối xứng trước khi công bố cả hai hướng.
3. [Cấu hình CSL](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/configs/evaluator/clip_test_csl.yaml#L10-L25) đặt batch test 45, [dataloader](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/data/__init__.py#L88-L101) đặt không shuffle. Đây là truy hồi trong batch ở nhánh xét, khác truy hồi toàn corpus. Giữ nguyên thứ tự, kích thước và batch cuối, ghi mọi override. Báo thêm nhiều hoán vị batch cùng seed giữa các hệ, tỷ lệ câu trùng, đánh giá nhiều đáp án đúng và bộ âm khó cùng chủ đề.
4. Các nhận xét chỉ ràng buộc **commit được dẫn**. Chúng không chứng minh nhóm tác giả đã dùng chính mã này, hướng truy hồi này hay đúng kích thước batch ấy cho mọi bảng. Không suy từ một chi tiết triển khai rằng kết quả của bài không hợp lệ.

### Độ dài và kênh có thể quan sát

Ở mã phát hành SignSparK, [dataloader](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/signspark/pose_datasets_lmdb.py#L224-L273) lấy độ dài từ chuỗi nhãn đoạn và cắt theo giới hạn, [collate](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/signspark/pose_datasets_lmdb.py#L69-L86) tạo mask và độ dài. [Script lấy mẫu](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/sample.py#L139-L196) có nhánh bỏ mọi keyframe, nhưng vẫn lưu độ dài từ điều kiện. Chưa thể suy ra mọi chạy gốc dùng độ dài thật để sinh. Khi tái lập, thử cùng text và seed nhưng đổi ngẫu nhiên độ dài tham chiếu. So cả tensor trước khi cắt lẫn số khung được chấm. Tách báo cáo với độ dài tự dự đoán, cho sẵn và cố định.

[Hướng dẫn BT phát hành](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/README.md#L230-L252) mô tả đầu vào 240 chiều thân và hai tay, bỏ kênh mặt, mô hình BT được huấn luyện lại. Thay đổi chỉ ở hệ số biểu cảm với thân/tay giữ nguyên sẽ không thể được phát hiện qua đường này. Không dùng BT đó làm chỉ số quyết định cho một bài nghiên cứu non-manual.

## 3.3 Khi các bằng chứng mâu thuẫn

| Quan sát | Phản chứng hay giới hạn | Phép kiểm để quyết định |
|---|---|---|
| Trong [SLRTP 2025, §5–7](https://arxiv.org/abs/2508.06951v1), DTW có xu hướng ưu ái đầu ra ít cử động hoặc dài. Một baseline chỉ đi khoảng 25% quãng đường tay tham chiếu. | [Meaningful Pose-Based Sign Language Evaluation, §6–8](https://aclanthology.org/2025.wmt-1.4.pdf) thấy các biến thể DTW tinh chỉnh và likelihood dịch ngược có tương quan tốt với người đánh giá trong giao thức của họ. Đánh giá chủ yếu trên MediaPipe. | Phân tách theo cách chuẩn hóa, mức câu hay mức hệ thống. Luôn thêm pose tĩnh, sai câu, dịch nhịp, giảm biên độ, phát ngược. Nếu chỉ số không phản ứng đúng với lỗi mục tiêu, không dùng nó để quyết định. |
| [LaCRoS, §4.2](https://arxiv.org/abs/2612.15280v1) ghi nhận mean pose có lỗi mặt rất thấp và SLT BT dễ bão hòa. Trên CSL-Daily, họ thấy 56,5% đầu ra SLT cho clip tham chiếu trùng câu train so với 2,4% ở Uni-Sign. | [SignFML, §4.7](https://arxiv.org/abs/2612.11238v1) dùng cùng SLT cho loss và chấm chính nhưng cũng thử Transformer khác và BiLSTM. BLEU khá ổn định, lợi thế WER so với pose tham chiếu biến mất khi đổi bộ chấm. | Đóng băng mô hình dùng làm loss không biến nó thành evaluator độc lập. Dùng một họ khác chưa tối ưu theo, đo độ nhạy với lỗi đơn lẻ, kiểm tra tỷ lệ nhắc lại câu train. |
| [Conditional Collapse, v2, §6–8 và Phụ lục E](https://arxiv.org/abs/2606.01643v2) thấy 14 checkpoint How2Sign của các họ được thử không đạt chuẩn độ trung thành họ đề ra. Độ phủ câu gần có thể quan trọng hơn kích thước tập. | Đầu dò MoAE bỏ mặt. Các hệ huấn luyện trước lớn chưa được thử trong phân tích đó. [LaCRoS, Bảng 5](https://arxiv.org/abs/2612.15280v1) cho kết quả BT tăng với dữ liệu ngoài trên ASL. | Chạy chéo chẩn đoán cùng/sai câu và đánh giá mù trên cùng checkpoint. Công bố theo khoảng cách đến câu train, nhóm lặp và câu mới. Không khẳng định mọi hệ How2Sign đều thất bại. |
| [Nghiên cứu phụ thuộc người ký trong SLT](https://arxiv.org/abs/2609.07965v1) cho thấy kết quả nhạy với chia theo người ký. [SIGNTOK, Bảng II](https://arxiv.org/abs/2611.23944v2) tận dụng câu lặp để đo gần nhau giữa người ký. | Chính sách chia lại theo người có thể đưa hai bản cùng câu sang hai tập. Ngược lại, lặp trong một tập vẫn hữu ích cho đo biến thiên. [LaCRoS, §4.2 và §5.1](https://arxiv.org/abs/2612.15280v1) báo tỷ lệ trùng train/test khác nhau theo corpus. | Đếm lại trên từng manifest. Tách “cùng câu, khác người ký” khỏi “cả câu lẫn người đều mới”. Không gán mọi cải thiện phân chia theo người cho khả năng tổng quát hóa ngữ nghĩa. |

**Phép đo bổ sung có tiền lệ.** [Tornay và cộng sự](https://publications.idiap.ch/attachments/papers/2020/Tornay_ICMI_2020.pdf) và [Tarigopula và cộng sự](https://publications.idiap.ch/attachments/papers/2023/Tarigopula_ICASSP_2024.pdf) đã xét thông tin âm vị và phân bố hậu nghiệm theo kênh, kể cả video tổng hợp. [SiLVERScore](https://arxiv.org/abs/2509.03791v1) so trong không gian embedding, mục hạn chế nêu thiếu đánh giá người. [BackTranslation2.0](https://arxiv.org/abs/2606.28673v1), công thức 8–10 và Bảng 2–3, đã có mô-đun hình tay, vị trí với gần tiếp xúc, biểu hiện ngoài tay, kết hợp đánh giá ngữ pháp, lưu loát và chất lượng hình. Không coi việc bổ sung riêng đầu dò hình tay hay đánh giá nhiều chiều là mới. Sự tự tin của một bộ phân loại về hình tay chưa cho biết nó có khớp ý định câu này hay không.

## 3.4 Nên chấm gì cho mỗi tuyên bố?

| Tuyên bố mong muốn | Chỉ số chính thích hợp | Kiểm soát bắt buộc của thiết kế đề xuất |
|---|---|---|
| Dự đoán tổ hợp đúng hơn | Chênh log xác suất của tổ hợp quan sát được tại cùng ngữ cảnh, đơn vị bit/bộ mã | Xác suất biên, lịch mở mask, entropy, mức thay đổi tuple thực khi greedy, vị trí và kênh EOS |
| Khôi phục hình tay và vị trí | Lỗi đầu ngón theo cổ tay **và** thân, góc pháp tuyến lòng bàn tay, khoảng cách tay–đích, phân biệt đối lập do người xác nhận | Hệ trục, lỗi che khuất, kiểm tra trực tiếp video gốc, phản ví dụ dịch nguyên bàn tay |
| Phối hợp đúng nhịp | Sai lệch mốc hai tay hoặc tay–mặt theo mili giây, thứ tự, đồng thời/luân phiên, số lần lặp | Dịch nhân tạo một kênh hai hướng, thay tốc độ toàn câu, đánh giá cả sự kiện bị bỏ sót và chèn thừa |
| Giữ nội dung | Người ký xem không có câu nguồn, chọn đúng ý, trả lời câu hỏi hoặc diễn giải tự do | Có phương án “không rõ”, không cho gợi ý trước, công bố cả bỏ sót, đảo nghĩa, độ tự nhiên riêng |
| Tốt hơn trên benchmark | Chạy lại bảng nguồn với đúng evaluator và thêm bộ chấm không dùng lúc học | Đúng phiên bản pose, dữ liệu, độ dài, ngân sách, seed và chiến lược giải mã. Không lấy tốt nhất trong $K$ mẫu bằng GT. |

Báo thêm tổng quãng đường cổ tay, tỉ lệ độ dài, độ trễ khung đầu, thời gian toàn câu, NFE, GPU-giờ và bộ nhớ đỉnh. Với các sự kiện không xuất hiện ở cả hai câu, không cộng true negative vô hạn từ khung nền. Ghép một-một theo loại, phía cơ thể và cửa sổ thời gian đã khóa. Ghi precision, recall, macro-F1 theo loại, số sự kiện và độ phủ nhãn. Sai số mốc chỉ tính trên kết quả ghép phải kèm tỷ lệ ghép. Nhiều bản dịch hợp lệ có thể không có cùng mốc, nên chỉ tính ở tập đã xác nhận cùng cách hiện thực hóa.

Để tái lập từng bảng, lưu phiên bản dữ liệu, hash danh sách mẫu, quy tắc tách, phiên bản fitter và skeleton, chiều dài trước/sau cắt, phép căn, công thức điểm, checkpoint, seed, danh sách ứng viên truy hồi, ngôn ngữ, renderer, FPS và số người chấm. Khuyến nghị báo cả kết quả toàn bộ và từng nhóm. Ví dụ về đánh giá đa tiêu chí có người dùng CSL là [CCL24-Eval Task 10](https://aclanthology.org/2024.ccl-3.45.pdf).
