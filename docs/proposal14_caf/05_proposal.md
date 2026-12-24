# 05 · Học thời điểm và đích đến của hai tay từ câu

**Đề xuất, chưa huấn luyện.** Giữ text + language ID → SMPL-X 133D, không thêm gloss, clip truy hồi, chỉ dẫn tiếp xúc, pose hay thời lượng GT khi sinh. Đơn vị nghiên cứu là một lần tay tiến tới một đích, giữ hoặc đổi hướng, rồi rời đích. Một lần như vậy có thể là một phần của ký hiệu, chuyển tiếp hoặc tư thế nghỉ. Không gán nó là một từ.

## 1. Câu hỏi có thể bác bỏ

| RQ | Giả thuyết | Phép thử quyết định |
|---|---|---|
| RQ1. Câu có dự đoán được **quan hệ nào, khi nào** vượt thông tin độ dài? | Với CSL và PHOENIX, có tín hiệu về đích ngay cả khi giữ độ dài. How2Sign khó hơn vì độ dài chữ đã giải thích nhiều. | So planner với length-only, n-gram, chữ hoán vị trong cùng nhóm độ dài, và phân bố theo ngôn ngữ. Đo AP, calibration và F1 theo thời gian trên ID chưa dùng train. |
| RQ2. Sai ở lập kế hoạch hay thực hiện? | Phản hồi sai lệch so với đích dự kiến giúp tay đến đúng chỗ hơn chỉ phản hồi pose hiện tại. | Thiết kế 2×2 có/không kế hoạch, có/không giám sát thực hiện. Thêm so sánh plan thật chỉ để chẩn đoán, plan dự đoán, plan sai và keyframe cùng kích thước. |
| RQ3. Có thể cơ động hơn mà vẫn giữ đúng ngón, hướng, tay còn lại và phần kết? | Ràng buộc đồng thời theo sự kiện, có nhánh vắng mặt và rời đích, sẽ giảm xu hướng co về giữa mà không kích hoạt sai. | Can thiệp một sự kiện cùng noise, đo hiệu lực tại đích, thay đổi ngoài cửa sổ, lỗi câu âm, độ trôi chảy, hiểu nội dung. Lặp với duration tự do. |

Trực giác từ [chẩn đoán](02_diagnosis.md) là hai quỹ đạo cùng RMS vẫn có thể khác hoàn toàn ở lần đổi hướng. Nếu GT đưa hai tay sát nhau trong bốn frame rồi mở ra, phần còn lại của clip có thể chi phối loss trung bình. Một bàn tay có thể duỗi ngón tới tay kia mà cổ tay vẫn ở xa. Cần dự đoán điểm nào tương tác với điểm nào và ràng buộc hình học tại **cùng một lần** thực hiện.

## 2. Tạo nhãn hình học chỉ trên train

1. **Dựng FK tại FPS gốc của loader.** Dùng cùng shape, pose mean, trục và thứ tự khớp như [geometry.py](../../methods/chereme_anchor_flow/geometry.py). Tọa độ tính bằng mét. Lưu theo frame vị trí vai, khuỷu, cổ tay, mũi, lòng bàn tay (trung bình bốn MCP ngoài ngón cái), năm đầu ngón mỗi bên, hai hệ lòng bàn tay, trạng thái quan sát. Cache 211D stride 2 thiếu cờ quan sát riêng và có thể bỏ cực trị. Dựng sidecar mới từ train chuẩn, ghép bằng ID và chỉ số thời gian, không đoán từ độ cao.
2. **Bắt đầu với hai họ quan hệ.** Hai tay với nhau và tay với vùng mặt. Với hai tay, giữ riêng độ gần cổ tay, cặp đầu ngón–đầu ngón và đầu ngón–lòng bàn tay đối diện. Với mặt, dùng vector đầu ngón–mũi cùng vùng trên/dưới/trái/phải theo vai. Đây là mốc tương đối. Không đặt mục tiêu bắt ngón tay chạm mũi. Giữ cờ bên L/R. Khi cả hai tay thấp, tách loại nghỉ ứng viên và trạng thái chưa rõ.
3. **Phát hiện đoạn.** Khởi tạo bằng median ba frame của từng khoảng cách, cực tiểu trong ±4 frame, gộp các mốc cùng loại cách dưới 6 frame. Ngưỡng vào/ra thăm dò cho wrist 15/19 cm, đầu ngón 4/6 cm, vùng mũi 10/13 cm. Cần ba frame hợp lệ, quay lại trên ngưỡng ra để kết thúc. Nếu đang ở đích ngay đầu clip hoặc còn ở đích khi clip kết thúc, đánh dấu biên thiếu, bỏ loss cho biên đó. Giữ khoảng cách liên tục và kiểm tra độ nhạy. Chọn lại trên train sau khi xem nhãn, đóng băng trước đánh giá. Chỉ dùng định nghĩa gốc không lọc cho cột đối chiếu audit.
4. **Đích và độ tin cậy.** Trong đoạn lấy một frame đại diện theo khoảng cách tới đích. Đọc mọi thành phần ở chính frame này, gồm trung điểm cổ tay so với cổ, vector L−R, vector tới đích, hướng hai lòng bàn tay, hình ngón cục bộ, góc và hướng khuỷu, bên hoạt động, độ tách trước/sau. Nếu thiếu ngón thì mask kênh này, giữ vị trí cổ tay khi đáng tin. Đánh dấu bất thường tốc độ theo phân vị 99,5% train cho sensitivity, không xóa mặc định mọi động tác nhanh. Với đoạn không quan sát được, không gán âm. Kiểm tra thủ công cả ca hiếm, nghỉ và cặp sai trước khi dùng tín hiệu này.
5. **Không ép sai thứ tự.** Chuẩn hóa thời gian bằng độ dài clip cho giám sát plan. Cho phép nhiều loại cùng frame, gộp các mốc gần nhau thành nhóm đồng thời nhưng giữ vai trò từng tay. Khi speed augmentation biến đổi chuỗi, biến đổi cả các mốc và mask. Không ép thứ tự token chữ trùng thứ tự ký.

## 3. Đường sinh cụ thể

~~~text
Câu + ngôn ngữ ──► Qwen và duration V23 ──► P = 4M, đặc trưng chữ
                                      └──► phân bố sự kiện trên M ô thời gian
Nhiễu GP ──► flow 6 bước ──► decoder cố định ──► pose 133D
                ▲                     │
                └─ đích dự đoán trừ hình học của dự đoán sạch bước trước
~~~

**Planner.** Thử hai block cross-attention width 256, bốn head. Mỗi truy vấn lấy phase, mã ngôn ngữ và LPA làm prior mềm, vẫn nhìn toàn bộ token chữ hợp lệ. H_text ban đầu detach. Mỗi ô có logits hiện diện theo loại và bên, offset 0–3 frame, thời lượng giữ dương, bề rộng trước/sau, và K=3 phương án hình học với trọng số chung cho cả hai tay. Nhiều loại được bật cùng lúc. Khi hai mốc cùng loại rơi vào một ô sau đổi độ dài, gộp theo độ tin cậy và ghi tỷ lệ va chạm. Nếu thường xuyên, chuyển sang lưới stride 2. Nhánh nghỉ và vắng mặt riêng.

Đặt g là vector đích quan sát được. Học xác suất bằng BCE có mask cho từng loại, NLL hỗn hợp cho g và Huber cho biên. Với tọa độ và hình ngón dùng Gaussian đường chéo có sàn phương sai theo train. Hướng dùng head 6D trực chuẩn hóa và loss geodesic, gán trọng số theo trách nhiệm posterior của cùng thành phần vị trí–hình ngón. Tránh lấy trung bình ma trận quay. Báo calibration sau khi lấy mẫu cân bằng, khớp lại intercept trên train giữ riêng theo câu. Chọn K=1 làm ablation. Bản chính chọn mode có xác suất cao nhất một lần cho cả đoạn, và có thể chọn vắng mặt. Dùng sampling theo seed cho nghiên cứu đa dạng riêng, không lấy best-of-K theo GT.

**Phản hồi.** [CL-PCF hiện tại](../../methods/chereme_anchor_flow/flow_llm.py) lấy một frame ở offset 2 mỗi bốn frame, truyền 124 chiều hình học qua prop_in dưới no_grad. Giữ nhánh này. Thêm projection khởi tạo 0 từ embedding đích và sai số tương đối vào mot_emb. Bước đầu chỉ có kế hoạch. Từ bước 2 đến 6, lấy pose sạch đã detach, chọn đúng offset và lân cận của sự kiện, tính sai số vị trí, log(R_targetᵀ R_pred), sai khác hình ngón và dấu vận tốc tiến/rời đích. Dùng cửa sổ tam giác theo biên, nhân với độ tin cậy và xác suất hiện diện. Giữ nguyên phần tử không có đích. Nhánh null khi dùng CFG phải tắt luôn kế hoạch và residual có nguồn từ chữ. Kiểm tra không rò thông tin qua feedback. Ngân sách decoder/FK phải báo riêng dù số lần gọi flow bằng nhau.

**Học từ pose sau rollout.** Trong pilot huấn luyện planner riêng rồi đóng băng. Đưa **plan dự đoán** vào flow. GT chỉ xuất hiện ở target của loss. Để phân biệt sự kiện sai với timing sai, căn các nhóm GT có thứ tự tới frame sinh trong ±10% pha bằng quy hoạch động đơn điệu, dùng một frame chung cho mọi bộ phận, không tái sử dụng frame cho hai nhóm kế tiếp. Trường hợp không thể ghép có penalty bỏ sót và loss hiện diện. Không cấp quyền bỏ miễn phí mốc khó. Lấy soft-min trên các đường khả thi, chuẩn hóa theo số mốc hợp lệ, cộng loss dự đoán sự kiện thừa trên cửa sổ âm quan sát được. Với mỗi cặp, thử

~~~text
C = Huber(Δw / 0,10) + Huber(Δ(L−R) / 0,12)
  + Huber(Δvector_đích / 0,05) + góc_SO3 / (π/4)
  + Huber(Δngón_cục_bộ / 0,025) + 0,5 × lỗi_hướng_hai_đoạn_tay
L = L_CAF + λ_event × (L_ghép + L_thừa + L_tiến_giữ_rời)
          + λ_keep × L_ngoài_cửa_sổ
~~~

Huber theo norm mét sau chia scale, góc theo radian. Lỗi hướng dùng 1−cos cho hai đoạn. Trung bình từng thành phần trên tay hợp lệ. L_tiến_giữ_rời khớp ba chênh lệch khoảng cách trước–tâm–sau, thời gian giữ và vận tốc tại biên. Thêm penalty vận tốc cao ở tư thế cần giữ, không dùng cho stroke nhanh. L_thừa dùng xác suất mềm đi qua ngưỡng trong cửa sổ GT âm, có biên dung sai. L_ngoài_cửa_sổ khớp pose và vận tốc với V23 frozen trên cùng noise, mask hẹp ở xa vùng thay đổi nhằm hạn chế sửa lan. Nếu baseline sai ở đó, ablate λ_keep=0. Nhánh FK của loss cuối giữ gradient về flow qua decoder cố định, khác nhánh feedback detach. Plan sai không sửa được bằng cách đổi nhãn GT. Theo dõi riêng lỗi plan, lỗi thực hiện khi plan đúng và khi plan sai.

**Chống co vào giữa.** Nếu model thực hiện mode trung bình dù đã có mixture, thử thay attraction theo một GT bằng so phân bố trên descriptor sự kiện ở các câu train lặp. Có đối chứng cùng bản ghi và tráo cặp. Không thưởng vô điều kiện khoảng cách giữa hai mẫu. Chỉ mở nhánh này sau khi xác nhận mô hình đơn đã cải thiện điều khiển.

## 4. Thời lượng xử lý riêng

Giữ bộ dự đoán V23 cố định ở phép thử nhân quả đầu tiên, cache P và seed để mọi nhánh sinh đúng cùng số frame. Nếu cập nhật Qwen, dùng bản text encoder frozen tạo duration và plan, vì chỉ khóa head vẫn để H_text thay đổi. Khi P khác T ở training, dùng loss sự kiện theo pha với hai mask độc lập. Không đưa trực tiếp hai chiều dài vào hàm Soft-DTW vuông hiện tại. Giữ objective CAF gốc trên nhánh train có độ dài tham chiếu cho mọi arm, thêm rollout P dự đoán đồng ngân sách, hoặc triển khai DTW chữ nhật đã kiểm thử cho **tất cả** arm.

Sau khi chọn cơ chế thực hiện, so head cũ với phân bố rời rạc trên 10–100 đơn vị theo câu và số sự kiện **dự đoán**. Khi thử duration mới, chạy planner lần đầu trên 64 ô pha cố định để đếm sự kiện, sau đó tính P và chạy lại trên M ô. Ghi thêm chi phí lượt đầu. Train bằng NLL + CDF loss, kiểm tra median, quantile 10/90 và coverage trên train giữ riêng. Báo một median xác định ở lượt chính. Tích phân thời gian cho các đoạn có thể chồng lấp, không cộng đôi hai tay đồng thời. Theo dõi số mốc cuối bị bỏ và số frame gần như đứng yên. Không kéo dài bằng lặp ảnh, cắt đuôi hay đổi FPS ở inference.

## 5. Ma trận thực nghiệm

Mọi số dưới là **thiết kế khởi đầu**, chưa phải kết quả. Bắt đầu CSL vì có tín hiệu chữ và cặp cùng câu, dùng PHOENIX để kiểm tra việc mất hẳn ca gần, How2Sign là stress test. Cả ba dùng cùng giao thức trước khi kết luận tổng quát.

| Nhánh | Kế hoạch | Loss sự kiện | Phản hồi theo sai số | Câu hỏi |
|---|---|---|---|---|
| B0 | — | — | — | V23 frozen, tái lập |
| B1 | — | — | — | Tiếp tục train cùng ngân sách có đủ không? |
| B2 | — | distance dày, không gán sự kiện | — | Chỉ tăng trọng số quan hệ thì sao? |
| E | — | có | — | Lợi ích của căn cùng frame |
| P | có | — | — | Điều kiện kế hoạch tự nó có ích không? |
| PE | có | có | — | Hai yếu tố kết hợp |
| PER | có | có | có | Hiệu ứng riêng của residual so PE |
| K | keyframe pose tự dự đoán | có | cùng ngân sách | So với neo tuyệt đối |
| N | plan hoán vị theo câu hoặc lệch 20% pha | có | có | Kiểm tra mô hình có thực sự dùng điều kiện |

B1/E/P/PE tạo thành 2×2. Các nhánh có planner dùng chung checkpoint planner, không huấn luyện lại để ưu ái PER. Thử thêm chỉ cung cấp plan GT làm trần chẩn đoán trên val riêng, không xếp hạng. Nếu trần không giúp, sửa cách thực hiện trước. Nếu trần giúp còn predicted plan thất bại, tập trung vào RQ1. Nếu B2 ngang PER, chọn B2 và thu hẹp claim.

**Ngân sách.** Chia nhóm chính xác theo câu từ train để giữ riêng 10% cho hiệu chuẩn, tránh trùng câu. Khởi tạo từ V23 từng tập, đóng băng codec, duration và backbone ở pilot, huấn luyện adapter và head motion với cùng giới hạn tham số. B1 cũng có adapter cùng kích thước. Batch hiệu dụng 12, hai draw train, 600 update, AdamW, thử LR 3×10⁻⁵ và 10⁻⁴, λ_event 0,05 hoặc 0,15, λ_keep 0,02. Tối đa bốn cấu hình/arm, ngân sách tương đương cho regularization ở control, log số giờ GPU, peak VRAM và thời gian sinh. Kiểm tra sau 200, 400, 600, báo checkpoint cuối pilot. Nếu ổn, xác nhận từ cùng init trên 1.200 update, seed 0/1/2 rồi năm seed 0–4 cho bảng chính. Không dùng các draw inference làm seed training. Giữ cùng sampler, batch order, noise theo ID, LPA, feedback gốc, reader và lịch LR. Trước mở rộng cần truy nguồn đầy đủ cấu hình Stage 4 vì checkpoint không lưu mọi trọng số loss.

## 6. Cách chấm và điều kiện đi tiếp

- **Khóa trước khi chạy.** Endpoint chính của RQ2 là F1 theo sự kiện và lỗi năm đầu ngón trong hệ tọa độ gốc cổ (neck) trên đường DTW của thân. Tính F1 theo loại rồi macro các loại đủ hỗ trợ. Ghép một-một cùng loại, cùng bên và đích, tâm lệch ≤10% pha bằng matching chi phí nhỏ nhất, đếm đầy đủ FP/FN. Báo riêng độ chính xác hình học trên TP, độ dài giữ, thứ tự, sự kiện cuối và tỷ lệ bỏ sót ở mỗi ngưỡng. Đánh giá thêm 5% và 15% pha. Bỏ cửa sổ không quan sát được cho cả prediction và GT khi chấm masked, báo mẫu số.
- **Benchmark.** SOKE Body, Hand, All, PA và PA-UA riêng, DTW/cm mỗi bước, cùng đường thân cho tay, lỗi theo pha và thời gian thực. Báo cả Δ với V23 lẫn B1, đồng thời đối chiếu V22 trên How2Sign nếu phục hồi được. Theo dõi wrist XYZ, khuỷu, góc palm, ngón, độ mở cái–trỏ, flexion PIP, vector hai tay, ngón–mặt, tay thấp, phân bố thời lượng, trễ hai bên, tốc độ, gia tốc, jerk và mặt. Đo xuyên mesh trên mẫu, kiểm tra contact bằng khoảng cách bề mặt và người ký. Báo hành vi theo độ dài GT, độ phủ câu train và tỷ lệ thiếu dữ liệu.
- **Ngưỡng sàng lọc đề xuất.** Ở cùng P, cần tăng ≥5 điểm phần trăm F1 sự kiện và giảm ≥3% lỗi đầu ngón trong hệ tọa độ gốc cổ ở CSL so với cả B0 và B1, không tăng FP quá 2 điểm trên clip âm, không làm xấu góc và lỗi ngón cục bộ quá 2%. Nếu kết quả chỉ đến từ ca nghỉ, dừng. Khi xác nhận, cần CI của cả hai hiệu ứng chính loại 0 đúng hướng. Muốn tuyên bố vượt CAF về quantitative, phải giảm cả Body và Hand tích lũy **và** mỗi bước, có bảng từng tập. Nếu chỉ thắng một mặt, báo đánh đổi cụ thể.
- **Không đổi chất lượng lấy độ dài.** Khi bật duration mới, yêu cầu MAE và tỷ lệ thiếu >20% giảm, tỷ lệ dư >20% không tăng quá 1 điểm, các nhóm ngắn/dài tiến gần 1, không tăng freeze cuối clip hoặc mất sự kiện cuối. Đặt mục tiêu ΣP/ΣT trong [0,97, 1,03]. Cấm oracle length và best-of-N trong bảng chính. Chạy đối chứng cắt, nén, co, lặp frame cuối, trễ một tay và tráo chữ. Loại cách chấm chọn chuỗi phá hỏng làm tốt nhất. Kiểm tra RMS và tốc độ mỗi bên tiến gần GT mà không tăng jitter, FP hoặc làm giảm mức hiểu.
- **Kiểm định.** So paired cùng ID, bootstrap 10.000 lần theo cụm câu, lặp phân cấp theo seed, kiểm tra độ nhạy theo signer/video nguồn khi có ID đáng tin. Với F1 tính lại cả confusion trong từng lần resample. Dùng Holm cho hai endpoint chính trên các tập đã định, công bố cả hiệu ứng và CI. Kết quả còn lại là thăm dò. Chỉ xem test sau khi khóa phương án, có yêu cầu rõ và theo [giao thức repo](../experiment_protocol.md).

## 7. Ký có hiểu được không?

Thiết kế chấm mù với người Điếc thành thạo đúng ngôn ngữ đích, có trả công, đồng thuận và quyền rút lui. Kiểm tra quyền sử dụng dữ liệu trước khi chia sẻ, không gửi clip ra ngoài trong audit. Pilot đề xuất 30 câu mỗi ngôn ngữ, tối thiểu ba đánh giá độc lập mỗi clip, dùng phương sai pilot để tính cỡ mẫu xác nhận. Lấy ngẫu nhiên phân tầng độ dài và tương tác, thêm tập lỗi khó báo riêng. Không chọn theo phương pháp nào thắng.

Lượt 1 không cho xem chữ. Một người chỉ thấy một phương án của một câu, thứ tự cân bằng giữa GT render, B0, B1 và ứng viên. Ghi lại nghĩa bằng ngôn ngữ phù hợp, hai người đọc độc lập mã hóa đơn vị nghĩa đúng, thiếu và thêm, đặc biệt nội dung cuối. Lượt 2 chấm cặp A/B đã che tên, cho phép hòa và cả hai sai. Hỏi riêng vị trí, vai trò hai tay, hướng, ngón, mặt, tính tự nhiên và khả năng hiểu. Có mẫu GT fit để phát hiện trần do avatar. Ghi độ đồng thuận, CI theo câu và người đánh giá. Nếu người ký không hiểu tốt hơn hoặc nội dung sai tăng, không công bố cải thiện signing dù bảng hình học tốt lên.
