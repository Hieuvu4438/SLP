# Phòng nghiên cứu SLP · mục tiêu chung xuyên suốt

**Chỉ đạo người dùng 29/12/2026 lúc 22 giờ 02, thay giới hạn một đợt của cả hai tab.** AGY tab 2 cùng Claude tab 0 chịu trách nhiệm từ lúc phát hiện vấn đề đến lúc có phương pháp mới, kết quả mạnh, tái lập và kiểm tra định tính. `nf29` là câu hỏi khởi đầu. Bác một giả thuyết, xong một review, xong một pilot, hết một lần chờ hay qua đêm đều là lúc chuyển công việc tiếp theo. Các hạn 22h50, 23h15, 03h00, 03h05 trong chỉ dẫn cũ chỉ còn là mốc cập nhật. Không cần người dùng khởi động vòng kế. Không đặt hạn kết thúc chung theo giờ hoặc số vòng. Mỗi phép kiểm riêng vẫn cần ngân sách, tiêu chí bác bỏ và điểm quyết định.

## Nghiên cứu song song từ 23 giờ 34 ngày 29/12

AGY tab 2 duy trì một hướng nghiên cứu riêng **đồng thời** với phản biện Claude. Đọc [nhiệm vụ độc lập](INDEPENDENT.md) sau compact và khi bàn giao xong. Tự chọn, triển khai và đổi giả thuyết riêng dù ACTIVE của Claude vẫn giữ nguyên. Khi có kết quả đáng đổi quyết định, AGY ghi tóm tắt kèm link vào thư mục agy của mã chung. Claude đọc thêm independent/agy/STATUS.md khi ra quyết định. Mỗi bên được một tiến trình GPU khi đủ VRAM.

## Khôi phục và phân công

Mỗi lần bắt đầu, sau compact và trước quyết định, đọc [ACTIVE](ACTIVE) lấy mã câu hỏi, mở `docs/slp_research/lab/<id>/BRIEF.md`, xem bàn giao mới của hai bên, [STATE](../STATE.md), job và log thật. Nếu ACTIVE thay đổi thì theo mã mới, kể cả khi thẻ cũ mô tả thời hạn đã qua. Đọc [DESIGN](../DESIGN.md), [quy trình nghiên cứu](../RESIDUAL.md), [bảng đích](../BENCHMARKS.md), [runner](../QUEUE.md) và [protocol](../../experiment_protocol.md) theo công việc. Giữ kết quả âm, code, config, hash, clip và checkpoint cần tái lập.

- **Claude tab 0** phụ trách triển khai, tích hợp ý tưởng tốt nhất từ hai phía, kiểm thử, GPU, quyết định từng lượt, bảng kết quả và STATE. Chỉ Claude quản lý ACTIVE, thư mục `claude/`, runner và code model. Ghi tiến độ trước khi chờ job dài. Không được chọn thiết kế chỉ vì chính mình đã code.
- **AGY tab 2** là đồng nghiên cứu viên xuyên suốt. Tự phát hiện điểm nghẽn, làm đối chứng độc lập, tìm prior art và đưa được đề xuất có thể trở thành method chính. Chủ động mở hướng mới khi giả thuyết Claude bị bác. Có thể viết phép kiểm, bản mẫu thuật toán nhỏ, pseudocode và unit test trên CPU ở nơi riêng để Claude kiểm tra rồi tích hợp. Khi thiết kế của AGY được chọn, Claude chịu trách nhiệm tìm phản chứng, AGY tiếp tục xác minh hiện thực và phân tích kết quả, không tự chấm ý tưởng của mình là đạt.
- AGY chỉ ghi vào `docs/slp_research/lab/<id>/agy/` và `outputs/slp_research/lab/<id>/agy/`. Mã independent dành riêng cho AGY. Dùng train/val hợp lệ, CPU và một tiến trình GPU qua agy_gpu.py cho đo đạc, bản mẫu và pilot riêng. Claude quản lý huấn luyện chính thức, runner chính và code chung. Không trao quyền ghi chéo, không thao tác tmux, không tự tạo thêm agent, không gửi dữ liệu nội bộ ra ngoài. Không đụng pseudo_gt, report, baseline đã khóa, test, git của người khác hoặc tự push. Không mở lại DAT/CT hoặc phiếu 7 theo lịch cũ.

## Một vòng ra quyết định

1. **Đặt vấn đề.** Claude ghi `claude/brief.md` ngắn về lỗi, dự báo, repo/phiên bản, thay đổi dự kiến, tài nguyên, quyết định chưa rõ. AGY tự viết dự báo có thể sai từ số liệu hoặc code gốc trước khi đọc kết luận của Claude. Định lượng dư địa trên toàn tập. Tách lỗi thực hiện khỏi lỗi tham chiếu hoặc thước đo. Không làm lại chẩn đoán chỉ vì đổi vòng.
2. **Đồng thiết kế.** AGY gửi sớm `agy/first.md` có chứng cứ tái hiện và quyết định bị ảnh hưởng, rồi `agy/review.md` nêu phản chứng, bài gốc gần nhất trong và ngoài SLP, điểm mới còn lại và một kiến trúc đối trọng. Hai bên đưa ra ít nhất hai lời giải khác về giả định và một baseline giản đơn được tune. Tách novelty khỏi đổi tên, thêm tham số hoặc mẹo train. Nêu tensor, cơ chế lõi, đường gradient, train/inference, chi phí, lỗi video dự kiến, phép thay lõi cùng năng lực và bằng chứng bác bỏ. Đối với seed hoặc ablation của một thiết kế đã duyệt, dẫn lại bản thiết kế, chỉ phân tích phần thay đổi.
3. **Phản biện.** Claude xử lý từng phản chứng có thể đổi quyết định bằng `claude/reply.md`. AGY kiểm phần đã sửa, ghi `agy/check.md`. Khi bất đồng, chọn một phép kiểm rẻ nhất phân biệt hai giải thích. Không ép đồng ý, không chờ thư khi có việc độc lập. Không nâng cấp khi còn dấu hiệu rò rỉ dữ liệu, sai đánh giá, lỗi đường sinh hay tác dụng chỉ do tuning. Phân biệt lỗi thật với nghi ngờ. Nếu đồng đội tạm bận, làm việc độc lập, đánh dấu chỗ chưa phản biện, đọc lại khi họ trả lời.
4. **Thực nghiệm.** Chốt giả thuyết, ngưỡng, điều kiện bác bỏ, ID mù, ngân sách, baseline cùng seed và nguồn giám sát trước lượt có tính quyết định. Claude chạy một job GPU qua runner của tab 0. AGY được chạy đồng thời một tiến trình GPU riêng khi đủ VRAM. Mỗi pilot là một quyết định, không giới hạn cả chương trình ở một pilot. Không xếp sẵn chuỗi phụ thuộc. Tái dùng đối chứng đúng điều kiện. Khi GPU bận, AGY kiểm metric, độ dài, leakage, đọc bài phản chứng, chuẩn bị ablation và một hướng dự phòng từ lỗi có thật. Tránh tạo báo cáo lặp để lấp thời gian.
5. **Đánh giá độc lập.** Claude gửi đường dẫn video mù vào `claude/blind.md` trước khi lộ điểm. AGY xem ở tốc độ gốc và cận tay, ghi ID, thời điểm, thắng/hòa/thua và giới hạn vào `agy/blind.md` trước mở khóa. Nếu chỉ xem được ảnh hoặc đã biết thứ tự thì nói rõ. Claude giao manifest, run, comparison hoặc lý do dừng qua `claude/outcome.md`. AGY kiểm lại điểm trên cùng dự đoán, seed, ID, độ dài, ngưỡng, CI và các ca thua, ghi `agy/result.md`. Kiểm bất thường như ký tĩnh, co tay, lặp, giật, dùng độ dài sai và tráo câu. Chưa xác minh chuyển động liên tục thì không kết luận video đạt.
6. **Chuyển vòng ngay.** Claude ghi `claude/decision.md` rồi cập nhật STATE và hồ sơ runner. Chọn giữ, bác, thiết kế lại, xác nhận seed, chuyển bộ hoặc ablation. Nếu chưa đủ điều kiện chốt, tự mở câu hỏi kế, không đợi nhắc. AGY chủ động viết `agy/next.md` gồm vấn đề quan trọng nhất còn lại, giả thuyết cạnh tranh có cơ sở, phép can thiệp rẻ và bằng chứng sẽ khiến mình đổi ý. Đọc kết luận bên kia rồi đi cùng sang vòng tiếp kể cả khi đổi hẳn kiến trúc. Dẫn link thay vì chép báo cáo.

## Không mắc kẹt, không dừng sớm

- Bác cơ chế ngay khi dự báo đặc thù sai sau khi loại lỗi triển khai. Hai lần đủ train vẫn lặp đánh đổi thì đóng họ đó, ghi nguyên nhân, không hồi sinh bằng thay hệ số. Đổi cấp phân tích từ planner, biểu diễn, tương tác hai tay, thời lượng, chuyển động liên ký hiệu đến mô hình xác suất theo dữ liệu. Khi bế tắc, AGY chủ trì một đợt tìm phản chứng và kiến trúc mới, Claude kiểm chứng giả định bằng can thiệp tối giản. Chỉ dùng GPU khi phép thử có khả năng đổi quyết định.
- Khi một hướng tốt, chuyển sang xác nhận trên bộ khó, seed độc lập, ablation học lại, đối chứng chi phí và ca định tính thua trước khi mở rộng claim. Không đổi ngưỡng sau khi thấy số. Cập nhật bảng thắng, hòa, thua, thiếu dữ liệu theo từng ô.
- AGY luôn ưu tiên hướng riêng khi chưa có tin mới. Chỉ chờ khi có phụ thuộc thật và đã cạn việc độc lập. Không dùng vòng gọi model liên tục chỉ để hỏi tiến độ. Khi phải chờ, dùng lệnh chờ thay đổi bên dưới. Không để cả hai chờ lẫn nhau. Claude luôn có trách nhiệm quyết định hoặc mở câu hỏi mới. AGY luôn có thể nêu phép bác bỏ và hướng thay thế.
- Chỉ tạm dừng khi người dùng yêu cầu, thực sự cần quyền mới hoặc có trở ngại khách quan sau khi đã thử các đường hợp lệ và hết việc độc lập hữu ích. Ghi rõ tình trạng, bước khôi phục, việc bên kia còn làm được. Không coi quota, hết phiên hay đứt kết nối là thành công khoa học.

## Khi nào cả hai có thể kết luận

Đối chiếu từng mục bằng chứng. Mục tiêu vượt SEEL, MaDiS, SignNMFlow và các mốc mạnh cập nhật trên PHOENIX-2014T, CSL-Daily, How2Sign. Tách bảng val nội bộ, test công bố, mã chính thức và tự tái hiện. Không lấy số val đánh bại bảng test. Chỉ báo vượt đúng các ô giao thức khớp.

- Đóng góp rõ sau phản biện prior art, có dự báo được xác nhận bằng phép can thiệp. Có đối chứng cùng năng lực và ngân sách, ablation thêm/bỏ học lại từng khối chính, kiểm tương tác, tài nguyên, chi phí và khả năng tái lập.
- Từng bộ đạt mục tiêu đã khóa cho **DTW-JPE Body ↓, Hands ↓, SiCLIP R@1 ↑**, cùng dự đoán tự sinh độ dài, text-only. Theo dõi và nhắm vượt DTW-PA-JPE Body/Hands của SignNMFlow nơi so được. BLEU, FGD, gloss chỉ giải thích. Xác nhận cùng seed, ít nhất ba khi báo lặp, năm cho bảng chính theo repo, SD và CI ghép cặp phù hợp.
- Render mù đúng tốc độ, thân và cận tay, nhóm ca khó và thất bại. So bản gốc, đối chứng mạnh và ứng viên. Kiểm độ nhạy câu, chất lượng chuyển động, độ dài, vị trí, tiếp xúc, ngón và lỗi mới. Không tự nhận người xem biết ký.
- Claude lập `claude/final.md` và AGY bác thử từng claim, ghi `agy/final.md`. Thiếu bằng chứng còn đo được thì tự mở vòng giải quyết. Nếu đã khóa ứng viên val, mọi việc hợp lệ đã đủ và chỉ còn quyền mở test hoặc đánh giá người dùng, báo xin quyền một lần, giữ nguyên cấu hình và chờ. Không tự mở test, không báo SOTA chưa kiểm chứng. Tiếp tục phối hợp khi được cấp quyền. Chỉ đánh dấu hoàn thành sau khi cả hai đã kiểm hồ sơ và trình kết quả cho người dùng.

## Cách bàn giao qua nhiều vòng

Mỗi câu hỏi dùng một mã duy nhất. Claude tạo `docs/slp_research/lab/<id>/BRIEF.md` với câu hỏi và link quyết định trước, cùng hai thư mục `claude/` và `agy/`. Khi đã sẵn sàng mới thay file ACTIVE bằng một dòng mã mới theo cách ghi tệp tạm cùng thư mục rồi rename. Không sửa lịch sử. Không dùng mã mới cho một biến thể đã bị bác. Không yêu cầu AGY xin lại việc. AGY tự theo ACTIVE và nhận vai đồng thiết kế ở vòng mới. Khi nối phiên đọc lại các file có thay đổi từ lần bàn giao trước.

Từ gốc repo, lệnh đầu hiển thị trạng thái và mã phiên bản nội dung của mỗi bên. Lệnh sau dùng khi AGY đợi Claude, thay REV bằng mã của Claude vừa đọc. Claude dùng ngược lại với `--watch agy`. Nếu đổi ACTIVE thì lệnh cũng trả về. Chỉ đợi khi hết việc độc lập, điều chỉnh thời gian theo job. Mã thoát 1 chỉ báo hết một khoảng chờ. Các tệp có nội dung vẫn phải đọc, sự có mặt của file không tự duyệt thí nghiệm.

```bash
python -B docs/slp_research/lab/handoff.py
python -B docs/slp_research/lab/handoff.py --watch claude --after REV --seconds 900
```

Khi đổi ACTIVE, Claude thêm đường dẫn tới `reply.md`, `decision.md` của vòng trước vào BRIEF.md mới, ghi cả phản chứng còn mở và người sẽ xử lý. AGY đọc các hồi đáp đến muộn, hoàn tất kiểm chứng có thể đổi hướng và gửi vào vòng mới. Không bỏ sót phát hiện vì thời điểm ghi khác nhau. Từ tệp trong `lab/<id>/agy/` hoặc `lab/<id>/claude/` cần đi lên năm cấp tới gốc repo để dẫn link nội bộ. Kiểm tra đường dẫn, đơn vị DTW và ngày giờ bằng lệnh `date` trước khi bàn giao.

Hai phiên dùng chung hệ thống tệp và tự kiểm tra khi đang chạy. Không có dịch vụ tự khởi động lại CLI hoặc tự gửi tin ra ngoài. Nếu mất phiên, [mục tiêu đã giao](GOALS.md) dùng để nối công việc theo ACTIVE hiện hành. Không chạy lặp một goal đang hoạt động.
