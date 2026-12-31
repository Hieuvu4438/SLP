# Một quyết định thí nghiệm tại một thời điểm

Chỉ áp dụng cho `outputs/residual/runner.py` của tab 0. Đọc [quy trình nhóm](lab/WORKFLOW.md). Giới hạn một lượt áp dụng cho mỗi lần gọi runner. Chương trình nghiên cứu đi qua nhiều lượt và nhiều hướng, không còn hạn 03 giờ 05 hay hạn tổng cộng một pilot. Sau mỗi phản biện, kết quả và quyết định, Claude chủ động mở phiếu tiếp có căn cứ theo [ACTIVE](lab/ACTIVE). Không xếp hàng loạt biến thể phụ thuộc. AGY có một tiến trình GPU riêng theo [nhiệm vụ độc lập](lab/INDEPENDENT.md). Claude xem VRAM thực và mức dự trù của AGY trước khi chạy. Không mở test.

## Trước khi train

1. Xem `python -B outputs/residual/runner.py show`, PID, lịch sử và trạng thái. Lệnh `run` cũ đã ngừng hoạt động. Không ghi tay vào `jobs.jsonl` hay `state.jsonl`. Không khôi phục `deferred.jsonl` hoặc khởi động `follow.py`. Một tiến trình GPU của nhánh. Kiểm tra tài nguyên và mã thay đổi.
2. Theo [thẩm định phương pháp](DESIGN.md), ghi vào một tệp Markdown bằng chứng đo trực tiếp, hai dự báo phân biệt, phép thử rẻ đã làm, hai thiết kế trên giấy và đối chứng đơn giản, nguồn paper gần nhất và phản chứng novelty, kiến trúc train/inference, chi phí, nhận xét reviewer, ablation và điều kiện bác bỏ. Ghi vì sao các biên hợp lý từ độ dao động nền, tiêu chí hội tụ, cách xem render và các ca khó. Không mở pilot nếu chưa có lý do khoa học. Nếu cơ chế đã sai, ghi phán quyết và chuyển giả thuyết.
3. Tạo phiếu YAML riêng. Ví dụ sau minh họa kiểu dữ liệu với tên giả và ngưỡng minh họa, **không phải cấu hình được duyệt**. Thay bằng quyết định từ số nền. Tên bộ là `phoenix`, `csl`, `how2sign`.

```yaml
id: example_mechanism_csl_s0
method: example_method
corpus: csl
seed: 0
control: outputs/runs/report_residual_val/articulator_flow/seed0_20261226-004722-259527
evidence: docs/slp_research/REVIEW_29.md
design:
  question: Câu hỏi nghiên cứu giải thích hiện tượng nào
  intuition: Vì sao cơ chế này giải quyết giả định sai của baseline
  core_change: Thay đổi phương trình hoặc luồng thông tin gì ở train và inference
  closest_work: Bài gần nhất kèm link và mục đã đọc
  novelty: Phần thật sự khác sau khi loại yếu tố đã biết
  simple_control: Phiên bản đơn giản nhất đủ mạnh và công bằng
  decisive_ablation: Thay lõi bằng khối chuẩn cùng năng lực, kết quả nào khiến rút claim
hypothesis: Nêu cơ chế và dự báo đã có bằng chứng
alternative: Giải thích đối nghịch mạnh nhất
discriminator: Phép can thiệp và dự báo khác nhau ở đâu
stop_if: Dấu hiệu bác bỏ và hướng chuyển
render_risk: Lỗi mới có thể xuất hiện ở tay và thân
min_gain: {body: 0.00, hands: 0.06, siclip: 0.00}
panel_seed: 20261229
per_bin: 3
gpu_hours: 1.5
overrides: []
```

`min_gain` dùng quy ước **dương là tốt** cho cả ba. Body và Hands lấy đối chứng trừ pilot ở đơn vị DTW gốc. SiCLIP lấy pilot trừ đối chứng theo điểm phần trăm. Tối thiểu một ngưỡng dương. Số âm chỉ để mô tả biên không suy giảm đã có căn cứ từ nhiễu. Mất điểm rõ rệt, lỗi video hoặc sai cơ chế vẫn bị loại bất kể kết quả tự động. `gpu_hours` là dự toán, không phải lệnh kill. `overrides` là danh sách chuỗi dạng `method.train.xxx=...`. Cấu hình khác dùng mặc định của method.

## Kiểm và chạy

### Phân biệt loại lượt khi đi qua nhiều vòng

Trường YAML `purpose` tùy chọn. Nếu bỏ qua, runner áp dụng `candidate` như trước. Mọi loại đều dùng một seed, một lượt val, giữ phiếu và quyết định. Khi khởi chạy, `plan.json` lưu mã ACTIVE và nội dung bàn giao hai phía đã có dưới `lab.messages`. Phần chưa có phải ghi là chưa kiểm, không suy ra đồng thuận.

| purpose | Đối chứng và ý nghĩa |
|---|---|
| `candidate` | Pilot hoặc xác nhận cùng seed. `min_gain` đo mức tốt hơn của ứng viên so với đối chứng |
| `ablation` | `control` là full đã có, run mới là bản bỏ/thay lõi học lại cùng seed. `screen` đảo chiều để đo mức tốt hơn của full so với bản rút gọn. Tệp comparison vẫn ghi số theo thứ tự gốc. Mục đích là kiểm giả thuyết về lõi. Không dùng để tự nâng cấp ứng viên |
| `baseline` | Chỉ dựng mốc còn thiếu cho seed mới. Đặt `min_gain: null`, dùng `control` cùng bộ làm mốc kiểm dữ liệu, có thể khác seed. Dùng bản tái hiện đúng recipe ở folder kế thừa, bảo toàn baseline gốc. Kiểm log, artifact, ID và ghi decision. Không chạy screen hay so khác seed để kết luận. Dùng đầu ra này làm control cho ứng viên cùng seed sau đó |

Cho seed lặp hoặc ablation có cùng thiết kế, dẫn chiếu review gốc và xác minh phần đổi. Giữ danh sách seed đã khóa kể cả khi một seed kém, kết luận trên toàn bộ danh sách. Lệnh screen cho từng seed chỉ là kiểm tra số, tránh loại có chọn lọc những seed không đạt.

Đặt `PLAN` là đường dẫn YAML thật, `ID` đúng trường id của phiếu. Dùng Python mặc định từ gốc repo. Lệnh `check` chỉ kiểm tra. Runner [kiểm phiếu](../../.claude/skills/slp-research/scripts/reviewed_pilot.py) và xác nhận toàn bộ ID, split, seed, dự đoán hợp lệ của đối chứng. Trước pilot đối chiếu thêm nguồn seed train, độ dài, commit và dữ liệu thực. Các kiểm tra tự động không đánh giá được nội dung khoa học.

```bash
python -B outputs/residual/runner.py check "$PLAN"
```

Khi đã qua phản biện, phiếu hợp lệ và sẵn sàng chạy, kiểm tra nội dung `outputs/residual/STOP`. Claude được tự chuyển **đúng cờ dừng chuyển việc 29/12 lúc 20 giờ 59** sang `outputs/slp_research/review_20261229_205901/STOP.applied` bằng `mv -n`. Giữ nguyên mọi cờ dừng khác của người dùng. Chạy đúng một lệnh dưới đây. Runner tự lập lệnh `scripts/run.py` cho một seed val, chụp lại phiếu, tài liệu, config và ID của panel vào `outputs/residual/reviews/<id>/`, bảo vệ log và thoát sau job. Không chạy lại trực tiếp bằng đường khác.

```bash
python -B outputs/residual/runner.py pilot "$PLAN"
```

## Sau lượt chạy

- Kiểm tra exit code và trạng thái `done` của job. Nếu lỗi, lưu nguyên log, ghi lý do kỹ thuật và cách khắc phục. Không xếp thành bằng chứng bác giả thuyết. Với PID mất giữa chừng, kiểm tra tiến trình con và checkpoint trước khi phục hồi trạng thái.
- [Chấm đủ ba cột](BENCHMARKS.md) từ hai thư mục run với đối chứng trước, lưu đúng `outputs/residual/reviews/<id>/comparison.json`. Lệnh dưới đây dùng ngưỡng được lưu trước train. Mã 1 là trượt ít nhất một ngưỡng, mã 2 là lỗi bằng chứng. Mã 0 chỉ xác nhận sàng lọc số học.

```bash
python -B outputs/residual/runner.py screen "$ID"
```

- [Render A/B](../../.claude/skills/slp-research/references/evaluation.md) bằng đúng `panel_seed`, `per_bin`, cùng bộ và thứ tự CONTROL, PILOT. Xem video tốc độ gốc, thân và cận tay. Ghi nhận xét mù rồi đối chiếu `key.json` với ID đã khóa trong `plan.json`. Nếu chỉ xem dải khung, ghi rõ giới hạn này, chưa kết luận về chuyển động liên tục. Báo cả ca thua, lý do thay đổi điểm, CI và biến thiên seed. Không diễn giải ngữ nghĩa nếu không đủ năng lực.
- Ghi `outputs/residual/reviews/<id>/decision.md` với hai kết luận tách biệt về giá trị phương pháp và kết quả. Dẫn chứng bằng đối chứng, ablation, số, render, chi phí và đúng một bước tiếp. Cập nhật [STATE](STATE.md). Phiếu thiếu quyết định sẽ chặn lượt sau. Không dùng seed mới để cứu một kết quả âm, không nới ngưỡng hồi tố.

Sau khi ghi biên bản mù, dùng [verify_panel.py](../../.claude/skills/slp-research/scripts/verify_panel.py) để so hash nguồn với bảng điểm và kiểm ID, số khung, FPS của video do panel.py tạo. Đặt `PANEL` là thư mục chứa `key.json`. Kết quả kiểm tệp không tự đánh giá chất lượng ký hiệu.

```bash
python -B .claude/skills/slp-research/scripts/verify_panel.py "$PANEL" "outputs/residual/reviews/$ID/comparison.json" --plan "outputs/residual/reviews/$ID/plan.json"
```
