# Đánh giá, so sánh công bằng và render

Tab 0 dùng [bảng đối thủ và hướng dẫn đo cùng dự đoán](../../../../docs/slp_research/BENCHMARKS.md) và [compare_val.py](../scripts/compare_val.py) cho DTW-JPE Body, Hands, SiCLIP R@1 và PA. Xem video là một điều kiện riêng. Không đổi tiêu chí theo BLEU hay bộ đọc gloss.

## Xác định bảng nào trả lời câu hỏi nào

| Bảng | Quy tắc |
|---|---|
| Phát triển | Cả hệ trên validation, chỉ text, tự sinh độ dài. Dùng cùng phiên bản dữ liệu và scorer, ID và quy tắc chọn cấu hình. Dòng chung cho cả ba bộ phải có cùng công thức, chỉ rõ khác biệt nếu có |
| Chẩn đoán | Độ dài V23, GT, oracle, tráo câu, thay một tầng, co giãn hay căn DTW. Ghi rõ thông tin dùng thêm và điều phép thử cho biết |
| Bài báo | Tách số test công bố, bản chính thức chạy lại, bản tự triển khai và Ours. Tách đơn ngữ, pretrain đa ngữ, retrieval, keyframes và giám sát bổ sung. Chỉ claim theo đúng cột, bộ dữ liệu và giao thức đã xác minh |

- Đọc lại bản gốc và mã nếu có khi chốt bảng. Với [SEEL](https://arxiv.org/html/2611.33588v1#S4) và [MaDiS](https://arxiv.org/html/2601.19577#S4), kiểm tra DTW-JPE và SiCLIP R@1. Với [SignNMFlow](https://arxiv.org/html/2609.33339v1#S4), tách bản đơn ngữ và -M, DTW-JPE, DTW-PA-JPE và back-translation. Rà thêm công trình mới trước claim SOTA. Ghi rõ thiếu thông tin ở đâu. Số công bố trên test không tạo được ngưỡng thắng trên validation.
- Đối chiếu nguồn pose, split, FPS, lọc/crop, tập clip, cách sinh độ dài, khớp, root/wrist, aggregation, PA, bộ chấm ngữ nghĩa và cách lấy mẫu negative. Cùng nguồn pose chưa xác nhận cùng tiền xử lý. Kiểm tra riêng How2Sign với [SOKE](https://arxiv.org/html/2411.17799v1) và `configs/data/how2sign_smplx_soke.yaml`. Giữ riêng All nếu định nghĩa khác. Không đồng nhất điểm Uni-Sign chọn câu, BLEU, SiCLIP R@1 hay khoảng cách Fréchet.
- Dòng text-only không dùng độ dài GT, người ký đích, gloss, keyframe tham chiếu hay chọn mẫu bằng GT lúc sinh. Kiểm tra planner, cache và tài nguyên sinh từ train. Công bố tài nguyên ngoài, tra cứu, pretrain, nhãn dùng để lựa chọn và nhãn chỉ để chẩn đoán. Không chọn lát cắt tốt nhất sau khi biết kết quả.
- Mã chấm báo cáo ở `src/slp/evaluation/`. Trong `docs/caf_sign_improve/audit/score.py`, kiểm tra trực tiếp đối số `frames`. Cờ `own` chọn kế hoạch, `ownlength` chọn độ dài tự sinh. Kiểm tra đường sinh thật qua `scripts/run.py` trước khi nhận một ứng viên. Ghi cả tổng tỉ lệ độ dài và phân bố theo nhóm câu dài/ngắn.
- So theo ID, kiểm tra thiếu, trùng và cách mã hóa tên. Không điền dự đoán thiếu bằng GT, clip khác hoặc số 0. Báo tỷ lệ phủ và nếu cần dùng giao ID cố định cho bảng phụ. Kiểm tra tệp cache theo checkpoint, code, dữ liệu và cấu hình. Lưu đường dẫn hoặc hash để không nhầm bản cùng tên.

## Định lượng phải đi cùng quan sát

Với các run validation kế thừa Residual, dùng [check_val.py](../scripts/check_val.py) theo [hướng dẫn kiểm tra](../../../../docs/slp_research/RESIDUAL.md) để so ID và phát hiện dự đoán trùng trước khi tổng hợp nhiều seed.

1. Đọc từng cột Body, Hand, nội dung theo đúng câu, độ dài và tính tự nhiên. Theo câu hỏi, thêm độ đa dạng, biên độ giữa clip, nhịp, hình tay, hướng lòng bàn tay, phối hợp hai tay hoặc biểu cảm. Xem cả đầu và cuối clip. Báo shrinkage và các đánh đổi, tránh một tổng điểm gom tùy ý.
2. Kiểm tra bộ đo bằng đối chứng phù hợp như tư thế tĩnh, câu bị tráo có độ dài gần nhau, motion thật và nếu có thì người khác ký cùng câu. So mức độ phân biệt thay vì giả định điểm cao là ký đúng. Xem [known-content controls](https://arxiv.org/abs/2612.41070), [collapse](https://arxiv.org/abs/2606.01643v3) và [đánh giá pose với người xem](https://aclanthology.org/2025.wmt-1.4/).
3. Trước khi xem điểm, khóa tập ID phân tầng theo độ dài, thêm nhóm khó có lý do. Giữ bộ cố định để xem tiến bộ và một bộ mới để kiểm tra khi chốt. Cùng camera, FPS, tỉ lệ, avatar, cận tay và tốc độ gốc. Xáo A/B, che tên mô hình, ghi nhận độc lập rồi mới mở khóa. Xem GT riêng hoặc cột tham chiếu để chẩn đoán. Clip căn DTW chỉ hỗ trợ soi tư thế. Thêm ví dụ tốt, trung vị và tệ bằng quy tắc công khai, tách khỏi mẫu ngẫu nhiên.
4. Ghi ID, timestamp, lỗi mới và lỗi đã sửa. Kiểm tra tay thuận và tay còn lại, vị trí so với mặt/thân, phối hợp, dừng/giật, ngón, biểu cảm và lỗi sai nội dung. Video do nhóm tự xem là đánh giá kỹ thuật. Claim về hiểu câu cần người biết đúng ngôn ngữ ký hiệu, quy trình mù, tiêu chí và độ nhất quán người chấm. Chỉ tổ chức nghiên cứu người xem khi được phép.

### Tiện ích render theo cặp

Từ gốc repo, hai thư mục run validation có `meta.json` và `predictions.npz` theo tên clip. Mặc định chỉ tạo manifest và mẫu phiếu. Thêm `--render` để sinh MP4 bằng CPU, `--reference` để thêm GT. Chọn tên đầu ra mới. Ví dụ với biến môi trường trỏ tới hai run.

```bash
python .claude/skills/slp-research/scripts/panel.py how2sign "$RUN_A" "$RUN_B" --name paired_h2s_v1 --seed 20261227 --per-bin 3 --render
```

Ba nhóm theo thời lượng. Gửi riêng thư mục `outputs/slp_review/<name>/blind/` cho người chấm khi được phép. Giữ `key.json` riêng. Mẫu CAF cũ dùng `caf:<tên_artifact>` thay đường dẫn run, chỉ cho chẩn đoán do lưu theo thứ tự. Không dùng tool này để chấm metric.

## Trước khi kết luận

Lập bảng claim → hàng đối chứng → seed và độ bất định → video → giới hạn. So sánh giá trị ở độ chính xác công bố, không suy diễn ý nghĩa thống kê từ số paper đã làm tròn. Đóng băng cấu hình, checkpoint, script tái tạo bảng, ID và kế hoạch seed trước test. Phải có phép rõ ràng cho lần test mới và tuân thủ quy tắc repo. Không dùng test để chọn seed, điều chỉnh hay đổi phương pháp.
