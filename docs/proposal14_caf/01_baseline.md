# 01 · CAF-Sign đang đạt gì?

## Phiên bản thực sự được kiểm tra

Chọn V23 Stage 4 vì có đủ ba checkpoint theo corpus và báo cáo CFG 1.0 đồng nhất. [Metadata và SHA-256](evidence/verify.log) xác nhận codec V20 CA-GET ArmChain, stride 4, bốn luồng 32 chiều. Qwen3-0.6B dùng full transformer, đích x1, GP ℓ = 1,15, lexical phase và proprioceptive feedback bật, adaptive anchors tắt, uniform tắt. Dùng 6 bước, CFG 1, seed và draw bằng 0. Step lưu lần lượt 800/2.400/1.200 theo PHOENIX/CSL/How2Sign. Ba checkpoint không chứa decoder riêng. Không suy diễn mọi cờ train từ cấu hình mẫu [V2.0](../../methods/chereme_anchor_flow/docs/04_method_caf_sign_v2_vi.md).

[Bundle](../../methods/chereme_anchor_flow/method.py) dự đoán số đơn vị từ token chữ và ngôn ngữ, làm tròn và giới hạn 10–100, rồi giải mã thành 40–400 frame. ID clip dùng để tạo seed ổn định. Đầu vào sinh chính không có pose, gloss hay độ dài thật. Nếu chạy wrapper mà thiếu bundle, nhánh smoke có thể trả pose trung bình. YAML mặc định còn để CFG 1,25. Vì thế dùng bundle thực được đóng gói trong thư mục tạm và đặt CFG tường minh.

## Bảng nội bộ trên validation

[Ảnh chụp các JSON cũ](evidence/history.csv), cùng CFG 1.0, một lần đánh giá mỗi cấu hình. Body, Hand, All là DTW-JPE cộng dồn theo repo, thấp tốt. Speed là tỷ lệ tốc độ Hand sau lọc, đích gần 1. Same4 là % 25 mốc tìm được đủ bốn tiêu chí trong cửa sổ, trên 150 clip. R@1 theo release, đơn vị %. Dấu khác phiên bản có thể đi cùng thay đổi training, seed và thời điểm dừng.

| Tập | Bản | Body | Hand | All | Speed | Same4 | R@1 |
|---|---|---:|---:|---:|---:|---:|---:|
| PHOENIX | V20 | 4,681 | 6,127 | 6,192 | 0,837 | 31,57 | 51,45 |
| | V20c | 4,701 | 6,209 | 6,239 | 0,827 | 30,03 | 71,68 |
| | V22 | 4,725 | 6,177 | 6,259 | 0,820 | 31,81 | 78,61 |
| | V23 | 4,696 | 6,184 | 6,235 | 0,841 | 31,41 | 75,53 |
| CSL | V20c | 5,445 | 7,314 | 7,350 | 0,840 | 19,71 | 46,61 |
| | V22 | 5,326 | 6,990 | 7,174 | 0,824 | 26,59 | 51,35 |
| | V23 | 5,273 | 6,976 | 7,107 | 0,847 | 26,96 | 48,75 |
| How2Sign | V22 | 6,388 | 8,985 | 8,522 | 0,872 | 18,40 | 36,70 |
| | V23 | 6,448 | 9,121 | 8,579 | 0,924 | 18,35 | 35,89 |

- **CSL** có tiến bộ nhất quán về ba lỗi tích lũy. So với V22, Body giảm khoảng 0,99%, Hand giảm 0,20%, R@1 giảm 2,60 điểm phần trăm. Chưa có nhiều seed để diễn giải chênh lệch nhỏ.
- **PHOENIX** có đánh đổi. V20 tốt hơn V23 về Body và Hand nhưng thấp hơn rõ về truy hồi release. V22 có R@1 cao nhất trong nhóm này.
- **How2Sign** nên giữ V22 làm mốc bắt buộc. V23 kéo tốc độ gần GT hơn nhưng Body, Hand, All và R@1 đều xấu đi. Tại thời điểm kiểm kê chỉ thấy JSON V22 How2Sign, chưa thấy trọng số Stage 4 tương ứng. Chưa thể kiểm định paired V22–V23 trên tập này.
- CFG 1,2 của V23 không giảm đồng thời Body và Hand ở PHOENIX hoặc CSL. Chưa có cùng bảng V23 CFG 1,2 How2Sign. Không chọn CFG riêng theo chỉ số thắng.

**Kiểm tra độc lập.** Sinh lại toàn bộ 519 + 1.077 + 1.722 clip. Chênh lệch trung bình tuyệt đối từng ô Body/Hand so JSON đều dưới 0,001. Tỷ lệ tổng frame trùng. Đã đối chiếu thêm với FK và scorer chung trên một clip mỗi tập. All, PA, Speed, Same4, độ đa dạng hai draw và R@1 trong bảng lịch sử chưa được chạy lại. [Chi tiết](06_reproduction.md).

## So với công bố ngoài repo

Chỉ để xác định đối thủ. Cặp số là Body / Hand test do bài báo công bố. **Không lấy hiệu với val ở trên.** Khi tái lập cần khớp split, lọc clip, subsampling, chuẩn hóa, topology, cách căn, điều kiện phụ, độ dài tự dự đoán và cách gom lỗi.

| Bài và bảng | PHOENIX | CSL-Daily | How2Sign |
|---|---:|---:|---:|
| MaDiS theo [SEEL, bảng 1](https://arxiv.org/pdf/2611.33588) | 4,97 / 6,59 | 5,99 / 7,96 | 6,59 / 9,45 |
| [SEEL, bảng 1](https://arxiv.org/pdf/2611.33588) | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| [SignNMFlow, hàng đơn ngữ, bảng 1–2](https://arxiv.org/pdf/2609.33339) | 4,37 / 5,57 | 5,73 / 7,43 | 6,76 / 9,72 |

All của [scorer](../../src/slp/evaluation/metrics.py) dùng tập khớp đầy đủ do FK trả về. Proxy `seel_all_54_pelvis` ghép 12+21+21 trên mẫu con. Phụ lục SEEL mô tả All nhưng chưa xác nhận ánh xạ chính xác sang một trong hai cách này. PA Body khớp transform trên toàn skeleton cũng khác PA Body-UA khớp trên 12 khớp. Không hoán đổi các cột.

## Review kỹ thuật và rủi ro diễn giải

| Vị trí kiểm tra | Quan sát | Hệ quả thực nghiệm |
|---|---|---|
| [train.py](../../methods/chereme_anchor_flow/train.py), _build_cache_for_split, _decode_s2, _eval_val | Cache và rollout Stage 4 lấy frame chẵn. Validation nội bộ dùng mask tham chiếu cho tối đa 192 clip, tối ưu DTW + 0,25 dynamics. Rollout train dùng độ dài cache có thể được biến đổi tốc độ. | Không đánh giá được hậu quả của duration head ở checkpoint selection. Kiểm tra thêm predicted-length rollout và sự kiện ngắn ở FPS gốc. |
| [flow_llm.py](../../methods/chereme_anchor_flow/flow_llm.py), CalibratedDurationField | Loss tuyến tính/log và khớp độ lệch chuẩn batch. LPA dùng tiến độ chữ đơn điệu. | Khớp độ phân tán batch chưa đảm bảo đủ thời gian cho từng câu. Trật tự chữ có thể khác thứ tự ký. |
| [objectives.py](../../methods/chereme_anchor_flow/objectives.py), chereme_bound_soft_dtw_divergence | Có cost chung cho thân, landmark, palm, ngón, hoạt động và mặt. Khi bật part auxiliary, các cost phụ tìm đường riêng. Idle dùng độ cao. | Không thể diễn giải mọi term đều ràng buộc cùng frame. Một lần đưa tay thấp cũng có thể mang nghĩa. Phải kiểm tra cùng đường và cùng thời điểm. |
| [objectives.py](../../methods/chereme_anchor_flow/objectives.py), full_orientation_energy_score_loss | Trả phần đẩy âm, chia theo độ phân tán của GT và chặn tanh. Phần hút dùng loss khác ở trainer. | Chưa có chứng minh tính strictly proper cho tổng này. Không dùng tên hàm làm bảo đảm chống co về trung bình. |
| [geometry.py](../../methods/chereme_anchor_flow/geometry.py) và [codec.py](../../methods/chereme_anchor_flow/codec.py) | Có cờ tay zero-fill ở encoder. State đóng gói 211 chiều không mang cờ này riêng tới mọi cost ngón. | Đo lại trên tay quan sát được. Khi sửa loss, tách độ tin cậy ngón khỏi trạng thái cánh tay đang nghỉ. |
| [diagnostics.py](../../methods/chereme_anchor_flow/diagnostics.py) | Palm cũ chỉ dùng pháp tuyến. Same4 lấy min trong ±12% pha, cho phép tái dùng cùng frame. “Wrist amplitude” cũ dùng bảy vector landmark. | Cần thêm SO(3), RMS wrist–neck, sự kiện có precision/recall và lỗi ngón trên cùng path. |
| [Audit SiCLIP nội bộ](../../methods/motion_alignment/sign_binding/proposal12_sign_binding/01_evaluator.md) | Mask release có vấn đề theo trục batch trong phép thử hoán vị. | Giữ cột release để đối chiếu lịch sử. Báo thêm hai chiều, permutation, mask đúng và đánh giá người ký. Chưa suy rộng kết quả audit sang code riêng của tác giả khác. |

**Kết luận review.** CAF là nền tảng thực nghiệm mạnh trong repo. Đóng góp thuyết phục nhất tiếp theo cần giải thích được vì sao quỹ đạo vẫn đi qua vùng giữa, dù biên độ toàn clip đã tăng. [Thử nghiệm phân tách](02_diagnosis.md) kiểm tra chính điểm này.
