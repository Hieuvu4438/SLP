# 01 · A4 trên PHOENIX và khoảng cách tới SEEL

**Kết luận thực nghiệm ngày 17/12/2026.** Điểm nghẽn lớn nhất quan sát được ở quá trình tạo quỹ đạo từ chữ và nhiễu. Codec tái tạo đúng thời gian khi đã thấy pose. Khi sinh từ chữ, quỹ đạo thay đổi nhiều theo noise, một phần thông tin từ tay không đi vào latent phối hợp và kết quả có xu hướng chuyển động chậm. Việc thay toàn bộ encoder ngay lúc này làm mất một đối chứng tốt.

Đã huấn luyện một nhánh quỹ đạo nhẹ trên train với A4 đóng băng. **Khuyến nghị trước mắt là A4 + planner, 5 bước nếu ưu tiên JPE và 6 bước nếu cần tốc độ chuyển động gần A4.** Đã có checkpoint tại `outputs/motion_alignment/phase_v2/combined/checkpoints/model.pt` cho bản 5 bước. [Kiến trúc và cách chạy](03_method_and_runs.md) · [Tổng quan nghiên cứu](02_review.md).

## 1. Run nào thực sự đã chạy?

Thư mục gốc ban đầu là `outputs/runs/phoenix_a4_full_seed0/motion_alignment/seed0_20261216-211100-879512/`. Đã đối chiếu `meta.json`, `config.yaml`, `metrics_history.jsonl`, `diagnostics_val.json`, `metrics.json` và các tệp tensor. Commit `5a1fdeb2549c5402bed29d12168021e30ec442bd`, seed 0, trạng thái dirty lúc chạy. Test lịch sử lấy từ log `phoenix_a4_full_seed0_test/motion_alignment/seed0_20261217-030548-275940`. Đợt đánh giá test sau đó được ghi riêng ở [04](04_phoenix_test.md).

- Train **7.092 câu PHOENIX**. `union.enabled=false` dù config có danh sách ba nguồn. Index cache gồm 7.092 hàng, `body_target=madis`, `hand_target=madis`, `coordination_target=unisign`, control none. Đây là A4 của codec cộng F0 của generator. `train_repa=0` đúng cấu hình, chưa thể kết luận REPA không hiệu quả.
- AE 96D, stride 2, 24 kênh mỗi phần, guide hoạt động từ sau 2k. Ở step 30k, $L_{rec}$ train 0,1443, $L_{guide}$ 0,329, hệ số adaptive 2,778. Với $\lambda=0,1$, phần cộng là 0,0914. Loss có đóng góp thực, nhưng kích thước loss chưa chứng minh transfer.
- So khớp chính xác **302 tensor codec, 5 tensor duration, 182 tensor EMA flow** của `model.pt` với checkpoint được chọn. Codec dùng 30k, duration 1k, flow **10k**. Con số cuối log ở 60k không phải mạng inference. Lỗi overfit gây tốn thời gian và làm hỏng khởi tạo F2 kiểu cũ, không tự nó giải thích toàn bộ gap của A4 đã chọn.
- 60k update × 64 tương đương tối đa khoảng 541 lượt qua train, có batch cuối bucket thiếu mẫu. Riêng 10k đã xấp xỉ 90 lượt. Flow width 512, 10 block, state dict EMA có khoảng 68,1 triệu phần tử. Đây là dấu hiệu cần kiểm tra mức độ ghi nhớ trên tập nhỏ.

| Step | FM train ghi ở update đó | FM val (EMA) |
|---:|---:|---:|
| 2.000 | 1,116 | 1,086 |
| 6.000 | 0,905 | 0,923 |
| 10.000 | 0,854 | **0,899** |
| 20.000 | 0,775 | 0,966 |
| 60.000 | 0,564 | 1,746 |

Từ 10k tới 60k, FM val tăng khoảng 94%. Lưu ý train log chỉ là update gần nhất, có text dropout và trọng số đang học, val dùng EMA và caption thật. Không dùng hiệu số giữa hai cột làm ước lượng chính xác generalization gap. Bản cũ trung bình đều các microbatch, kể cả batch cuối 7 câu trên 519 câu. Bản mới tính theo số câu. Do đó không so số tuyệt đối giữa hai cách tính khi không chạy lại cả hai.

## 2. Mục tiêu và giới hạn so sánh

[SEEL, bảng 1 và phụ lục A](https://arxiv.org/pdf/2611.33588) báo trên PHOENIX test **Body 4,45, Hands 6,19, All 8,47, SiCLIP R@1 62,46%**. SEEL khởi tạo generator từ Qwen3-0.6B-Base, train từng corpus 150 epoch, 64/GPU trên 2 H200, 25 bước unmask, EOS cho thời lượng. Số lần gọi, backbone và cơ chế length khác flow 5 bước. [MaDiS](https://arxiv.org/abs/2601.19577) và [SOKE](https://arxiv.org/abs/2411.17799) dùng chung họ tokenizer rời rạc.

| Nguồn | Split | Body ↓ | Hand ↓ | All ↓ | SiCLIP R@1 ↑ |
|---|---|---:|---:|---:|---:|
| SEEL do tác giả báo cáo | test | 4,450 | 6,190 | 8,470 | 62,46 |
| A4, log đã có | test | 4,987 | 6,546 | 6,570 | chưa có |
| A4, tái chấm | val | 5,338 | 6,998 | 6,985 | 66,86 |
| A4 + planner 5 Euler | val | **4,792** | **6,689** | **6,382** | **71,87** |
| A4 + planner 6 Euler | val | 4,820 | 6,714 | 6,419 | 71,87 |

A4 test cũ cần giảm xấp xỉ 10,78% Body và 5,44% Hand tính từ baseline để chạm mốc paper. Xem [test của planner](04_phoenix_test.md) để so trên cùng split. Không nhân phần trăm cải thiện val với điểm test để suy ra chiến thắng. Đặc biệt **All nội bộ thấp hơn số công bố ngay ở A4**. [Evaluator repo](../../../src/slp/evaluation/metrics.py) dùng 144 joint SMPL-X, align pelvis. SEEL nói whole-body pelvis-relative, chưa xác nhận được chính xác toàn bộ joint, đầu ra face, DTW và preprocessing từ code tác giả. Không coi đây là bằng chứng vượt SEEL. Body dùng 12 joint, hand là trung bình hai DTW riêng trên 21 điểm regressor đã căn wrist, không chia số bước. Không dùng PA để so bảng 1.

## 3. Khoanh vùng từng giai đoạn

**Reconstruction.** Val từ `diagnostics_val.json` có Body 0,1853, Hand 0,1695, All 0,2023. Speed ratio tay 1,0001, thân 1,0000. Lỗi sinh gấp khoảng 29 và 41 lần lỗi tái tạo tương ứng. Hai quá trình có độ dài và đường DTW khác nhau nên không phân rã lỗi bằng phép trừ. Đây là lý do ưu tiên thử generator và phase trước khi cấp thêm dung lượng decoder.

**Latent.** Effective rank từ 55,92 lên 65,85/96 sau chuẩn hóa, năng lượng 10 PC đầu từ 43,26% còn 35,49%, không kênh nào chạm floor. Không thấy collapse toàn bộ. Nhưng khi cố định thân, thay đổi tương đối của $z_c$ là 1,074. Cố định ngón trái hoặc phải chỉ cho 0,024 và 0,034. Thay $z_c$ bằng mean làm đầu ra thân đổi RMS 0,397 và ngón đổi khoảng 0,068 mỗi bên. Các con số là thước đo khác nhau ở đầu vào và đầu ra theo [part_intervention_leakage](../diagnostics/probes.py). Cổ tay nằm ở 30 kênh thân, nên không được diễn giải thành “model không hiểu tay”. Vấn đề đáng kiểm tra là $z_c$ dành quá ít thông tin cho phối hợp ngón. A4 đặt `coord_align_weight=0`, chỉ ràng buộc quan hệ cặp và hướng thay đổi. [V2](03_method_and_runs.md) có nhánh kiểm tra explicit alignment cho $z_c$.

**Text.** Probe cũ $Q=1-\mathrm{MSE}_{paired}/\mathrm{MSE}_{shuffled}$ trên đích dự đoán, ở $t=0.25$ là 15,8% thân, 8,2% trái, 11,5% phải và 9,3% phối hợp. Tại $t=0.50$ toàn bộ còn 2,0% và $t=0.75$ còn 0,49%. Khi $t$ lớn mạng đã thấy nhiều thông tin từ GT nên $Q$ nhỏ là hợp lý. Đối chứng mạnh hơn là hoán vị câu ở **sampling từ noise**, giữ đúng độ dài dự đoán của câu gốc, ID và noise.

**Vị trí theo thời gian.** Trong [DiT gốc](../models/flow.py), $t$ và log length giống nhau ở mọi token. RoPE của [self-attention](../models/layers.py) tác động lên query/key. Nếu mọi value trùng nhau thì tổng có trọng số softmax vẫn là cùng vector tại mọi vị trí. Cross-attention tới chữ cũng nhận các query trùng. Ở eval và noise bằng 0, các token motion có thể giữ đối xứng qua mọi block. Decoder vẫn có phase chẵn/lẻ và hiệu ứng biên. Phép thử zero bên dưới xác nhận hiện tượng này. Noise 0 ngoài phân phối train, vì vậy chưa thể quy mọi lỗi khi dùng Gaussian cho RoPE.

## 4. Can thiệp trên toàn bộ 519 câu val

Cùng EMA, Euler, một seed, CFG=1 trừ trường hợp ghi khác. Cột tốc độ là tỷ lệ mean speed đã lọc so với GT, 1 tương ứng cùng cỡ chuyển động. [Script chẩn đoán](../../../configs/experiments/motion_alignment/diagnose.py) dùng FK sparse và các hàm cost dùng chung. Dòng baseline khớp log trong $10^{-5}$. Hai dòng A4 và planner chính được kiểm lại độc lập bằng FK đầy đủ.

| Can thiệp | Body | Hand | Speed thân | Speed tay |
|---|---:|---:|---:|---:|
| Gốc 5 Euler | 5,338 | 6,998 | 0,772 | 0,812 |
| Oracle length, chỉ phân tích | 5,215 | 6,892 | 0,775 | 0,814 |
| Đổi caption trong flow, giữ duration | 6,071 | 8,197 | 0,772 | 0,802 |
| CFG 1,5 | 5,387 | 6,964 | 0,766 | 0,786 |
| 15 Euler | 5,613 | 7,276 | 0,906 | 0,933 |
| Noise scale 0,7 khi sinh | 5,140 | 6,882 | 0,548 | 0,531 |
| Noise scale 0,4 khi sinh | 5,074 | 6,986 | 0,392 | 0,362 |
| Noise bằng 0 | 5,539 | 8,122 | 0,010 | 0,005 |
| Mean 4 latent, không chọn theo GT | 4,824 | 6,656 | 0,460 | 0,480 |
| Mean 4 latent, CFG 1,5 | 4,967 | 6,670 | 0,488 | 0,496 |
| Planner riêng, không residual | 4,624 | 7,004 | 0,184 | 0,159 |
| Planner, hệ số 1, bán kính 6 | 4,688 | 6,755 | 0,624 | 0,681 |
| Planner, hệ số 1, bán kính 10 | 4,763 | 6,753 | 0,733 | 0,771 |
| **Planner 0,7, bán kính 10** | **4,792** | **6,689** | **0,739** | **0,777** |
| Planner 0,7, bán kính 10, Euler 6 | 4,820 | 6,714 | 0,769 | 0,806 |

- MAE độ dài 15,14 frame, bias +0,86, mean dự đoán 105,14 so với 104,28 thật. Oracle length giảm Body 2,30% và Hand 1,52% trong phép thử này. Chiều dài thay đổi còn làm thay đổi shape của noise. Đây là phép chẩn đoán đồng thời hai yếu tố, không phải cận dưới toán học.
- Xáo caption bằng dịch vòng một vị trí sau khi sort theo độ dài thật, một câu trùng chữ. Lỗi tay tăng 1,199. Mạng đang sử dụng câu. Không nên bỏ text conditioning hoặc chỉ thay encoder chữ dựa trên $Q$ muộn.
- NFE cao hơn tăng biên độ và giảm lợi thế DTW do smoothing. Mean 4 và giảm noise đánh đổi quá nhiều chuyển động. Không lấy cấu hình JPE nhỏ nhất mà không báo động học.
- Chỉ lấy planner làm generator giảm lỗi thân mạnh, tay gần như đứng yên. Việc giữ đường flow cho residual có cơ sở thực nghiệm. [Phân tích đối chứng](03_method_and_runs.md) kiểm tra vai trò của chữ trên nhánh planner.

## 5. Độ chắc chắn và ý nghĩa

[Đo ghép cặp](../../../configs/experiments/motion_alignment/paired_val.py) bằng FK đầy đủ, 10.000 bootstrap, seed 0. Nhóm 315 tiền tố ID bỏ hậu tố sau dấu gạch cuối, là proxy cụm video. Với retrieval dùng 12 cụm ứng viên cố định theo batch, 11 batch × 45 và batch cuối 24. Báo hiệu số **planner 5 bước trừ A4**, khoảng 95% theo cụm. Các phương án đã được thử trên cùng val, chưa điều chỉnh multiple testing.

| Đại lượng | Chênh lệch | Khoảng 95% |
|---|---:|---:|
| Body | −0,546 | [−0,595, −0,501] |
| Hand | −0,309 | [−0,355, −0,264] |
| All nội bộ | −0,603 | [−0,660, −0,548] |
| Speed ratio tay | −0,035 | [−0,038, −0,033] |
| Accel ratio tay | +0,0003 | [−0,0019, +0,0025] |
| SiCLIP R@1, điểm % | +5,01 | [+2,31, +7,96] |

SiCLIP dùng [checkpoint của MaDiS](https://huggingface.co/2000zrl/MaDiS), [wrapper có sẵn](../../../configs/experiments/morae_slp/score_ssl_siclip.py) và cùng ID theo batch cho mọi arm. Pose thật 62,62%, zero chuẩn hóa có độ dài thật 9,83%. Mẫu sinh có thể dễ truy hồi hơn motion thật vì loại biến thiên người ký hoặc giữ tín hiệu độ dài. SiCLIP không được dùng để fit planner. Kết quả này không xác lập mức hiểu ngôn ngữ ở người ký. Xác nhận cuối cần BT khác họ, đánh giá người ký, seed độc lập và test khóa theo [protocol](../../../docs/experiment_protocol.md).

## 6. Thử nghiệm flow nhỏ và tác động của REPA

Đã train thêm hai flow trên cùng codec A4 96D, duration 1k, mBART, train PHOENIX, seed 0, 5.000 update, batch 48, EMA, query có phase, width 256, 6 block, dropout 0,08 và trajectory loss trọng số 0,35. F1 dùng MaDiS + Uni-Sign từ cache A4, MLP block 3. F0 tắt riêng REPA trên flow. Chọn step 5k ở cả hai theo FM val, sinh bằng Euler 5 và CFG 1, một draw. Tệp `paired_flow.json` giữ mean và bootstrap theo cặp.

| Biến thể | FM val ↓ | Body ↓ | Hand ↓ | All ↓ | Speed tay | SiCLIP R@1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| F0 nhỏ | 1,02933 | 5,393 | 7,149 | 7,088 | 0,813 | 59,54 |
| F1 nhỏ | 1,02912 | 5,392 | 7,151 | 7,085 | 0,814 | 60,12 |

F1 trừ F0 với khoảng 95% cho Body là −0,0008 [−0,0110, +0,0093], Hand +0,0021 [−0,0104, +0,0147], R@1 +0,58 điểm [−1,41, +2,59]. Cả ba đều bao gồm 0. Hai run khác thời điểm chạy. F1 được train trước khi vector hóa phép mean theo clip của REPA. F0 không gọi phép tính đó. Không có bằng chứng để tăng weight hoặc ưu tiên REPA-E vì kỳ vọng rằng REPA tự cải thiện được gap. Cũng chưa bác bỏ hiệu ứng ở ngân sách khác, teacher khác hoặc nhiều seed.

Cả hai bản nhỏ đều kém A4 lớn về JPE và R@1 tại điểm dừng này. Không quy nguyên nhân riêng cho phase, vì đã thay đồng thời width, depth, batch, dropout, số update và loss. **Giữ A4 + planner** cho nhánh sử dụng ngay. Trước khi dành tài nguyên cho full run mới, ưu tiên đo lại planner qua nhiều seed, rồi so THMR với Uni-Sign trong các can thiệp đơn biến.
