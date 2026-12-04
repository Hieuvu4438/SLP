# Kết quả thử nghiệm và trạng thái benchmark

## Pipeline và lập lại

Smoke chạy trên 32 clip PHOENIX train, 8 dev, CUDA, mBART của SOKE và FK. Train, lưu/đọc checkpoint, suy luận text-only và bốn điểm DTW hoàn thành. Bộ kiểm thử nhắm vào round-trip rotation vật lý, determinant, gradient, clip padding, subspace projection, energy, đảo thang chuẩn hóa dải, số NFE và exact minibatch assignment. Smoke riêng dùng spectral OT và xác nhận resume từ epoch 1 đến epoch 2 khớp trọng số của run hai epoch liên tục.

## PHOENIX pilot ở 512 cập nhật

Một seed, 1.024 đoạn train, 128 đoạn để monitor validation flow loss và cùng 128 clip đầu của official dev để so các checkpoint sau train. Encoder mBART frozen. Denoiser 1,72M rounded, 5 Euler NFE, độ dài dự đoán, FK và rotation loss chung, detail loss tắt. Flat, parts và spectral chạy đầu tiên. Temporal và spectral_event chạy tiếp với cơ sở cosine tính chính xác hơn trước cast float32. Two-grid variants có cùng width/depth và số lần gọi mạng nhưng xử lý nhiều token hơn part-only. Hàng event thêm cổng scalar theo part/frame với 129 tham số. Pilot giữ kín test.

| Mode | JPE body ↓ | JPE hand ↓ | PA body ↓ | PA hand ↓ | B-T BLEU-4 ↑ | Wrist / fit speed | Finger / fit speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 5,700 | 7,888 | 6,521 | 1,606 | 1,058 | 1,351 | 1,665 |
| Parts | 5,269 | 7,736 | 6,040 | 1,556 | 1,582 | 1,432 | 1,514 |
| Spectral | 5,450 | 7,679 | 6,340 | 1,539 | 0,449 | 0,787 | 0,851 |
| Temporal pooling | 5,357 | 7,666 | 6,220 | 1,517 | 0,750 | 0,976 | 1,028 |
| Spectral + event gain | 5,393 | 7,699 | 6,305 | 1,508 | 1,119 | 0,822 | 0,818 |

Speed là bình quân local angular step, dùng chord length xấp xỉ radian ở góc nhỏ, nhân FPS rồi chia cho tốc độ trung bình của fit. Đây là proxy articulation và jitter. Tỷ phần power rotation columns trên 3 Hz ở cổ tay/ngón là 0,209/0,235 trong fit. Các giá trị của parts là 0,549/0,621, spectral 0,145/0,182 và temporal pooling 0,290/0,314. Length MAE của các bản khoảng 16,2–16,6 frame. Phép đo nhanh cho thấy parts có chuyển động nhanh nhiều hơn fit, spectral ít hơn và temporal pooling gần hơn ở absolute speed. Cần xem phase, video và semantic score trước khi quy phần chênh cho jitter hoặc transition hữu ích.

Scorer B-T là mBART nội bộ, cùng 128 ID. BLEU-4 của GT fit là 9,701 còn clip GT đảo thời gian là 9,724. Log-prob của text gốc giảm từ −1,959 xuống −2,002 khi đảo thời gian. Điều này giới hạn cách diễn giải BLEU-4 cho timing. Những chênh nhỏ trên pilot một seed không đủ để chọn theo ngữ nghĩa.

**Quyết định sau pilot.** Part-only là baseline mạnh nhất về thân và B-T của lượt này. Hai lưới có tín hiệu cải thiện PA tay. Temporal pooling đang cho evidence tốt hơn DCT về tốc độ tay. Giữ temporal làm đối chứng bắt buộc, test thêm canonical detail normalization để sửa imbalance SNR của Gaussian prior, và ưu tiên stability trên dev trước khi mở test. Điểm này chưa xác nhận SOTA.

### Nguồn đầu ra pilot

- Shared runner lưu config/metrics/checkpoint trong outputs/runs/asf_screen_phoenix_smplx_{flat,parts,spectral,temporal,spectral_event}/articulator_spectral_flow/.
- Back-translation lưu ở outputs/bt/phoenix_mbart/asf_screen_phoenix.json. Dùng scorer nội bộ, cần cùng checkpoint khi so phương pháp.
- Speed và dải lấy từ outputs/articulator_spectral_flow/phoenix_screen_motion.json. Có thể chạy lại bằng configs.experiments.articulator_spectral_flow.measure_motion.

### Chuẩn hóa riêng dải detail

Cùng 512 cập nhật PHOENIX, spectral + band normalization đạt body/hand JPE **5,432 / 7,928** và body/hand PA **6,389 / 1,534**. So spectral gốc, PA hand giảm 0,005 và hand JPE tăng 0,249. Các scale fit theo part gồm 0,461/0,548 ở hai cổ tay và 0,469/0,541 ở ngón trái/phải. Giữ biến thể để ablate, mặc định tắt. Loss endpoint trong tọa độ đã đổi scale nên không dùng để xếp hạng với loss spectral gốc.

### Kiểm tra trên CSL-Daily

Cùng 512 cập nhật, 1.024 train và 128 dev. Temporal pooling có body/hand JPE **6,610 / 8,869** và body/hand PA **7,657 / 1,645**. Spectral có **6,605 / 8,863** và **7,601 / 1,631**. Chênh nhỏ và thứ hạng PA hand đảo chiều so với PHOENIX. Chưa chọn một kiểu decomposition chung theo corpus từ hai pilot một seed. Hai run nằm trong outputs/runs/asf_screen_csl_smplx_{temporal,spectral}/articulator_spectral_flow/.

### Caption assignment và How2Sign

Trên 63 cặp caption PHOENIX có độ dài gần và từ/gloss chồng lấp, biên log-prob đúng–tráo của GT là **0,725 [0,579, 0,869]**, static pose **0,004 [−0,020, 0,030]**, parts **0,013 [−0,047, 0,072]**, spectral **−0,012 [−0,099, 0,076]**, temporal **−0,009 [−0,092, 0,076]**. Khoảng 95% bootstrap theo cặp. Scorer phân giải GT trong cohort này. Ba checkpoint nhỏ đều có khoảng biên chứa 0. Vì vậy cải thiện hand PA trong pilot chưa đi cùng evidence về conditional alignment. Checkpoint đủ lớn cần qua phép thử này, và nếu không qua thì ưu tiên tăng grounding text–motion trước khi tối ưu thêm cutoff. Nguồn là outputs/articulator_spectral_flow/phoenix_screen_caption_assignment.json.

Smoke multilingual với 16 train và 4 internal dev mỗi corpus chạy đủ 12 cập nhật, rồi chấm 8 How2Sign dev dưới SOKE protocol. Đầu ra SOKE-133 đọc được và metric hữu hạn. Run outputs/runs/asf_how2sign_multilingual_smoke/ xác minh tích hợp, không dùng xếp hạng.

### Thiết lập full train/dev

PHOENIX: 7.092 train và 519 dev, seed 0, 32 epoch, depth 6, width 192. Runner thứ nhất chạy parts rồi spectral. Runner thứ hai chạy temporal pooling với cùng cấu hình. Có tối đa hai tiến trình huấn luyện. Dự đoán và log nằm trong các thư mục outputs/runs/asf_full_dev_phoenix_smplx_{parts,spectral,temporal}/articulator_spectral_flow/. Chấm bốn metric SOKE, tốc độ, caption assignment và chi phí trên cùng 519 clip. Nếu chuyển sang test, dùng checkpoint đã khóa trên dev, giữ nguyên evaluator và ghi rõ các điểm B-T dùng scorer nội bộ.

Bộ test và registry riêng ASF đạt 14/14. Quét toàn bộ registry cho thấy vi phạm import chéo đã có trong methods/morae_slp/proximal_transport.py. Không có import chéo trong ASF.

Công cụ chấm chung đã sẵn sàng cho ba thư mục full-dev. Kiểm tra bắt buộc coverage đủ official dev và clip ID giống nhau trước khi tính SOKE và bootstrap theo clip. Bản báo theo bước DTW và PA upper-body bổ sung giúp phân biệt hiệu ứng độ dài với thay đổi hình học. Phép probe caption reciprocal cố định độ dài dự đoán và nhiễu, kèm đối chứng lấy seed nhiễu khác. Hướng can thiệp được bảo toàn trong scorer khi dùng intervention.json. Các khoảng bootstrap là mô tả theo clip/cặp, chưa phải khoảng giữa seed huấn luyện.

### Đối chiếu protocol và chuẩn bị kiểm tra ngữ nghĩa

Checkout SOKE tại commit 5cbc55d84b5a7cbf05a9cf020c468052e8d94d00 gọi DTW với align_idx=0 trong T2MMetrics.update, dù tên state chứa PA. Comment của tác giả mô tả align_idx=None là PA. Hàm l2_dist_align thực hiện Procrustes trước khi cắt wanted joints. Vì vậy báo cả PA thân fit toàn skeleton và PA thân fit upper-body. Bảng SignNMFlow không ghi rõ lựa chọn này. PA upper-body có thể giải thích quy mô số trong bảng, chưa xác nhận từ code của tác giả SignNMFlow. Alignment tay dùng riêng 21 điểm mỗi tay. Back-translation dùng cùng scorer trong mỗi đối chứng và báo nguồn checkpoint. [SignNMFlow §4](https://arxiv.org/html/2609.33339) · [SOKE DTW](../../third_party/SOKE/mGPT/metrics/dtw.py)

Tower ngữ nghĩa mBART PHOENIX có 15.518.464 tham số. Đã thực sự load phần penc.* từ outputs/bt/phoenix_mbart/best.pt và kiểm gradient hữu hạn tới pose qua loss. Runner fine-tune nạp cùng checkpoint đầu và dùng số cập nhật bằng nhau cho control và semantic. Không dùng lại mBART làm thước đo ngữ nghĩa chính của ablation. Qwen độc lập được chọn cho phép chấm thứ hai. Nghiên cứu SignTok cung cấp đối chứng dùng text alignment trong latent, còn ablation này vẫn sinh trong pose space. [SignTok](https://arxiv.org/html/2611.23944) · [Runner](../../configs/experiments/articulator_spectral_flow/finetune_semantics.py)

### Kết quả full-dev PHOENIX đầu tiên

Parts hoàn tất 32 epoch và 14.208 cập nhật. File predictions.npz chứa đúng toàn bộ 519 ID official dev, mỗi output hữu hạn và có 133 cột. Checkpoint do runner chọn theo val flow đạt bốn điểm sau. Đây là cùng split dev và cùng tên thước đo như bản tái hiện SignNMFlow trong repo, nhưng khác run và công thức train. Kết quả chấm cùng clip được ghi ở phần dưới.

| Run PHOENIX dev | JPE body ↓ | JPE hand ↓ | PA body toàn skeleton ↓ | PA hand ↓ |
| --- | ---: | ---: | ---: | ---: |
| SignNMFlow v2, tái hiện sẵn trong repo | 5,173 | 6,980 | 5,879 | 1,369 |
| ASF Parts, 32 epoch | 5,256 | 7,228 | 5,988 | 1,488 |

Nguồn là metrics.json của outputs/runs/signmflow_v2_main_phoenix_smplx/signmflow/seed0_20261116-185137-965824 và outputs/runs/asf_full_dev_phoenix_smplx_parts/articulator_spectral_flow/seed0_20261130-172729-246121. Parts còn cách baseline tái hiện khoảng 8,7% ở PA hand. Chưa có số test tương ứng của ASF.

### Biên độ cổ tay và ngón trên 519 clip PHOENIX dev

Hai archive Parts và SignNMFlow v2 có đúng cùng 519 ID official dev. Đo RMS trên rotation columns vật lý đã trừ DC, dùng DCT theo chiều dài từng clip. Ngưỡng 3 Hz, FPS giả định 25 và cùng pose fits tham chiếu. RMS tính riêng từng clip trên frame và kênh rồi lấy trung bình qua clip. JPE và PA vẫn lấy từ metric của lần sinh gốc.

| Archive | Wrist speed / fit | Finger speed / fit | Wrist RMS ≤3 / >3 Hz | Finger RMS ≤3 / >3 Hz |
| --- | ---: | ---: | ---: | ---: |
| Pose fit | 1,000 | 1,000 | 0,238 / 0,125 | 0,182 / 0,096 |
| SignNMFlow v2 | 0,774 | 0,885 | 0,205 / 0,081 | 0,165 / 0,081 |
| ASF Parts | 0,836 | 0,898 | 0,185 / 0,097 | 0,106 / 0,076 |

Median tỷ phần công suất ngón trên 3 Hz là 0,339 ở Parts và 0,221 ở fit. RMS dải cao của Parts vẫn giảm 0,0201 [−0,0215, −0,0186] so fit, trong khi RMS dải thấp giảm 0,0764 [−0,0788, −0,0739]. Hai CI là bootstrap 95% ghép theo clip. Dải chậm giảm khoảng 42% theo tỷ lệ RMS trung bình. Tỷ phần cao vì vậy chưa đủ để kết luận biên độ dải nhanh quá lớn. Đây cũng chưa phải phép đo độ khớp pha hoặc độ dễ hiểu của dấu. Hai bản chạy 32 epoch đầy đủ sẽ được đọc ở cả RMS tuyệt đối và ngữ nghĩa. Nguồn outputs/articulator_spectral_flow/phoenix_parts_signmflow_v2_motion.json.

### Hình dạng quỹ đạo và thời điểm chuyển động tương đối

Dùng lại đúng hai archive trên và cùng 519 clip dev. Tách dải tại cadence danh nghĩa của từng clip trước khi nội suy theo toàn bộ tiến trình chuẩn hóa về 128 điểm. Dải chậm và nhanh đều bỏ DC. Không warp theo DTW ở phép này. Cosine dưới đây so toàn bộ chuỗi rotation columns của ngón với fit. Phép dịch toàn clip tìm cosine cao nhất trong ±10% tiến trình trên cùng một cửa sổ fit cố định. Mức này lạc quan vì dùng fit để chọn độ dịch. Ngoài ra đo W1 giữa hai phân phối tốc độ ngón sau chuẩn hóa tổng, trên trục tiến trình 0–1. W1 đo vị trí hoạt động theo thời gian và bỏ biên độ tổng lẫn hướng quay.

| Ngón ≤3 Hz | MSE centered ↓ | Phần MSE do chênh RMS | MSE khi ép về đúng RMS fit ↓ | Cosine không dịch / tốt nhất ↑ | W1 theo tiến trình ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| SignNMFlow v2 | 0,05291 | 2,4% | 0,05816 | 0,110 / 0,253 | 0,0521 |
| ASF Parts | 0,04279 | 15,5% | 0,06393 | 0,036 / 0,144 | 0,0427 |

Phân rã MSE là chênh RMS bình phương cộng sai khác hướng nhân với tích hai RMS. Vì vậy sai khác hướng đã nhân biên độ có thể thấp khi biên độ bị co, dù cosine xấu. Chênh MSE Parts trừ SignNMFlow là −0,01012 [−0,01135, −0,00893], nhưng thành phần do chênh RMS tăng 0,00534 [0,00499, 0,00571] trên cùng clip, bootstrap 95%. Ép RMS Parts bằng fit mà giữ direction làm MSE tăng khoảng 49%, và dịch toàn clip chỉ nâng cosine từ 0,036 lên 0,144. W1 của envelope ngón chậm lại thấp hơn ở Parts. Kết quả gợi ý hình dạng/thứ tự/chuyển động theo caption mới là vấn đề cần kiểm riêng, cùng với biên độ. Nó chưa xác định một lỗi lệch thời gian toàn clip và không loại trừ cách ký hợp lệ khác fit. Ưu tiên kiểm nghiệm fine-tune ngữ nghĩa và giữ hai phép đo shape/envelope khi so Temporal với Spectral. Nguồn outputs/articulator_spectral_flow/phoenix_parts_signmflow_v2_phase.json.

Kiểm pre-existing scorer độc lập Qwen: log PHOENIX dev trong outputs/bt/phoenix_qwen/score_retrieval.json có BLEU-4 của fit 10,623, fit đảo thời gian 8,588, pose tĩnh 0,133, cùng n=519. Đây là phép kiểm lịch sử về độ nhạy của scorer. Khi chấm các archive hiện tại cần chạy lại ba đối chứng theo cùng crop và clip ID, báo cùng placement và caption swapping.

### Ba biến thể hoàn tất full-dev PHOENIX

7.092 clip train, 519 dev, seed 0, 32 epoch và 14.208 cập nhật. Cùng độ rộng 192, độ sâu 6, checkpoint theo loss flow dev và 5 NFE. Các kiến trúc hai lưới xử lý nhiều token hơn Parts.

| Run | JPE body ↓ | JPE hand ↓ | PA body toàn skeleton ↓ | PA hand ↓ |
| --- | ---: | ---: | ---: | ---: |
| SignNMFlow v2 (bản repo) | 5,173 | 6,980 | 5,879 | 1,369 |
| ASF Parts | 5,256 | 7,228 | 5,988 | 1,488 |
| ASF Temporal | 5,182 | 7,304 | 5,933 | 1,486 |
| ASF Spectral | 5,230 | 7,365 | 5,999 | 1,496 |

Ở mức cập nhật này DCT chưa có lợi thế DTW đối với pooling hoặc Parts. Fine-tune từ cùng checkpoint Parts dùng 3 epoch, LR 5e−5, control trọng số 0 và semantic 0,5. Chọn Parts cho lần thử đầu vì hand JPE thấp nhất trong ba bản và sẵn checkpoint cùng pilot ngữ nghĩa. Log và kết quả lưu tại outputs/runs/asf_phoenix_parts_semantic32_{control,semantic}. So Qwen độc lập sau khi có hai archive.

### Chấm cùng clip với Qwen và chuẩn hóa độ dài đường DTW

Cùng 519 ID dev. Qwen là pose-to-text scorer huấn luyện độc lập trong repo. Biên caption là log-prob trên 258 cặp gần độ dài và nội dung. Không so BLEU-4 này trực tiếp với bảng SignNMFlow dùng SOKE scorer.

| Dự đoán hoặc đối chứng | Qwen BLEU-4 ↑ | Biên caption ↑ | Đúng cặp ↑ | PA thân upper-body ↓ | PA tay / bước, mm ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit | 10,524 | 0,431 | 91,1% | – | – |
| Fit đảo thời gian | 8,427 | 0,327 | 85,7% | – | – |
| Pose tĩnh | 0,135 | 0,001 | 46,1% | – | – |
| SignNMFlow v2 (bản repo) | 10,505 | 0,524 | 96,5% | 4,592 | 10,7 |
| ASF Parts | 5,667 | 0,184 | 76,0% | 4,693 | 11,3 |
| ASF Temporal | 3,237 | 0,168 | 72,5% | 4,613 | 11,6 |
| ASF Spectral | 3,352 | 0,162 | 70,2% | 4,658 | 11,7 |

Khoảng tin cậy bootstrap 95% cho PA tay tích lũy so SignNMFlow v2 đều nằm phía bất lợi, gồm Parts +0,119 [0,101, 0,138], Temporal +0,117 [0,099, 0,135] và Spectral +0,127 [0,109, 0,145]. Kết quả sau chuẩn hóa số bước DTW vẫn cùng chiều. Temporal/Spectral có MAE độ dài khoảng 16 frame so Parts 17,2 frame, nhưng độ nhạy caption kém hơn trong lượt này. Tốc độ ngón của hai bản hai lưới là 1,147/1,215 lần fit, còn RMS ngón dải ≤3 Hz ở 0,103/0,113 so fit 0,182. Các số này ưu tiên kiểm đường conditioning trước khi tăng gain dải nhanh. Nguồn outputs/articulator_spectral_flow/phoenix_full_dev_{geometry,phase,qwen}.json.

### Fine-tune pose teacher 1.332 cập nhật

| Run ghép cặp | DTW-JPE thân ↓ | DTW-JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: |
| Control | 5,146 | 7,190 | 5,922 | 1,461 |
| Pose teacher | 5,139 | 7,190 | 5,905 | 1,482 |

Cả hai hoàn tất 3 epoch và xuất đủ archive. Aux loss cải thiện nhẹ thân và làm PA tay tăng 0,022 theo point estimate. Kết quả Qwen ở đoạn kế tiếp. Paired CI hình học được ghi ở phần đọc kết quả. Không thay mặc định trước kết quả ngữ nghĩa.

Chấm Qwen độc lập trên toàn bộ 519 dev cho BLEU-4 **5,284 → 7,278**, chrF **23,695 → 27,758** và tỷ lệ đúng cặp **76,4% → 83,0%** từ control sang pose teacher. Biên đúng–tráo tăng **0,0968 [0,0723; 0,1223]** trên 258 cặp duration-matched, bootstrap 95% theo cặp. Finger speed ratio so fit đổi từ 0,898 lên 0,923. Đây là bằng chứng chuyển giao cue ngữ nghĩa sang scorer độc lập. Tác động lên PA tay cần đọc riêng. Bản tái hiện SignNMFlow v2 vẫn đạt Qwen BLEU-4 10,505 và PA tay 1,369 trên cùng dev. Nguồn outputs/articulator_spectral_flow/phoenix_ft32_qwen.json.

### CFG và phép tráo caption có kiểm soát

Dùng một checkpoint Parts 32 epoch, 64 cặp PHOENIX dev, 128 clip, cùng điều kiện bắt đầu ở mọi lịch. Trong mỗi cặp, giữ noise và độ dài dự đoán khi đổi caption sang đối tác, và đo đồng thời bản đúng và bản tráo bằng Qwen. Biên reciprocal là nửa chênh biên đúng–tráo giữa hai lần sinh. Ở cùng ngân sách 10 NFE, tăng số bước Euler và tăng guidance tách được tác động của solver và của text. Ba số dưới đây là kết quả phân giải ngữ nghĩa trên tập chẩn đoán, không dùng thay thế official full dev.

| Lịch | NFE | Qwen BLEU-4 caption đúng ↑ | Biên reciprocal ↑ | Tốc độ ngón / fit |
| --- | ---: | ---: | ---: | ---: |
| Euler 5 | 5 | 5,873 | 0,147 | 0,881 |
| Euler 10 | 10 | 5,254 | 0,121 | 0,963 |
| CFG đều 2 | 10 | 8,603 | 0,253 | 0,820 |
| CFG thấp 2, cao 1 | 10 | 8,732 | 0,255 | 0,818 |

Ở bản CFG thấp 2, cao 1, biên reciprocal có bootstrap 95% [0,176; 0,346]. Kết quả gần CFG đều 2, vì vậy chưa có bằng chứng hướng dải thấp tốt hơn. Cả hai lịch hướng dẫn đều tăng phản ứng với caption và giảm tốc độ ngón so Euler 10. Cần đo full dev và DTW ở cùng checkpoint trước khi chọn lịch. Nguồn outputs/articulator_spectral_flow/phoenix_parts_guidance/qwen.json và intervention.json của mỗi lịch.

### Thích nghi mBART từ cùng checkpoint

Đã khởi chạy asf_phoenix_text_tail gồm control và mở hai block mBART cuối. Cùng 3 epoch, mỗi arm 1.332 update, LR denoiser 5e−5 và LR suffix 2e−5. Encoder dropout tắt và không cache ở cả hai arm. Đã hoàn tất hai arm trên full dev, xem bảng và biên caption bên dưới.

### Đọc kết quả đã hoàn tất

Paired SOKE trên 519 clip cho pose teacher trừ control ở DTW-PA-JPE tay **+0,02156 [0,01824; 0,02483]**, và sau chuẩn hóa bước DTW **+0,241 mm [0,197; 0,287]**. DTW-JPE tay **+0,00010 [−0,01454; 0,01544]**. DTW-PA-JPE thân theo upper-body **−0,00871 [−0,01604; −0,00142]**. Kết quả xác nhận trade-off ngữ nghĩa và cấu hình tay trên đúng cohort. Nguồn outputs/articulator_spectral_flow/phoenix_ft32_geometry.json.

| Tiếp tục từ Parts, 1.332 update | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: |
| mBART frozen | 5,146 | 7,191 | 5,921 | 1,461 |
| Mở hai block mBART cuối | 5,179 | 7,222 | 5,978 | 1,463 |

Ablation mBART chưa cho lợi ích hình học ở mức LR và ngân sách đã thử. Qwen trên cùng 519 clip cho BLEU-4 **5,238 → 5,464**, chrF **23,700 → 23,952** và tỷ lệ chọn đúng cặp **75,6% → 71,3%**. Biên caption đổi **−0,0062 [−0,0190; 0,0066]** qua 258 cặp, CI 95% bootstrap. Kết quả chưa ủng hộ mở hai block mBART ở cấu hình này. Pose teacher có bằng chứng rõ hơn về độ bám caption, với nhược điểm PA tay đã định lượng. Nguồn outputs/articulator_spectral_flow/phoenix_text_tail_qwen.json.

### Cấu hình hai thí nghiệm đối chứng

- **Hình ngón khi giữ pose teacher.** Hai arm từ checkpoint pose teacher, cùng teacher weight 0,5, ba epoch và cùng cấu hình. Candidate thêm handshape weight 2. Các loss khác giữ nguyên. SOKE dự đoán trên full dev. Quy trình tiếp tục tự chấm Qwen và paired geometry sau khi có cả hai archive. Log outputs/runs/asf_phoenix_handshape_{control,handshape}.
- **Guidance trên checkpoint pose teacher.** Trên full dev, so Euler 10 NFE với CFG low/high 2/1 ở 10 NFE, cả hai dùng đúng model.pt của pose teacher. Dùng lại dự đoán 5 NFE làm mốc. Chấm hình học SOKE và Qwen, đọc wrist/finger speed ratio để nhận biết đánh đổi. Log outputs/runs/asf_ft32_qwen_{euler10,cfg_low2}, bộ Qwen tổng hợp ghi vào outputs/articulator_spectral_flow/phoenix_teacher_guidance_qwen.json.

### Kết quả handshape và guidance trên full PHOENIX dev

Ba file phoenix_handshape_geometry.json, phoenix_handshape_qwen.json và phoenix_teacher_guidance_qwen.json khớp đúng 519 clip ID. Caption assignment dùng 258 cặp. Hình ngón tiếp tục từ cùng pose teacher với 1.332 update cho mỗi arm.

| Loss handshape | JPE tay ↓ | PA tay ↓ | Qwen BLEU-4 ↑ | Biên caption ↑ |
| --- | ---: | ---: | ---: | ---: |
| Control | 7,1580 | 1,47997 | 7,303 | 0,3102 |
| Weight 2 | 7,1652 | 1,47937 | 7,394 | 0,3088 |

Chênh PA tay −0,00060 [−0,00104; −0,00018]. Chênh JPE tay +0,00723 [0,00433; 0,01037]. Biên caption −0,00138 [−0,00433; 0,00145]. CI là bootstrap 95% theo clip hoặc cặp. Lợi ích PA dưới 0,05% và JPE tăng, nên giữ default weight 0. Cấu hình này không bù được mức PA tăng 0,02156 từ pose teacher.

| Sampler từ pose teacher 3 epoch | NFE | JPE tay ↓ | PA tay ↓ | Qwen BLEU-4 ↑ | Biên caption ↑ | Tốc độ ngón / fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Euler 5 | 5 | 7,190 | 1,482 | 7,278 | 0,293 | 0,923 |
| Euler 10 | 10 | 7,485 | 1,542 | 6,906 | 0,278 | 0,991 |
| CFG thấp 2, cao 1 | 10 | 7,231 | 1,497 | 9,086 | 0,407 | 0,838 |

CFG tăng biên caption +0,114 [0,086; 0,145] so Euler 5. Điểm BLEU vẫn thấp hơn 10,505 của bản tái hiện SignNMFlow và PA tay vẫn cao hơn 1,369. CFG dải thấp hữu ích khi tối ưu ngữ nghĩa ở checkpoint này, với đánh đổi chuyển động và chi phí. Chưa chọn cấu hình trước thống kê thêm trên các corpus khác.

### Đợt chạy sau

- CSL-Daily full train/dev, Parts và Temporal tuần tự trong một tiến trình. 16 epoch mỗi bản, width 192, depth 6, batch 16, bucket window 8. Dùng 18.399 train và 1.077 dev qua loader SOKE. Ngân sách này là một so sánh nội bộ CSL và không trùng 32 epoch PHOENIX. Log outputs/runs/asf_full_dev16_csl_smplx_{parts,temporal}.
- PHOENIX đường quay, 3 arm từ checkpoint pose teacher. 3 epoch mỗi arm và 5 NFE. Giữ nguyên nguồn khởi tạo trọng số, dữ liệu, LR và teacher, đối chiếu ambient linear, projected chord và geodesic. Runner tự chấm Qwen và paired geometry. Log outputs/runs/asf_phoenix_rotpath_{linear,projected_chord,geodesic}.

### PHOENIX đổi đường transport, cùng 5 NFE

Tất cả arm dùng cùng checkpoint pose teacher, 1.332 update và cùng 519 dev. Caption assignment Qwen trên 258 cặp.

| Đường đi | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | Qwen BLEU-4 ↑ | Biên caption ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ambient linear | 5,111 | 7,166 | 1,4811 | 7,438 | 0,3098 |
| Projected chord | 5,222 | 7,141 | 1,4784 | 8,046 | 0,3117 |
| Geodesic SO(3) | 5,218 | 7,128 | 1,4793 | 7,957 | 0,3104 |

Geodesic trừ linear ở JPE tay **−0,0377 [−0,0761; −0,0006]** và JPE thân **+0,1074 [0,0768; 0,1387]**. Chênh PA tay **−0,00175 [−0,00777; 0,00418]**. Biên caption của hai biến thể SO(3) gần linear và CI chênh chứa 0. BLEU tăng khoảng 0,52–0,61 nhưng tỷ lệ đúng cặp giảm từ 84,5% xuống 82,2–82,9%. Kết quả không cho lợi ích nhất quán riêng của geodesic so với projected chord. Mức cải thiện JPE tay nhỏ hơn mức mất JPE thân. Giữ linear mặc định. Nguồn outputs/articulator_spectral_flow/phoenix_rotpath_{geometry,qwen}.json.

### CSL-Daily full train/dev, 16 epoch

| Model | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ | mBART nội bộ BLEU-4 ↑ | Biên caption ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bản tái hiện SignNMFlow | 5,719 | 7,381 | 6,497 | 1,333 | 5,997 | 2,139 |
| ASF Parts | 6,481 | 8,951 | 7,470 | 1,840 | 0,150 | 0,238 |
| ASF Temporal | 6,461 | 8,805 | 7,432 | 1,824 | 0,184 | 0,275 |

Cùng 1.077 dev và cùng evaluator mBART nội bộ. Fit đạt BLEU-4 4,736, fit đảo chiều 3,412 và pose tĩnh 0,116. SignNMFlow được huấn luyện với ngân sách khác. Temporal tốt hơn Parts ở bốn điểm hình học trong cùng ngân sách. Chênh ngữ nghĩa so baseline khá lớn. Finger speed ratio của hai bản 0,950 và 0,979, trong khi RMS dải thấp khoảng 0,105–0,106 so 0,178 của SignNMFlow. Vì vậy vận tốc gần fit chưa đảm bảo cấu hình ngón và câu đúng. CI hình học và phase được ghi ở phần hiệu chuẩn. Nguồn outputs/articulator_spectral_flow/csl16_mbart.json và hai metrics.json của asf_full_dev16_csl_smplx.

### Chuẩn bị How2Sign và scorer thứ hai

Đã chạy full train/dev How2Sign (protocol SOKE), Parts 8 epoch, width 192, depth 6. Đây là mốc kiểm transfer bằng cùng pipeline để xác định hướng trên ASL. Log outputs/runs/asf_full_dev8_how2sign_smplx_soke_parts.

SignSparK-BT đã clone tại commit 8dd7cdf533cd0ee5021c2c350ab4a54e6d2f4cf4. Checkpoint và native dev reference lấy theo revision đã ghim trong script. Adapter chuyển normalized SOKE-133 thành 240 chiều bằng physical SMPL-X rotations, lấy **hai hàng** đầu, cắt 40 khớp manual, giữ left-hand convention gốc. SignSparK-BT nhận fit của nguồn khác. Cần xác nhận native dev, cùng ID nếu khớp, fit SOKE, pose tĩnh và đảo thời gian trước khi đọc ranking. Nếu score fit SOKE không phân biệt được controls hoặc suy giảm mạnh so native, dùng kết quả để báo domain gap thay vì chọn mô hình. [Repo scorer](https://github.com/JianHe0628/SignSparK_BT) · [Checkpoint](https://huggingface.co/LionelLow/SignSparK_BT) · [Script adapter](../../configs/experiments/articulator_spectral_flow/score_signspark.py)

### How2Sign và hiệu chuẩn SignSparK-BT

Trên 1.722 How2Sign dev, ASF Parts 8 epoch và 15.472 update đạt **JPE thân 6,267, JPE tay 9,495, PA thân 7,237, PA tay 2,197**. Bản tái hiện SignNMFlow cùng loader dev có **7,499 / 10,851 / 8,343 / 2,354**. Đây là tín hiệu hình học trên dev của một seed. Số công bố SignNMFlow dùng official test và checkpoint khác. Cần đọc sai số theo bước DTW, độ dài và phân tích theo cặp trước khi diễn giải phần lợi ích geometry. Nguồn hai metrics.json và csl16/how2sign8 paired analysis dưới outputs/articulator_spectral_flow.

| SignSparK-BT BLEU-4 | CSL-Daily dev | How2Sign dev |
| --- | ---: | ---: |
| Native SignSparK fit, 256 clip khớp ID | 6,121 | 3,244 |
| Fit SOKE, cùng 256 clip và caption native | 5,410 | 1,605 |
| Fit SOKE, full dev | 5,296 | 1,641 |
| Fit SOKE đảo thời gian, full dev | 1,665 | 1,206 |
| Pose tĩnh từ frame đầu, full dev | 0,153 | 0,989 |
| SignNMFlow v2 trên full SOKE dev | 6,712 | 0,974 |
| ASF Parts trên full SOKE dev | 0,244 | 0,656 |
| ASF Temporal trên full SOKE dev | 0,000 | – |

Có **1.064/1.077** ID CSL và **1.650/1.722** ID How2Sign khớp native release; phép chấm chuyển miền dùng 256 ID lấy mẫu cố định mỗi tập. So native fit với caption của SOKE cho 6,087 / 3,244 trên 256 ID. Chênh caption reference chỉ giải thích rất ít khoảng cách. CSL scorer tách rõ fit, đảo thời gian và tĩnh trên dữ liệu SOKE. Hai scorer độc lập cùng xác nhận CSL ASF yếu về ngữ nghĩa. Trên How2Sign, điểm native → SOKE giảm khoảng 50% và mốc tĩnh gần hoặc cao hơn các model sinh. Thứ hạng BLEU và chrF của hai model How2Sign còn trái chiều, nên bảng không đủ để xác định model nào hiểu caption tốt hơn. Adapter áp layout 240D và giữ cadence gốc của mỗi archive, native khác fit/cadence nên phép hiệu chuẩn gộp khác biệt đó. Nguồn outputs/articulator_spectral_flow/{csl16_signspark,how2sign8_signspark}.json.

CI CSL đã hoàn tất trên 1.077 clip. Chênh PA tay Parts trừ SignNMFlow là **+0,506 [0,487; 0,526]**, Temporal **+0,490 [0,469; 0,511]**. Sai số trên mỗi bước DTW tăng tương ứng **2,90 mm** và **2,66 mm**. Cosine quỹ đạo ngón ≤3 Hz là 0,23098 ở baseline và chỉ 0,03016/0,02717 ở ASF. W1 của envelope ngón chậm lại nhỏ hơn ở cả hai ASF, nên độ khớp hướng quỹ đạo là điểm cần kiểm. Nguồn outputs/articulator_spectral_flow/csl16_{geometry,phase}.json.

### Cấu hình hai lượt kiểm tra

- How2Sign 1.722 dev: chấm hình học theo cặp và phase sau SignSparK-BT trong cùng phiên. Đích how2sign8_{geometry,phase}.json.
- CSL-Daily: fine-tune từ Temporal 16 epoch, control và trajectory loss weight 0,2. Cùng 3 epoch, không khác teacher giữa hai arm, full train/dev. Sau train tự chấm SignSparK-BT, phase và geometry. Log outputs/runs/asf_csl16_traj_{control,trajectory}. Kết quả được ghi ở phần dưới.

### Hoàn tất paired How2Sign và trajectory CSL-Daily

How2Sign có đúng **1.722** ID dev chung. ASF Parts seed 0 trừ SignNMFlow v2 trên cùng clip cho DTW-PA-JPE tay **−0,15647 [−0,17268; −0,14049]** và DTW-JPE tay **−1,35535 [−1,45350; −1,25951]**. Sau chuẩn hóa theo số bước DTW, PA tay vẫn giảm **0,508 mm [0,404; 0,615]** trên mỗi bước. DTW-PA-JPE thân theo upper-body giảm **1,042 [0,955; 1,135]**. CI 95% bootstrap theo clip cho các checkpoint này. MAE độ dài lần lượt **30,23 / 38,17 frame** cho ASF / SignNMFlow. Tốc độ ngón so fit là **0,888 / 0,437**. Cosine dải thấp ngón lần lượt **−0,0004 / 0,0032**, còn khoảng cách envelope W1 là **0,050 / 0,074**. Lợi thế hình học và thời điểm hoạt động tương đối chưa chứng minh diễn đạt đúng caption. [Geometry](../../outputs/articulator_spectral_flow/how2sign8_geometry.json) · [Phase](../../outputs/articulator_spectral_flow/how2sign8_phase.json)

Trên **1.077** CSL dev, trajectory 0,2 trừ control làm PA tay tăng **0,00136 [0,00074; 0,00197]**. Đối chiếu per-step, **+0,0068 mm [−0,0046; 0,0182]**. Cosine ngón dải thấp **0,02858 → 0,02861** và SignSparK-BT BLEU-4 **0,336 → 0,346**. Hai arm cùng được thêm ba epoch. PA tay của control giảm từ **1,824** ở Temporal 16 epoch xuống **1,730**, trong khi trajectory **1,732**. Phần cải thiện lớn đến từ tiếp tục fine-tune chung. Giữ trajectory weight 0 mặc định. [Geometry](../../outputs/articulator_spectral_flow/csl16_traj_geometry.json) · [Phase](../../outputs/articulator_spectral_flow/csl16_traj_phase.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl16_traj_signspark.json)

### Xác nhận lại trên How2Sign

- Lặp cấu hình Parts How2Sign seed 1 với 8 epoch, width 192, depth 6, batch 16, bucket window 8. Dùng cùng 30.938 train và 1.722 dev theo loader SOKE. Mục đích là đo biến động khi đổi seed huấn luyện và lấy mẫu. Log outputs/runs/asf_full_dev8_replication_how2sign_smplx_soke_parts.
- Probe checkpoint seed 0 trên 64 cặp dev. Đổi caption theo cặp, giữ độ dài dự đoán của clip nguồn và Gaussian. Đo thay đổi rotation theo part khi tráo caption và khi chỉ đổi seed. Chấm SOKE theo cùng reference và mBART nội bộ với fit, reversed, static để đánh giá độ phân giải của scorer. Nếu khác biệt geometry mà biên caption hoặc scorer chưa phân biệt được đối chứng, chỉ kết luận nhạy với text. Đích outputs/articulator_spectral_flow/how2sign8_caption_probe/paired.json.

### Lặp seed và độ nhạy caption trên How2Sign

| How2Sign dev 1.722 clip | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: |
| SignNMFlow v2, bản repo | 7,499 | 10,851 | 8,343 | 2,354 |
| ASF Parts seed 0 | 6,267 | 9,495 | 7,237 | 2,197 |
| ASF Parts seed 1 | 6,564 | 9,581 | 7,590 | 2,265 |

Cả hai seed ASF giữ lợi thế về bốn điểm hình học trên cùng loader dev. Kết quả là hai seed, khác ngân sách train với SignNMFlow và chưa có test. Nguồn metrics.json trong outputs/runs/asf_full_dev8{,_replication}_how2sign_smplx_soke_parts.

Seed 0 đổi caption trên 64 cặp có độ dài gần nhau và giữ nguyên noise cùng số frame. So swap trừ caption đúng, DTW-JPE thân tăng **0,0229 [0,0078; 0,0394]**. DTW-JPE tay tăng **0,0098 [−0,0073; 0,0273]**, PA tay **+0,00148 [−0,00160; 0,00475]**, CI 95% bootstrap theo cặp. mBART nội bộ cho BLEU-4 **1,491 → 1,005** và biên caption giảm **0,0381 [0,0097; 0,0671]** khi tráo. Tuy nhiên, tỷ lệ phân cặp đúng đều **67,2%** và biên của fit đảo ngược còn cao hơn fit xuôi. Tín hiệu caption nhỏ và chỉ scorer này có dấu hiệu phân biệt trên cohort. Chưa xác nhận khả năng đọc câu trên cả dev. Nguồn outputs/articulator_spectral_flow/how2sign8_caption_probe/paired.json.

### Hai lượt kiểm tra mới

- Lặp probe và paired metrics trên cùng 64 cặp với seed 1. Sau đó tính thống kê motion trên 1.722 clip của cả hai seed và baseline. Đích outputs/articulator_spectral_flow/how2sign8_caption_probe_seed1/paired.json và how2sign8_seed1_motion.json.
- Từ checkpoint Parts seed 0, fine-tune control và caption-response weight 0,5 với tối đa hai cặp aux mỗi batch. Hai epoch toàn bộ train, cùng cấu hình và 3.868 optimizer updates dự kiến mỗi arm, cùng 5 NFE. Sau khi có predictions full dev, tự chạy controlled swap cả hai arm và paired scorer dùng cùng 64 cặp. Log outputs/runs/asf_how2sign_response_{control,caption_response}. Đích outputs/articulator_spectral_flow/how2sign_response/paired.json.

### Hoàn tất probe seed 1 và caption-response loss

Trên seed 1, tráo caption làm góc ngón trái/phải đổi **1,41° / 1,13°**, so với **16,79° / 18,70°** nếu chỉ đổi noise. Swap trừ caption đúng cho PA tay **+0,00226 [−0,00006; 0,00489]** trên 64 cặp. Biên mBART từ **0,0910** xuống **0,0213**, còn BLEU-4 từ **0,607** lên **0,671**. Scorer phân biệt yếu và các chỉ số ngữ nghĩa chưa đồng thuận. Trên full dev, MAE độ dài hai seed **30,23 / 30,19 frame**, tốc độ ngón so fit **0,888 / 0,902**, so bản tái hiện SignNMFlow **38,17 frame / 0,437**. Nguồn outputs/articulator_spectral_flow/how2sign8_caption_probe_seed1/paired.json và how2sign8_seed1_motion.json.

| How2Sign full dev, 3.868 update | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: |
| Control | 6,380 | 9,780 | 7,333 | 2,211 |
| Caption-response weight 0,5 | 6,444 | 9,783 | 7,401 | 2,217 |

Trên cùng 64 cặp, aux loss tăng góc ngón trái/phải khi đổi caption từ **1,04° / 1,12°** lên **2,45° / 2,13°**. Reciprocal mBART margin tăng **0,0071 [−0,0084; 0,0225]**, bootstrap 95% theo cặp. BLEU-4 caption đúng từ **0,720** xuống **0,633**. So PA tay cùng toàn dev, aux không cải thiện và thua cả checkpoint trước fine-tune (2,197). Không dùng loss làm mặc định. Nguồn outputs/articulator_spectral_flow/how2sign_response/paired.json và hai metrics.json.

### Thiết lập pose teacher và guidance sớm

- Chuyển pose teacher đã kiểm ở PHOENIX sang How2Sign. Cùng checkpoint Parts seed 0, 2 epoch full train, control và pose tower frozen weight 0,5. Sau train đánh giá lại 64 cặp fixed-noise caption. Biên mBART dùng để chẩn đoán nhưng chia sẻ teacher, nên không dùng làm bằng chứng độc lập. Log outputs/runs/asf_how2sign_teacher_{control,semantic}.
- Guidance sớm trên cùng checkpoint How2Sign. Euler 3 đối chiếu Euler 3 có CFG ở hai bước đầu với gain thấp/cao 2/1 (5 NFE), so thêm Euler 5 đã có. Chấm SOKE toàn dev và probe 64 cặp. Log outputs/runs/asf_how2sign_early_{euler3,cfg2}.

### Pose teacher và guidance sớm trên How2Sign

| Full dev 1.722 clip, pose teacher | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: |
| Control, 2 epoch | 6,378 | 9,779 | 7,332 | 2,211 |
| Pose teacher 0,5, 2 epoch | 6,325 | 9,689 | 7,266 | 2,234 |

Trên 64 cặp fixed-duration/noise, biên reciprocal mBART control **0,02701**, teacher **0,02653**, chênh **−0,00048 [−0,01441; 0,01381]** theo bootstrap 95% theo cặp. BLEU-4 caption đúng **0,801 → 0,591**. Đây là readout cùng họ với teacher. Kết quả không lặp tín hiệu ngữ nghĩa dương của PHOENIX, đồng thời PA tay trên full dev tăng 0,023. Không dùng bản teacher How2Sign thay checkpoint 8 epoch. Nguồn outputs/articulator_spectral_flow/how2sign_teacher/paired.json và metrics.json.

| Full dev 1.722 clip, cùng checkpoint seed 0 | NFE | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler 5 | 5 | 6,267 | 9,495 | 7,237 | 2,197 |
| Euler 3 | 3 | 6,068 | 9,403 | 7,064 | 2,155 |
| Euler 3 + CFG 2/1 ở hai bước đầu | 5 | 6,055 | 9,420 | 7,050 | 2,156 |

Euler 3 giảm khoảng 1,9% PA tay, dùng ít hơn 40% lần đánh giá denoiser so Euler 5. Guidance làm JPE thân tiếp tục giảm nhỏ và JPE tay tăng nhỏ. Trên 64 cặp, biên reciprocal lần lượt **0,01904 / 0,01922 / 0,02815** theo thứ tự hàng. Lợi ích CFG so Euler 3 là **+0,00893 [−0,00938; 0,02798]**, chưa xác nhận. BLEU của scorer How2Sign vẫn thiếu phân giải. Chọn Euler 3 làm ứng viên đơn giản để lặp trên seed 1 trước quyết định test. Nguồn outputs/articulator_spectral_flow/how2sign_early_guidance/paired.json và metrics.json.

### Thiết lập lặp seed và pose teacher CSL-Daily

- Lặp cùng ba lịch lấy mẫu trên How2Sign seed 1. Euler 5 dùng archive hiện có. Hai lịch Euler 3 tạo archive đủ 1.722 clip và probe đúng 64 cặp. Script chấm mới báo riêng hiệu caption đúng trừ tráo theo từng arm và chênh hiệu giữa các arm, bootstrap theo cặp. Log outputs/runs/asf_how2sign_seed1_{euler3,early_cfg}.
- CSL-Daily chuyển pose teacher từ checkpoint Temporal 16 epoch. Control và candidate cùng hai epoch, weight 0 so 0,5. Sau khi chấm geometry, dùng SignSparK-BT đã hiệu chuẩn để tách scorer khỏi pose teacher mBART. Log outputs/runs/asf_csl16_pose_teacher_{control,semantic}. Điểm test vẫn để riêng cho lần chốt protocol.

### Sampler How2Sign seed 1 và pose teacher CSL-Daily

| How2Sign full dev 1.722 clip, cùng checkpoint seed 1 | NFE | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler 5 | 5 | 6,564 | 9,581 | 7,590 | 2,265 |
| Euler 3 | 3 | 6,304 | 9,433 | 7,343 | 2,227 |
| Euler 3 + early CFG 2/1 | 5 | 6,283 | 9,424 | 7,297 | 2,233 |

Euler 3 giảm PA tay ở cả seed 0 lẫn seed 1. Ở seed 1, early CFG giảm nhẹ JPE thân và tay nhưng PA tay tăng 0,006 so Euler 3. Biên reciprocal trên 64 cặp lần lượt **0,03488 / 0,02478 / 0,04382**. Early CFG trừ Euler 5 **+0,00894 [−0,01993; 0,04317]**. Euler 3 trừ Euler 5 **−0,01010 [−0,02640; 0,00584]**. CI 95% bootstrap theo cặp. Điểm này ủng hộ Euler 3 cho hình học cùng chi phí inference thấp hơn. Chưa có bằng chứng rằng CFG sớm cải thiện ngữ nghĩa. Nguồn outputs/articulator_spectral_flow/how2sign_early_guidance_seed1/paired.json và metrics.json.

Trên CSL-Daily 1.077 dev, pose teacher weight 0,5 trừ control có **JPE tay +0,02155 [0,01250; 0,03072]**, **PA tay +0,00147 [−0,00031; 0,00334]**, PA theo bước **+0,0228 mm [−0,0034; 0,0488]**. SignSparK-BT BLEU-4 **0,317 → 0,000** và chrF gần như không đổi **2,1852 → 2,1855**. BLEU-4 ở sát sàn, nên chênh lệch số thấp này không đủ để kết luận ngữ nghĩa giảm mạnh. Kết quả không ủng hộ lợi ích pose teacher trên cấu hình CSL đã chạy. Giữ mặc định tắt. Nguồn outputs/articulator_spectral_flow/csl16_pose_teacher_{geometry,signspark}.json.

### Seed thứ ba và đối chứng độ dài

- Seed 2 lặp Parts trên How2Sign protocol SOKE, cùng full train/dev, 8 epoch, batch 16, width 192, depth 6 và bucket 8. Chấm Euler 5 tương ứng hai run trước, rồi tự chấm Euler 3 cùng checkpoint. Ba seed là bước xác nhận dev, chưa đạt 5 seed của main table theo protocol repo. Sau khi có seed 2, tổng hợp mean/std riêng cho 3 và 5 NFE. Log outputs/runs/asf_full_dev8_replication_how2sign_smplx_soke_parts và asf_how2sign_seed2_euler3.
- Dùng đúng số frame do ASF Euler 3 seed 0 dự đoán cho đối chứng pose trung bình và truy hồi train bằng text. Không dùng số frame thật ở inference. Dùng baseline text_retrieval có sẵn, chọn caption train gần nhất bằng TF-IDF và nội suy clip train về độ dài đã khóa. Dự đoán và metric dùng 1.722 dev cùng SOKE evaluator. Sau đó chấm khoảng tin cậy ghép clip và dùng SignSparK-BT như bảng chẩn đoán đã hiệu chuẩn. Đích outputs/articulator_spectral_flow/how2sign_length_controls.

### Ba seed How2Sign và các đối chứng cùng độ dài

Cùng 1.722 dev, checkpoint Parts train 8 epoch, SOKE protocol. Mean ± sample SD qua seed 0, 1 và 2.

| Cấu hình | NFE | JPE thân ↓ | JPE tay ↓ | PA thân toàn skeleton ↓ | PA tay ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler 5 | 5 | 6,331 ± 0,209 | 9,515 ± 0,059 | 7,307 ± 0,255 | 2,211 ± 0,049 |
| Euler 3 | 3 | 6,126 ± 0,158 | 9,437 ± 0,036 | 7,130 ± 0,189 | 2,179 ± 0,041 |

Euler 3 giảm PA tay ở cả ba seed. Seed 2 chạy 3 NFE đạt PA tay **2,156** so **2,170** ở 5 NFE. JPE tay seed 2 tăng nhẹ **9,468 → 9,474**. Bảng này là dev và chưa phải main test table. Nguồn metrics.json của asf_full_dev8, asf_full_dev8_replication và asf_how2sign_{early,seed1,seed2}_euler3.

| Cùng độ dài seed 0 Euler 3 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASF Euler 3 | 6,068 | 9,403 | 2,155 | 0,727 | 16,525 |
| Pose trung bình | 6,218 | 10,332 | 2,162 | 0,452 | 15,494 |
| TF-IDF nearest train | 8,265 | 11,395 | 2,460 | 1,449 | 15,851 |

Pose trung bình trừ ASF trên PA tay **+0,00691 [−0,00198; 0,01602]**. Trên JPE tay **+0,9297 [0,8532; 1,0082]**. PA tay theo bước **+0,268 mm [0,205; 0,335]**. CI 95% ghép clip. ASF cải thiện rõ JPE so đối chứng tĩnh, còn PA tay tích lũy đơn lẻ chưa phân biệt được. Truy hồi trực tiếp có BLEU-4 cao hơn ASF nhưng chrF thấp hơn và bộ chấm How2Sign có domain gap. Bảng ngữ nghĩa chỉ là tín hiệu để kiểm tiếp. Nguồn outputs/articulator_spectral_flow/how2sign_length_controls/{paired_geometry,signspark}.json.

Hai tiến trình mới chạy warm-start truy hồi tại τ=0,2 và τ=0,4, cùng 256 clip dev và 3 NFE. Mỗi tiến trình có baseline Euler 3, truy hồi trực tiếp, no-donor, nearest-low, nearest-full và mismatched-low. Log và archive ở outputs/articulator_spectral_flow/how2sign_retrieval_warmstart/{tau02,tau04}. Chưa có test.

### Khởi tạo từ clip train, kết quả trên cùng 256 How2Sign dev

Cùng ID, độ dài và 3 NFE. mBART gap là biên phân biệt caption trên 126 cặp gần độ dài. Bộ chấm How2Sign có domain gap. Chênh gap với donor khác caption giúp đọc mức tín hiệu đi từ truy hồi, chưa đủ để xác nhận độ đúng của bản ký.

| Cấu hình | τ | JPE tay ↓ | PA tay ↓ | mBART BLEU-4 ↑ | Biên caption ↑ | Tốc độ ngón / fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ASF Euler 3 | 0 | 9,818 | 2,248 | 0,724 | 0,102 | 0,698 |
| Truy hồi trực tiếp | – | 11,869 | 2,537 | 2,043 | 0,439 | 0,691 |
| Không donor | 0,2 | 9,968 | 2,249 | 0,620 | 0,104 | 0,774 |
| Nearest low | 0,2 | 11,801 | 2,502 | 1,750 | 0,301 | 0,602 |
| Nearest full | 0,2 | 11,798 | 2,505 | 1,412 | 0,295 | 0,645 |
| Mismatched low | 0,2 | 11,741 | 2,546 | 0,812 | 0,064 | 0,602 |
| Không donor | 0,4 | 9,905 | 2,217 | 0,713 | 0,059 | 0,556 |
| Nearest low | 0,4 | 11,949 | 2,532 | 1,735 | 0,390 | 0,512 |
| Nearest full | 0,4 | 11,949 | 2,540 | 1,909 | 0,392 | 0,651 |
| Mismatched low | 0,4 | 11,936 | 2,582 | 0,860 | 0,031 | 0,511 |

Nearest-low trừ mismatched-low về biên caption là **+0,237 [0,144; 0,332]** ở τ 0,2 và **+0,360 [0,263; 0,453]** ở τ 0,4 (CI 95% bootstrap theo cặp). So ASF gốc, nearest-low làm PA tay xấu **+0,254 [0,215; 0,296]** ở τ 0,2 và **+0,284 [0,244; 0,326]** ở τ 0,4. So truy hồi trực tiếp, nearest-low ở τ 0,2 chỉ bớt nhẹ JPE/PA và giữ ít hơn toàn bộ biên caption. τ 0,4 không donor cải thiện PA nhưng giảm tốc độ ngón và điểm caption. Vì vậy chưa có cấu hình đạt cả mục tiêu độ tin cậy ngữ nghĩa và hình học. Nguồn outputs/articulator_spectral_flow/how2sign_retrieval_warmstart/{tau02,tau04}/paired.json.

### Hai tiến trình mới

- Giảm gain còn **0,25** trên toàn bộ 6D ở τ 0,2, giữ cùng noise scale, flow time, cohort và solver để thử giảm tác động của donor lên geometry. Giữ no-donor và mismatched-low để nhận biết cải thiện đến từ đúng caption hay chỉ từ mức năng lượng thấp hơn.
- Chỉ cấp donor cho các khớp vai–khuỷu với gain **1** tại τ 0,2. Cổ tay, ngón, biểu cảm và nhóm khác lấy trạng thái từ generator. So low/full ở đúng nhóm proximal, có mismatched-low cùng nhóm.

Cả hai chạy trên 256 clip cũ, 3 NFE. Mỗi job chấm SOKE, mBART và SignSparK-BT; scorer thứ hai được kiểm lại bằng native/fit/static/reverse trên cohort đã khóa. Nếu hình học tốt hơn nhưng hai scorer thiếu đồng thuận, đọc như thay đổi hình học. Đích outputs/articulator_spectral_flow/how2sign_retrieval_warmstart/{gain025_all,gain1_proximal}.

### Gain thấp và donor riêng vai–khuỷu

Cùng 256 clip, τ 0,2 và 3 NFE. Hai scorer cùng clip_ids_sha256.

| Cấu hình low-band | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | mBART gap ↑ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASF Euler 3 | 6,217 | 9,818 | 2,248 | 0,102 | 0,000 |
| Gain 0,25 toàn pose | 6,570 | 10,098 | 2,260 | 0,125 | 0,616 |
| Gain 1 chỉ vai–khuỷu | 7,812 | 10,440 | 2,253 | 0,074 | 0,909 |

Nearest-low trừ mismatched-low về gap cho **+0,0134 [−0,0357; 0,0613]** ở gain 0,25 và **−0,0221 [−0,0763; 0,0319]** ở vai–khuỷu, CI 95% bootstrap trên 126 cặp. Cả hai vẫn tăng JPE so ASF gốc. SignSparK-BT ở hai candidate đều thấp hơn mismatched-low tương ứng (**0,923 / 1,012**) và pose tĩnh (**1,183**). Native fit **4,202**, fit SOKE **2,272** trên các controls của cohort (native tính trên phần khớp ID), nên cần thận trọng ở điểm sát sàn. Gain nhỏ giúp giảm lỗi hình học so donor nặng nhưng chưa cho lợi ích ngữ nghĩa phân giải được. Không đưa warm-start vào cấu hình chuẩn. Nguồn outputs/articulator_spectral_flow/how2sign_retrieval_warmstart/{gain025_all,gain1_proximal}.

### Hai tiến trình tiếp theo

- How2Sign: kiểm donor adapter từ Parts seed 0, 12 token DCT donor ≤3 Hz, 2 epoch full train và cùng Euler 3. Có smoke trên 32 train/8 dev trước run lớn. Dự đoán từ Gaussian, teacher tắt ở cả control/adapter. Sau đó chấm cùng checkpoint adapter khi tắt retrieval và SignSparK-BT trên cả ba archive. Log outputs/runs/asf_how2sign_donor_adapter_{control,retrieval,off}.
- CSL-Daily: so Temporal sau 3 epoch continuation với pose trung bình và TF-IDF nearest train tại đúng độ dài do ASF dự đoán, trên toàn 1.077 dev. Đọc geometry và SignSparK-BT để phân giải liệu phần thua benchmark có đi cùng hiệu ứng của baseline tĩnh. Log outputs/runs/asf_csl_length_controls_{mean_pose,retrieval}.

### Donor adapter trên How2Sign và baseline CSL cùng độ dài

| How2Sign 1.722 dev, 3 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control tiếp tục 2 epoch | 6,178 | 9,693 | 2,17591 | 0,560 | 16,126 |
| Adapter, có retrieval | 6,183 | 9,699 | 2,17642 | 0,621 | 16,165 |
| Cùng checkpoint adapter, tắt retrieval | 6,180 | 9,699 | 2,17619 | 0,561 | 16,113 |

Bật donor gần như không đổi hình học. BLEU-4 tăng nhẹ khi bật, trong khi pose tĩnh đạt **0,989** và SOKE fit **1,641** với scorer này. Chưa có bằng chứng dùng donor context giúp ngữ nghĩa How2Sign. Không đưa adapter vào default hay dùng bảng này làm kết quả text-only. Nguồn outputs/articulator_spectral_flow/how2sign_donor_adapter_signspark.json và metrics.json.

| CSL-Daily 1.077 dev, độ dài dự đoán giống nhau | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASF Temporal + continuation | 6,181 | 8,491 | 1,730 | 0,336 | 2,200 |
| Pose trung bình | 7,299 | 10,039 | 1,859 | 0,000 | 1,261 |
| TF-IDF nearest train | 7,263 | 9,349 | 1,763 | 18,163 | 15,555 |

Nearest train trừ ASF có **JPE tay +0,857 [0,748; 0,969]** và **PA tay +0,03275 [0,01403; 0,05176]** theo CI 95% qua clip. PA tay theo bước lại chênh **0,121 mm [−0,025; 0,267]**. Phép truy hồi đạt BLEU cao hơn cả SOKE fit **5,296**, nên điểm tuyệt đối bị ảnh hưởng bởi scorer và sự khác nhau giữa pose fit/hành vi sinh. Audit hồi lại **toàn bộ 1.077 archive** đúng từ clip train và phép resample của baseline, có **2/1.077** donor trùng nguyên văn. TF-IDF cosine p10/p50/p90 **0,186 / 0,271 / 0,452**. Do đó các donor không chỉ là bản lặp chính xác của caption. Giữ kết luận trong phạm vi scorer và tập dev, chưa xem đó là độ chính xác ký hiệu. Nguồn outputs/articulator_spectral_flow/csl_length_controls/{paired_geometry,signspark,donor_audit}.json.

### Hai lần thử kết hợp retrieval và flow trên CSL-Daily

- Donor adapter có học từ checkpoint Temporal continuation, 12 token donor, 2 epoch và 5 NFE. Cùng optimizer update với control và chấm option tắt retrieval trên chính checkpoint. SignSparK-BT độc lập với training, đối chiếu cùng cohort. Log outputs/runs/asf_csl_donor_adapter_{control,retrieval,off}.
- Pilot 256 clip dùng cùng checkpoint, τ 0,2, 5 NFE và độ dài dự đoán cố định. So trực tiếp với không donor, donor DCT thấp, donor toàn dải và donor sai caption. Hai bộ chấm SignSparK-BT/mBART và geometry trên đúng ID. Audit train donor đã đạt 1.077/1.077 trước khi mở pilot. Đích outputs/articulator_spectral_flow/csl_retrieval_warmstart/tau02.

### Hai kết quả kết hợp retrieval trên CSL-Daily

| Full dev 1.077 clip, Euler 5 | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Control 2 epoch | 8,435 | 1,73062 | 0,310 | 2,198 |
| Donor context adapter bật | 8,428 | 1,72997 | 0,333 | 2,192 |
| Cùng checkpoint, tắt adapter | 8,431 | 1,73093 | 0,272 | 2,179 |

Tác động qua adapter nhỏ cả về PA/JPE và SignSparK-BT. BLEU ở sát sàn và chrF hầu như giữ nguyên. Nguồn outputs/articulator_spectral_flow/csl_donor_adapter_signspark.json và metrics.json.

| Pilot CSL 256 clip, 5 NFE, cùng độ dài | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| ASF Temporal | 6,063 | 8,276 | 1,680 | 0,000 |
| Truy hồi trực tiếp | 7,191 | 9,178 | 1,722 | 18,274 |
| τ 0,2 không donor | 6,320 | 8,735 | 1,712 | 0,000 |
| τ 0,2 nearest-low | 6,895 | 8,998 | 1,694 | 14,962 |
| τ 0,2 nearest-full | 6,901 | 9,002 | 1,693 | 14,959 |
| τ 0,2 mismatched-low | 7,380 | 9,689 | 1,847 | 1,251 |

Nearest-low cho tín hiệu donor đúng caption trên CSL rõ hơn How2Sign và có JPE tay thấp hơn truy hồi trực tiếp **0,180** theo point estimate. So ASF gốc, PA tay tăng **0,0146 [−0,0187; 0,0470]** và JPE tay tăng **0,722**. Nearest-full và nearest-low gần nhau trong cấu hình này. B-T vẫn cần đọc song song fit/reversed/static controls. Nguồn outputs/articulator_spectral_flow/csl_retrieval_warmstart/tau02/{paired,signspark}.json.

### Hai tiến trình mới

- Sweep τ **0,1** trên cùng 256 clip và 5 NFE. B-T độc lập đã xong bước đầu, nearest-low **5,115 BLEU-4**, nearest-full **5,106**, mismatched-low **0,428**. Điểm của nearest-low thấp hơn τ 0,2. Chờ geometry để biết việc giảm liều có lợi hình học hay không. Đích outputs/articulator_spectral_flow/csl_retrieval_warmstart/tau01.
- Train flow donor source **τ 0,2**, 32 token low-band và 2 epoch full train/dev từ cùng Temporal checkpoint. Smoke 32 train/8 dev trước. Control dùng cùng dropout text bằng 0, NFE 5 và số update. Sau train tự chấm bản tắt donor cùng checkpoint, SignSparK-BT và paired geometry. Log outputs/runs/asf_csl_donor_transport_{control,retrieval,off}. Chưa có kết quả train.

### Warm-start liều 0,1 và donor-source đã huấn luyện

Trên cùng 256 CSL dev, nearest-low ở τ 0,1 cho JPE tay **8,832** và PA tay **1,689**, so **8,998 / 1,694** ở τ 0,2 và **8,276 / 1,680** của ASF gốc. SignSparK-BT BLEU-4 giảm **14,962 → 5,115** khi giảm τ. mBART biên caption của nearest-low **0,919** so mismatched-low **0,209** ở τ 0,1. Liều nhẹ bớt lỗi JPE so τ 0,2, nhưng mất phần lớn lợi ích BLEU và JPE vẫn cao hơn ASF. Nguồn outputs/articulator_spectral_flow/csl_retrieval_warmstart/{tau01,tau02}.

| CSL-Daily 1.077 dev, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | PA tay mỗi bước, mm ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 2 epoch | 6,143 | 8,427 | 1,732 | 11,701 | 0,254 | 2,159 |
| Donor source τ 0,2 | 6,578 | 8,807 | 1,712 | 11,380 | 12,350 | 10,844 |
| Cùng checkpoint donor-source, tắt donor | 6,505 | 8,890 | 1,789 | 12,134 | 0,255 | 2,122 |

Chênh bật donor trừ control: PA tay **−0,02033 [−0,03773; −0,00238]**, theo bước **−0,321 mm [−0,450; −0,191]**, JPE tay **+0,37964 [0,29724; 0,46507]**, JPE thân **+0,43528 [0,36982; 0,50096]**. CI 95% bootstrap theo clip. Length MAE **26,047 / 26,038** gần nhau. Tốc độ ngón so fit **1,094 → 0,838** khi bật donor. Đây là kết quả dương về PA tay và scorer caption trên full dev, cùng với trade-off rõ ở JPE. Bản tái hiện SignNMFlow vẫn có PA tay **1,333** và JPE tay **7,381** cùng corpus. Phép truy hồi trực tiếp có BLEU-4 **18,163** ở đối chứng độ dài trước, dùng cùng scorer nhưng khác độ dài dự đoán theo checkpoint. Tắt donor là can thiệp trên cùng model ngoài phân phối train, chứng minh vai trò đường donor và không đại diện hệ thống text-only train độc lập. Nguồn outputs/articulator_spectral_flow/csl_donor_transport_{geometry,signspark}.json.

### Thiết lập lặp donor-source và gain proximal

- Fine-tune seed 1 từ cùng checkpoint Temporal gốc, control và donor source τ 0,2, mỗi arm 2 epoch full train, 32 token và 5 NFE. Seed này kiểm độ nhạy của giai đoạn tiếp tục, chưa phải pretraining seed độc lập. Sau train tự chấm SignSparK-BT và paired geometry. Log outputs/runs/asf_csl_donor_transport_seed1_{control,retrieval}.
- Gain 0,25 cho các kênh donor đầu–cổ và vai–khuỷu, giữ nguyên cổ tay/ngón. Cùng seed fine-tune 0, checkpoint Temporal gốc, donor bank, τ, update, NFE. Tái dùng control và gain 1 đã chạy. Chấm trực tiếp với hai archive để tách hiệu ứng của attenuation. Log outputs/runs/asf_csl_donor_transport_prox025_retrieval.

### Lặp donor-source và gain proximal

| CSL full dev 1.077 clip, 5 NFE | Seed fine-tune | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 0 | 6,143 | 8,427 | 1,732 | 0,254 | 2,159 |
| Donor gain 1 | 0 | 6,578 | 8,807 | 1,712 | 12,350 | 10,844 |
| Donor gain proximal 0,25 | 0 | 6,219 | 8,562 | 1,693 | 7,427 | 7,076 |
| Control | 1 | 6,151 | 8,456 | 1,743 | 0,306 | 2,245 |
| Donor gain 1 | 1 | 6,593 | 8,844 | 1,681 | 12,768 | 11,109 |

Ở seed 1, donor gain 1 trừ control giảm PA tay **0,06174 [0,04489; 0,07799]**, và giảm **0,667 mm [0,542; 0,786]** theo mỗi bước. JPE thân tăng **0,44275 [0,37670; 0,50999]** và JPE tay tăng **0,38754 [0,30200; 0,47588]**. CI 95% paired bootstrap theo clip. Cùng hướng với seed 0 về PA/JPE và điểm caption. Hai fine-tune seed xuất phát từ một checkpoint Temporal, chưa xác nhận độ nhạy của pretraining.

Ở seed 0, gain 0,25 trừ gain 1 giảm JPE thân **0,35864 [0,31259; 0,40537]**, JPE tay **0,24516 [0,19498; 0,29548]** và PA tay **0,01855 [0,01342; 0,02382]**, nhưng giảm BLEU-4 **4,923**. So control, gain 0,25 vẫn cho JPE tay cao hơn **0,1345** theo point estimate, trong khi PA tay thấp hơn **0,0389**. Hai cấu hình donor nằm trên một đánh đổi khác nhau giữa lỗi vị trí và điểm caption. Chưa gọi một cấu hình là tốt nhất toàn diện. SignNMFlow v2 trên cùng CSL dev vẫn có JPE tay **7,381** và PA tay **1,333**. Nguồn outputs/articulator_spectral_flow/csl_donor_transport_{seed1,prox025}_{geometry,signspark}.json.

### Thiết lập gain 0,25 và 0,50

- **Gain proximal 0,25, fine-tune seed 1.** Cùng checkpoint gốc, τ 0,2, 32 donor token, 5 NFE và hai epoch. So với control và gain 1 đã hoàn tất ở seed 1. Kiểm hướng thay đổi ở cả PA tay, JPE và BLEU.
- **Gain proximal 0,50, fine-tune seed 0.** Cùng các điều kiện trên. So với control, gain 1 và số của gain 0,25 trên cùng 1.077 ID. Kiểm liệu mức trung gian giữ được nhiều điểm caption hơn mà vẫn thu hẹp JPE.

Các run mới tự lưu metrics geometry ghép cặp và SignSparK-BT. Log outputs/runs/asf_csl_donor_transport_{seed1_prox025,prox050}_retrieval. Đây đều là so trên official dev. Chưa mở test.

### Lặp gain 0,25 và thử gain 0,50

| CSL-Daily dev 1.077 clip, 5 NFE | Seed fine-tune | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 0 | 6,143 | 8,427 | 1,732 | 0,254 | 2,159 |
| Donor gain 0,25 | 0 | 6,219 | 8,562 | 1,693 | 7,427 | 7,076 |
| Donor gain 0,50 | 0 | 6,321 | 8,619 | 1,700 | 10,147 | 9,125 |
| Donor gain 1 | 0 | 6,578 | 8,807 | 1,712 | 12,350 | 10,844 |
| Control | 1 | 6,151 | 8,456 | 1,743 | 0,306 | 2,245 |
| Donor gain 0,25 | 1 | 6,255 | 8,621 | 1,676 | 7,699 | 7,223 |
| Donor gain 1 | 1 | 6,593 | 8,844 | 1,681 | 12,768 | 11,109 |

Gain 0,25 ở seed 1 giảm JPE thân **0,3381 [0,2923; 0,3845]**, JPE tay **0,2230 [0,1709; 0,2759]** và PA tay **0,00499 [0,00069; 0,00927]** so gain 1. PA mỗi bước chênh **−0,039 mm [−0,084; 0,003]**. BLEU-4 giảm **5,069**. Đánh đổi gần giống seed 0, và mức tăng PA tích lũy nhỏ hơn seed 0. Gain 0,50 ở seed 0 giảm JPE thân **0,2565 [0,2272; 0,2856]**, JPE tay **0,1881 [0,1541; 0,2215]** và PA tay **0,01210 [0,00878; 0,01546]** so gain 1. So gain 0,25, gain 0,50 có BLEU-4 cao hơn **2,720** và JPE tay cao hơn **0,057**. CI là bootstrap 95% trên cùng clip ở các đối chiếu đã tính. Các mức gain nằm trên một đánh đổi phù hợp chiều, chưa có mức thống trị cả PA, JPE và BLEU. Nguồn outputs/articulator_spectral_flow/csl_donor_transport_{seed1_prox025,prox050}_{geometry,signspark}.json.

### Thiết lập kiểm tra gain 0,50

- Lặp gain **0,50** với fine-tune seed 1 và checkpoint Temporal continuation cũ. Giữ τ 0,2, 32 token, hai epoch và 5 NFE. Chấm SignSparK-BT cùng gain 0,25, 1 và control của seed 1, paired geometry trực tiếp với gain 0,25. Log outputs/runs/asf_csl_donor_transport_seed1_prox050_retrieval.
- Huấn luyện **Temporal seed 1 độc lập** trên toàn CSL train, 16 epoch, width 192, depth 6, batch 16 và bucket 8. Sau đó so control và gain 0,50 với cùng checkpoint độc lập, hai epoch và 5 NFE. Đối chứng trong nhánh độc lập có cùng ngân sách. Checkpoint họ cũ từng dùng thêm ba epoch continuation trước fine-tune donor, nên không quy chênh trực tiếp giữa họ cũ và mới riêng cho seed pretraining. Log outputs/runs/asf_full_dev16_independent_csl_smplx_temporal và asf_csl_donor_transport_independent_prox050_{control,retrieval}.

Cả hai tự lưu geometry và SignSparK-BT trên official dev. Chưa mở test.

### Gain 0,50 trên checkpoint độc lập

| CSL-Daily dev 1.077 clip, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cùng Temporal gốc, fine-tune seed 1, gain 0,25 | 6,255 | 8,621 | 1,676 | 7,699 | 7,223 |
| Cùng Temporal gốc, fine-tune seed 1, gain 0,50 | 6,370 | 8,691 | 1,676 | 9,747 | 8,818 |
| Temporal độc lập seed 1, control 2 epoch | 6,158 | 8,438 | 1,749 | 0,000 | 2,178 |
| Temporal độc lập seed 1, gain 0,50 | 6,372 | 8,699 | 1,671 | 10,199 | 9,152 |

Gain 0,50 trừ gain 0,25 ở fine-tune seed 1 cho **JPE tay +0,06986 [0,04279; 0,09587]**, **PA tay −0,00028 [−0,00269; 0,00217]**, BLEU-4 **+2,04836**. Trên checkpoint độc lập, gain 0,50 trừ control cho **JPE thân +0,21441 [0,16562; 0,26522]**, **JPE tay +0,26104 [0,19289; 0,32939]**, **PA tay −0,07814 [−0,09397; −0,06177]** và **PA tay mỗi bước −0,774 mm [−0,891; −0,653]**. CI 95% ghép clip. Chênh BLEU-4 và PA đi cùng nhau trên cả checkpoint cũ và độc lập, trong khi JPE vẫn là hạn chế. Các checkpoint có lịch pretraining khác nhau nên không gộp làm ba seed hoàn toàn đồng nhất. Nguồn outputs/articulator_spectral_flow/csl_donor_transport_{seed1_prox050,independent_prox050}_{geometry,signspark}.json.

### Hai thí nghiệm tiếp theo

- **Euler 3 so với Euler 5 trên hai checkpoint gain 0,50.** Tái dùng archive Euler 5 của gain 0,50 seed 0 và checkpoint Temporal độc lập. Euler 3 giữ cùng đầu đường τ, donor bank, độ dài dự đoán và noise. Chấm SignSparK-BT và paired geometry trên toàn bộ dev. Đích outputs/articulator_spectral_flow/csl_donor_prox050_sampler_{seed0,independent}_{geometry,signspark}.json.
- **Loss JPE endpoint có trọng số u².** Thêm weight 0,05 trên vị trí khớp thân và bàn tay đã căn root, từ cùng checkpoint donor gain 0,50 seed 0. Smoke trước khi mở full train/dev. Control và candidate cùng 2 epoch, 5 NFE và donor bank. Sau train so geometry, BLEU và archive trước fine-tune. Log outputs/runs/asf_csl_donor_jpe_{control,endpoint_jpe}.

Cả hai đều là dev. Chưa mở test.

### Giảm NFE và loss vị trí cuối đoạn

| CSL dev 1.077 clip, donor gain 0,50 | NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoint họ gốc seed 0 | 5 | 6,321 | 8,619 | 1,700 | 10,147 |
| Cùng checkpoint | 3 | 6,025 | 8,324 | 1,659 | 7,455 |
| Checkpoint huấn luyện độc lập seed 1 | 5 | 6,372 | 8,699 | 1,671 | 10,199 |
| Cùng checkpoint | 3 | 6,072 | 8,369 | 1,639 | 7,836 |

Euler 3 trừ Euler 5 giảm JPE tay **0,29484 [0,26931; 0,32124]** và PA tay **0,04090 [0,03716; 0,04495]** ở checkpoint họ gốc. Checkpoint độc lập giảm **0,33053 [0,30714; 0,35447]** và **0,03141 [0,02822; 0,03474]** tương ứng. CI 95% theo clip. BLEU-4 mất **2,692 / 2,363**. Đây là đánh đổi inference từ cùng model và nguồn điều kiện. Nguồn outputs/articulator_spectral_flow/csl_donor_prox050_sampler_{seed0,independent}_{geometry,signspark}.json.

Loss endpoint JPE weight 0,05 trừ control cùng 2 epoch làm **JPE thân +0,00602 [0,00345; 0,00872]**, **JPE tay +0,00976 [0,00625; 0,01337]** và **PA tay +0,00300 [0,00235; 0,00370]**. SignSparK-BT BLEU-4 **9,417 → 9,448**. Không cải thiện hình học, nên giữ loss tắt mặc định. So checkpoint trước fine-tune, cả hai arm continuation đều mất một phần điểm caption. Nguồn outputs/articulator_spectral_flow/csl_donor_jpe_{geometry,signspark}.json.

### Hai tiến trình kế tiếp

- **Euler 4**, cả hai checkpoint donor gain 0,50. Giữ donor/noise/độ dài, đối chiếu mốc Euler 3 và Euler 5 bằng cùng scorer. Chấm paired geometry và SignSparK-BT trên 1.077 dev. Đích outputs/articulator_spectral_flow/csl_donor_prox050_euler4_{seed0,independent}_{geometry,signspark}.json.
- **Ghép dải hai nghiệm** trên checkpoint họ gốc seed 0. Kiểm nghiệm mọi ID và frame count trước khi ghép. So đồ hình DCT thấp, DCT cao, low chỉ cổ tay/ngón và midpoint trên đúng 1.077 dev với Euler 3/5. Đây là phân tích offline trên archive đã ghép, tương đương 8 NFE nếu dùng online, không tuyên bố matched-compute với hai nghiệm đơn. Đích outputs/articulator_spectral_flow/csl_donor_solver_bands.

Cả hai dùng official dev, chưa mở test.

### Euler 4 và nguyên nhân temporal-band của đánh đổi

| Checkpoint gain 0,50 | NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Họ gốc seed 0 | 3 | 6,025 | 8,324 | 1,659 | 7,455 |
| Họ gốc seed 0 | 4 | 6,178 | 8,484 | 1,678 | 8,805 |
| Họ gốc seed 0 | 5 | 6,321 | 8,619 | 1,700 | 10,147 |
| Checkpoint độc lập seed 1 | 3 | 6,072 | 8,369 | 1,639 | 7,836 |
| Checkpoint độc lập seed 1 | 4 | 6,233 | 8,554 | 1,657 | 9,784 |
| Checkpoint độc lập seed 1 | 5 | 6,372 | 8,699 | 1,671 | 10,199 |

Euler 4 nằm giữa hai mốc ở mọi điểm trên cả hai checkpoint. So Euler 3, JPE tay tăng **0,1601 [0,1430; 0,1772]** ở checkpoint gốc và **0,1857 [0,1701; 0,2019]** ở checkpoint độc lập. BLEU-4 tăng **1,349 / 1,949**. Nguồn outputs/articulator_spectral_flow/csl_donor_prox050_euler4_{seed0,independent}_{geometry,signspark}.json.

| Ghép theo cặp Euler 3/5 trên 1.077 clip seed 0 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Euler 3 | 6,025 | 8,324 | 1,659 | 7,455 |
| Euler 5 | 6,321 | 8,619 | 1,700 | 10,147 |
| Dải ≤3 Hz từ Euler 5 | 6,316 | 8,617 | 1,702 | 10,203 |
| Dải >3 Hz từ Euler 5 | 6,032 | 8,317 | 1,661 | 7,312 |
| Chỉ dải ≤3 Hz cổ tay/ngón từ Euler 5 | 6,025 | 8,506 | 1,701 | 8,694 |
| Midpoint trong chart | 6,154 | 8,450 | 1,674 | 8,697 |

Ghép low từ Euler 5 vào Euler 3 làm JPE tay tăng **0,2931 [0,2679; 0,3192]** và PA tay tăng **0,0430 [0,0395; 0,0468]**, đồng thời phục hồi gần như toàn bộ BLEU-4. Ghép high chỉ giảm JPE tay **0,0077 [0,0040; 0,0114]** và không phục hồi điểm caption. Low chỉ cổ tay/ngón phục hồi **1,239 BLEU-4**, còn JPE thân gần Euler 3 và JPE tay tăng **0,1813 [0,1695; 0,1933]**. CI 95% bootstrap theo clip. Các kết quả cho thấy hình học và scorer caption cùng nhạy với dải thấp, nên ghép low/high đơn giản chưa loại được đánh đổi. Nguồn outputs/articulator_spectral_flow/csl_donor_solver_bands/{geometry,signspark}.json.

### Hai lượt chạy tiếp theo

- **Lưới Euler 3 không đều**, checkpoint Temporal độc lập gain 0,50, p=0,6 và 1,8 so cùng checkpoint lưới đều. Giữ τ, noise, donor, predicted length và ba lần gọi model. Chấm SOKE cùng SignSparK-BT. Đích outputs/articulator_spectral_flow/csl_donor_warped3_{geometry,signspark}.json.
- **Tách DC khỏi slow dynamics** trong chênh lệch Euler 5−Euler 3 seed 0. Chấm năm can thiệp DC, dynamics, DC chỉ cổ tay/ngón, dynamics chỉ cổ tay/ngón và dynamics nhóm proximal trên 1.077 dev. Không sinh thêm từ model, dùng archive đã ghép, có chi phí ghép hai nghiệm 8 NFE nếu triển khai online. Đích outputs/articulator_spectral_flow/csl_donor_solver_dc.

Cả hai dùng official dev. Chưa mở test.

### Lưới Euler không đều và tách DC trên CSL-Daily dev

| Checkpoint độc lập, 3 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Lưới đều | 6,072 | 8,369 | 1,639 | 7,836 |
| Dồn bước về cuối, p=0,6 | 5,940 | 8,218 | 1,670 | 3,814 |
| Dồn bước về đầu, p=1,8 | 6,373 | 8,593 | 1,653 | 9,371 |

So lưới đều, p=0,6 giảm JPE tay **0,1510 [0,1268; 0,1750]** nhưng tăng PA tay **0,0301 [0,0250; 0,0348]**. p=1,8 tăng JPE tay **0,2241 [0,2009; 0,2483]** và PA tay **0,0140 [0,0112; 0,0169]**. Không có lịch thống trị lưới đều ở cả ba chỉ số tay và BLEU-4. Nguồn outputs/articulator_spectral_flow/csl_donor_warped3_{geometry,signspark}.json.

| Ghép phần chênh từ Euler 5 vào Euler 3, seed 0 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Euler 3 | 6,025 | 8,324 | 1,659 | 7,455 |
| Chỉ DC | 6,138 | 8,436 | 1,679 | 8,201 |
| Chỉ chuyển động ≤3 Hz bỏ DC | 6,220 | 8,519 | 1,693 | 9,639 |
| DC chỉ cổ tay/ngón | 6,025 | 8,390 | 1,679 | 7,949 |
| Chuyển động chậm chỉ cổ tay/ngón | 6,025 | 8,440 | 1,692 | 8,389 |
| Chuyển động chậm chỉ proximal | 6,219 | 8,408 | 1,659 | 8,539 |

Slow dynamics khôi phục **2,184 BLEU-4** so Euler 3, trong khi DC khôi phục **0,746**. Ghép phần proximal dynamic tăng **1,084 BLEU-4**, PA tay chỉ tăng **0,00024**, nhưng JPE tay tăng **0,0837 [0,0688; 0,0996]**. CI 95% theo clip. Đây là chẩn đoán offline về chênh lệch giữa hai nghiệm, tương đương 8 NFE nếu sinh cả hai. Chưa chứng minh các thành phần sẽ có cùng tác dụng khi tách ở donor source. Nguồn outputs/articulator_spectral_flow/csl_donor_solver_dc/{geometry,signspark}.json.

### Tách DC và chuyển động chậm tại donor source

Đã khởi chạy hai đối chứng full train/dev CSL từ cùng checkpoint Temporal continuation seed 0. Một nhánh chỉ truyền donor dynamics ≤3 Hz, gain DC/dynamics 0/1. Nhánh kia chỉ truyền DC, gain 1/0. Cả hai giữ τ 0,2, gain proximal 0,50, 32 donor token, hai epoch và Euler 5. So với control và donor đầy đủ vốn đã có trên cùng cohort. Các job tự chấm paired geometry và SignSparK-BT. Log outputs/runs/asf_csl_donor_transport_prox050_dc{0dyn1,1dyn0}_retrieval. Chưa có kết quả test.

### Tách DC và chuyển động chậm ở donor source

| CSL-Daily dev 1.077 clip, 5 NFE, seed fine-tune 0 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control, không donor | 6,143 | 8,427 | 1,732 | 0,254 | 2,159 |
| Donor đầy đủ, DC/dynamics 1/1 | 6,321 | 8,619 | 1,700 | 10,147 | 9,125 |
| Chỉ chuyển động ≤3 Hz, DC/dynamics 0/1 | 6,243 | 8,512 | 1,696 | 5,903 | 5,960 |
| Chỉ tư thế trung bình, DC/dynamics 1/0 | 6,234 | 8,503 | 1,708 | 0,766 | 2,390 |

Cả hai nhánh tách thành phần làm JPE tay giảm so donor đầy đủ, lần lượt **0,1073 [0,0648; 0,1520]** với dynamics và **0,1163 [0,0636; 0,1708]** với DC. Chênh PA tay lần lượt **−0,0033 [−0,0115; 0,0050]** và **+0,0082 [−0,0042; 0,0207]**. CI 95% bootstrap qua cùng clip. Điểm caption của dynamics mạnh hơn chỉ DC. Cấu hình đầy đủ vẫn cho BLEU/chrF cao hơn cả hai nhánh tách. Do các hệ được fine-tune riêng, kết quả không định lượng phép cộng độc lập giữa hai thành phần. Nguồn outputs/articulator_spectral_flow/csl_donor_transport_dc{0dyn1,1dyn0}_{geometry,signspark}.json.

### Hai lượt chạy mới

- **Giảm DC còn 0,5, dynamics giữ 1.** CSL-Daily cùng checkpoint Temporal continuation seed 0, τ 0,2, gain proximal 0,5, 32 token, hai epoch và 5 NFE. Đối chiếu không donor, đầy đủ và dynamics-only trên 1.077 clip; đây là điểm trung gian để kiểm xem có giữ được caption mà giảm JPE. Log outputs/runs/asf_csl_donor_transport_prox050_dc05dyn1_retrieval.
- **Kéo dài 2 → 8 epoch fine-tune**, từ hai checkpoint tương ứng control và donor đầy đủ gain proximal 0,5 của Temporal độc lập seed 1. Resume optimizer, RNG và donor bank của mỗi arm, giữ dữ liệu, LR, dropout và 5 NFE. Chạy tuần tự hai arm trong một job. So hiệu ứng donor ở cùng ngân sách 8 epoch, lưu cả mốc 2 epoch để nhận biết chênh do thời lượng train. Log outputs/runs/asf_csl_independent_long8_{control,retrieval}.

Toàn bộ là official dev. Chưa mở test.

### Giảm DC còn 0,5 và kéo dài fine-tune 2 → 8 epoch

| CSL-Daily dev 1.077 clip, seed 0, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Control không donor | 6,143 | 8,427 | 1,732 | 0,254 |
| Donor đầy đủ | 6,321 | 8,619 | 1,700 | 10,147 |
| Donor chỉ dynamics | 6,243 | 8,512 | 1,696 | 5,903 |
| Donor DC 0,5 / dynamics 1 | 6,277 | 8,571 | 1,692 | 9,066 |

Half-DC trừ donor đầy đủ cho với CI 95% qua clip **JPE tay −0,04786 [−0,06651; −0,03042]**, **PA tay −0,00735 [−0,00989; −0,00482]** và **PA tay mỗi bước −0,0481 mm [−0,0807; −0,0164]**. Half-DC dùng một điểm đánh đổi giữa bỏ DC và giữ toàn bộ. Nguồn outputs/articulator_spectral_flow/csl_donor_transport_dc05dyn1_{geometry,signspark}.json.

| Checkpoint Temporal độc lập seed 1, CSL-Daily dev | Fine-tune epoch | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 2 | 6,158 | 8,438 | 1,749 | 0,000 |
| Donor | 2 | 6,372 | 8,699 | 1,671 | 10,199 |
| Control | 8 | 6,127 | 8,443 | 1,753 | 0,327 |
| Donor | 8 | 6,246 | 8,586 | 1,668 | 9,102 |

Ở 8 epoch, donor trừ control cho **JPE thân +0,11973 [0,07540; 0,16586]**, **JPE tay +0,14296 [0,07838; 0,20853]**, **PA tay −0,08491 [−0,10104; −0,06797]**, và **PA tay/bước −0,881 mm [−0,996; −0,759]**. Khoảng cách JPE tay với control thu hẹp từ **0,261** xuống **0,143** khi tăng fine-tune, còn donor BLEU-4 giảm **1,097**. Đây là paired evaluation từ một checkpoint độc lập với matched update ở từng budget, chưa phải CI qua nhiều pretraining seed. Nguồn outputs/articulator_spectral_flow/csl_independent_long8_{geometry,signspark}.json.

### Hai lượt chạy tiếp theo

- So **Euler 3/4/5** trên donor 8 epoch, checkpoint độc lập. Dùng cùng noise, độ dài và donor. Dùng lại control8 5 NFE và donor8 Euler 5. Hai lịch ngắn chạy tuần tự và tự chấm SOKE, SignSparK-BT trên cả cohort. Đích outputs/articulator_spectral_flow/csl_independent_long8_sampler_{geometry,signspark}.json.
- **Medoid trong các bản ký train của cùng caption** thay cho bản đứng đầu index; giữ nguyên chọn caption. Cùng checkpoint Temporal độc lập, seed fine-tune 1, hai epoch, τ 0,2, gain proximal 0,5 và 5 NFE. Tái dùng control2 và donor2 chọn bản đầu từ các lượt đã hoàn tất. Không đưa pose dev vào bank. Đích outputs/articulator_spectral_flow/csl_independent_medoid_{geometry,signspark}.json.

### Sampler ở fine-tune 8 epoch và chọn donor medoid

| CSL-Daily dev 1.077 clip, Temporal pretrain độc lập | NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control 8 epoch | 5 | 6,127 | 8,443 | 1,753 | 0,327 |
| Donor 8 epoch | 5 | 6,246 | 8,586 | 1,668 | 9,102 |
| Donor 8 epoch | 4 | 6,105 | 8,454 | 1,652 | 8,340 |
| Donor 8 epoch | 3 | 5,952 | 8,286 | 1,630 | 6,302 |

Với cùng donor checkpoint 8 epoch, Euler 3 trừ Euler 5 có **JPE tay −0,29950 [−0,32722; −0,27168]** và **PA tay −0,03844 [−0,04233; −0,03472]**; BLEU-4 giảm **2,800**. Euler 4 trừ Euler 5 có **JPE tay −0,13144 [−0,14499; −0,11856]** và **PA tay −0,01597 [−0,01769; −0,01438]**; BLEU-4 giảm **0,762**. CI 95% bootstrap theo clip. So donor Euler 3 với control Euler 5 cho điểm vị trí thấp hơn, nhưng hai arm khác NFE. Phải chấm thêm control cùng 3 NFE để phân giải hiệu ứng donor. Nguồn outputs/articulator_spectral_flow/csl_independent_long8_sampler_{geometry,signspark}.json.

| Chọn donor, cùng checkpoint độc lập và fine-tune 2 epoch | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ | chrF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chọn clip theo thứ tự index, 5 NFE | 6,372 | 8,699 | 1,671 | 10,199 | 9,152 |
| Chọn medoid, 5 NFE | 6,356 | 8,695 | 1,660 | 10,050 | 9,039 |

Medoid trừ chọn clip theo index cho **PA tay −0,01119 [−0,01719; −0,00516]**, **JPE tay −0,00444 [−0,04491; 0,03697]** và BLEU-4 **−0,149**. Lợi ích chỉ rõ ở PA tay. Giữ chọn theo index làm mặc định cho đến khi kết quả ở NFE khác và các seed độc lập đủ rõ. Nguồn outputs/articulator_spectral_flow/csl_independent_medoid_{geometry,signspark}.json.

### Hai lượt chạy tiếp theo

- **NFE khớp 3.** Chấm lại control 8 epoch và donor medoid 2 epoch ở Euler 3. Dùng lại archive donor8 Euler 3 và donor2 chọn theo index Euler 3. Đối chiếu control8 với donor8 cùng budget và medoid2 với first2 cùng budget; không gộp hai cặp như một ablation chung. Đích outputs/articulator_spectral_flow/csl_independent_matched_euler3_{geometry,signspark}.json.
- **Temporal độc lập 16 → 32 epoch.** Resume cùng train seed, optimizer, RNG, cấu hình và chọn checkpoint theo flow loss dev. Sau đó fine-tune control và donor τ 0,2, gain proximal 0,5, 32 token trong 2 epoch, 5 NFE, cùng checkpoint pretrain mới. So hai arm với nhau và với mốc pretrain 16 epoch riêng. Đích outputs/articulator_spectral_flow/csl_independent_temporal32_donor_{geometry,signspark}.json.

Hai lượt chỉ dùng dữ liệu train và official dev. Chưa mở test.

### 3 NFE khớp giữa các arm và pretrain 32 epoch

| CSL-Daily dev 1.077 clip, độc lập seed 1, 3 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Control 8 epoch | 5,920 | 8,230 | 1,754 | 0,000 |
| Donor 8 epoch | 5,952 | 8,286 | 1,630 | 6,302 |
| Donor chọn theo index 2 epoch | 6,072 | 8,369 | 1,639 | 7,836 |
| Donor medoid 2 epoch | 6,060 | 8,378 | 1,628 | 7,780 |

Donor 8 trừ control 8 cùng 3 NFE có **JPE thân +0,03199 [−0,00270; 0,06753]**, **JPE tay +0,05595 [0,00153; 0,11129]**, **PA tay −0,12426 [−0,13897; −0,10935]** và **PA tay mỗi bước −1,402 mm [−1,509; −1,290]**. CI 95% bootstrap theo clip. Điểm JPE thấp hơn control Euler 5 trước đó không còn đúng khi control chạy cùng 3 NFE. Lợi ích PA tay và BLEU-4 vẫn giữ. Medoid ở 3 NFE cũng có point estimate PA tốt hơn donor chọn theo index khoảng 0,012, JPE tay xấu hơn 0,010 và BLEU-4 giảm 0,056. Chưa có paired CI trực tiếp giữa hai cách chọn donor ở 3 NFE. Nguồn outputs/articulator_spectral_flow/csl_independent_matched_euler3_{geometry,signspark}.json.

| Temporal độc lập pretrain 32 epoch, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Pretrain | 6,361 | 8,607 | 1,763 | 0,230 |
| Fine-tune control 2 epoch | 6,142 | 8,432 | 1,734 | 0,398 |
| Fine-tune donor 2 epoch | 6,382 | 8,718 | 1,675 | 10,482 |

Donor trừ control có **JPE thân +0,23948 [0,19125; 0,29136]**, **JPE tay +0,28629 [0,21616; 0,35529]**, **PA tay −0,05871 [−0,07439; −0,04214]** và **PA tay/bước −0,636 mm [−0,751; −0,515]**. So nhánh pretrain 16 epoch, donor 32 có BLEU-4 **10,482 so 10,199**, nhưng JPE tay **8,718 so 8,699** và PA tay **1,675 so 1,671**. Ngân sách pretrain lớn hơn chưa tạo bước nhảy ở các mốc này. Nguồn outputs/articulator_spectral_flow/csl_independent_temporal32_donor_{geometry,signspark}.json.

### Pretrain 32 epoch ở 3 NFE và donor dropout

| CSL-Daily dev 1.077 clip, Temporal pretrain 32 epoch | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Control 3 NFE | 5,935 | 8,208 | 1,735 | 0,482 |
| Donor 3 NFE | 6,090 | 8,392 | 1,639 | 8,125 |
| Control 5 NFE | 6,142 | 8,432 | 1,734 | 0,398 |
| Donor 5 NFE | 6,382 | 8,718 | 1,675 | 10,482 |

Cùng 3 NFE, donor trừ control có JPE thân **+0,155 [0,117; 0,195]**, JPE tay **+0,183 [0,127; 0,238]**, PA tay **−0,096 [−0,110; −0,081]** và PA tay mỗi bước **−1,062 mm [−1,168; −0,951]**. CI 95% bootstrap theo clip. Tăng NFE từ 3 lên 5 ở donor tăng BLEU-4 2,357 điểm, đồng thời tăng cả JPE tay và PA tay. Nguồn outputs/articulator_spectral_flow/csl_temporal32_nfe_{geometry,signspark}.json.

| CSL-Daily dev 1.077 clip, Temporal pretrain 16 epoch, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Dropout 0%, bật donor | 6,372 | 8,699 | 1,671 | 10,199 |
| Dropout 20%, bật donor | 6,458 | 8,842 | 1,697 | 10,899 |
| Dropout 0%, tắt donor | 6,389 | 8,570 | 1,743 | 0,000 |
| Dropout 20%, tắt donor | 6,377 | 8,585 | 1,671 | 0,217 |
| Control text-only | 6,158 | 8,438 | 1,749 | 0,000 |

Cùng bật donor, dropout 20% tăng BLEU-4 0,701 điểm, JPE tay **+0,142 [0,121; 0,165]** và PA tay **+0,026 [0,023; 0,028]** so với dropout 0%. Khi tắt donor, điểm PA tay của model có dropout 20% thấp hơn model dropout 0% khoảng 0,072, trong khi BLEU-4 chỉ đạt 0,217. Nguồn outputs/articulator_spectral_flow/csl_independent_donor_drop20_{geometry,signspark}.json.

### Gain donor lúc suy luận và lúc huấn luyện

| CSL-Daily dev 1.077 clip, seed fine-tune 1, 5 NFE | Gain suy luận | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dropout nhị phân 20% | 0 | 6,377 | 8,585 | 1,671 | 0,217 |
| Dropout nhị phân 20% | 0,35 | 6,310 | 8,546 | 1,623 | 1,215 |
| Dropout nhị phân 20% | 0,70 | 6,362 | 8,677 | 1,655 | 6,512 |
| Dropout nhị phân 20% | 1 | 6,458 | 8,842 | 1,697 | 10,899 |
| Gain liên tục, xác suất 40% | 0,70 | 6,356 | 8,674 | 1,662 | 6,508 |
| Gain liên tục, xác suất 40% | 1 | 6,466 | 8,856 | 1,704 | 11,046 |

Trên checkpoint dropout nhị phân, gain 0,35 trừ gain 1 cho JPE tay **−0,296 [−0,352; −0,240]**, PA tay **−0,073 [−0,084; −0,064]** và PA tay mỗi bước **−0,477 mm [−0,560; −0,397]**. Gain 0,70 trừ gain 1 cho JPE tay **−0,164 [−0,192; −0,137]**, PA tay **−0,041 [−0,046; −0,038]** và PA tay mỗi bước **−0,323 mm [−0,365; −0,282]**. CI 95% bootstrap theo clip. Nguồn outputs/articulator_spectral_flow/csl_donor_drop20_gain_sweep_{geometry,signspark}.json.

Cả hai chế độ huấn luyện có gain kỳ vọng 0,8. Ở gain suy luận 1, gain liên tục tăng BLEU-4 **0,147**, JPE tay **+0,014 [0,006; 0,023]** và PA tay **+0,007 [0,006; 0,008]** so với dropout nhị phân. Ở gain 0,70, BLEU-4 chênh khoảng 0,004 điểm và JPE tay chênh khoảng 0,004 theo point estimate. Nguồn outputs/articulator_spectral_flow/csl_independent_donor_uniform40_{geometry,signspark}.json.

### Gain DC và chuyển động chậm, cùng 5 NFE

| CSL-Daily dev 1.077 clip, dropout 20%, seed fine-tune 1 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| DC 1 / dynamics 1 | 6,458 | 8,842 | 1,697 | 10,899 |
| DC 0,70 / dynamics 1 | 6,386 | 8,763 | 1,684 | 10,327 |
| DC 1 / dynamics 0,70 | 6,442 | 8,783 | 1,677 | 7,036 |
| DC 0,70 / dynamics 0,70 | 6,362 | 8,677 | 1,655 | 6,512 |

Từ mốc cả hai gain 0,70, khôi phục riêng chuyển động chậm tăng BLEU-4 **3,816** điểm, còn khôi phục riêng DC tăng **0,525**. So với gain đầy đủ, giảm riêng DC cho chênh JPE thân **−0,073**, JPE tay **−0,078**, PA tay **−0,013** và BLEU-4 **−0,572** theo point estimate. Đây là can thiệp trên cùng checkpoint, noise, predicted length và NFE. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_band_gain_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_band_gain_signspark.json)

| Cùng checkpoint pretrain, dropout 20%, seed fine-tune 0 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Gain toàn donor 1 | 6,440 | 8,764 | 1,726 | 11,165 |
| Gain toàn donor 0,70 | 6,340 | 8,634 | 1,689 | 6,948 |
| Gain toàn donor 0,35 | 6,289 | 8,532 | 1,650 | 1,381 |

Ở seed fine-tune 0, gain 0,35 trừ gain 1 cho **JPE tay −0,232 [−0,283; −0,183]**, **PA tay −0,076 [−0,086; −0,067]** và **PA tay mỗi bước −0,507 mm [−0,592; −0,424]**. Gain 0,70 trừ gain 1 cho **JPE tay −0,130 [−0,151; −0,109]** và **PA tay −0,037 [−0,041; −0,034]**. CI 95% bootstrap theo clip. Chiều thay đổi hình học và BLEU-4 lặp lại ở hai seed fine-tune của cùng một checkpoint pretrain. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_gain_seed0_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_gain_seed0_signspark.json)

### Giảm riêng DC ở seed 0 và giảm DC khi huấn luyện

| CSL-Daily dev 1.077 clip, dropout 20%, seed fine-tune 0, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| DC 1 / dynamics 1 | 6,440 | 8,764 | 1,726 | 11,165 |
| DC 0,70 / dynamics 1 | 6,378 | 8,715 | 1,713 | 10,265 |
| DC 0,35 / dynamics 1 | 6,329 | 8,684 | 1,703 | 9,288 |
| DC 0,70 / dynamics 0,70 | 6,340 | 8,634 | 1,689 | 6,948 |

So với gain đầy đủ, riêng DC 0,70 cho **JPE tay −0,049 [−0,061; −0,036]** và **PA tay −0,013 [−0,015; −0,011]**. Riêng DC 0,35 cho **JPE tay −0,080 [−0,109; −0,052]** và **PA tay −0,023 [−0,028; −0,018]**. CI 95% bootstrap theo clip. Giảm DC riêng về 0,70 cùng chiều với seed 1 ở JPE tay, PA tay và BLEU-4, với cùng checkpoint pretrain. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_dc_gain_seed0_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_dc_gain_seed0_signspark.json)

| Seed fine-tune 1, dropout 20%, 5 NFE, dynamics 1 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| DC 1 khi train và suy luận | 6,458 | 8,842 | 1,697 | 10,899 |
| DC 0,70 từ lúc train | 6,403 | 8,786 | 1,689 | 10,495 |
| DC 0,70 chỉ lúc suy luận | 6,386 | 8,763 | 1,684 | 10,327 |

Ở cùng gain suy luận 0,70, giảm DC từ lúc train tăng BLEU-4 **0,167** điểm, JPE tay **+0,023 [0,010; 0,037]** và PA tay **+0,005 [0,003; 0,007]** so với chỉ giảm DC lúc suy luận. Hai checkpoint dự đoán độ dài riêng. CI 95% bootstrap theo clip. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_dc070_train_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_dc070_train_signspark.json)

### Giảm DC ở 3 NFE và theo nhóm khớp

| CSL-Daily dev 1.077 clip, dropout 20%, seed fine-tune 1 | NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| DC 1 | 3 | 6,138 | 8,484 | 1,651 | 8,865 |
| DC 0,70 | 3 | 6,070 | 8,390 | 1,637 | 8,070 |
| DC 1 | 5 | 6,458 | 8,842 | 1,697 | 10,899 |
| DC 0,70 | 5 | 6,386 | 8,763 | 1,684 | 10,327 |

Cùng 3 NFE, giảm DC từ 1 xuống 0,70 cho **JPE thân −0,068 [−0,078; −0,057]**, **JPE tay −0,094 [−0,112; −0,077]**, **PA tay −0,014 [−0,017; −0,012]** và BLEU-4 **−0,795** điểm. Cùng DC 1, Euler 3 trừ Euler 5 cho **JPE tay −0,358 [−0,381; −0,335]**, **PA tay −0,046 [−0,049; −0,043]** và BLEU-4 **−2,035** điểm. CI 95% bootstrap theo clip. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_dc_nfe_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_dc_nfe_signspark.json)

| CSL-Daily dev, dropout 20%, seed fine-tune 0, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| DC 1 | 6,440 | 8,764 | 1,726 | 11,165 |
| DC 0,35 toàn pose | 6,329 | 8,684 | 1,703 | 9,288 |
| DC 0,35 riêng vai–khuỷu | 6,335 | 8,714 | 1,727 | 11,020 |
| DC 0,35 riêng cổ tay–ngón | 6,487 | 8,748 | 1,700 | 9,642 |

Giảm DC vai–khuỷu trừ DC 1 cho **JPE thân −0,105 [−0,127; −0,085]**, **JPE tay −0,050 [−0,075; −0,026]**, **PA tay +0,001 [−0,001; 0,002]** và BLEU-4 **−0,145** điểm. Giảm DC cổ tay–ngón cho **PA tay −0,026 [−0,031; −0,021]**, **JPE thân +0,047 [0,039; 0,055]** và BLEU-4 **−1,523** điểm. CI 95% bootstrap theo clip. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_regional_dc_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_regional_dc_signspark.json)

### Lặp giảm DC vai–khuỷu và xếp hạng lại donor

| CSL-Daily dev 1.077 clip, dropout 20%, seed fine-tune 1 | NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| DC đầy đủ | 3 | 6,138 | 8,484 | 1,651 | 8,865 |
| DC 0,35 riêng vai–khuỷu | 3 | 6,037 | 8,394 | 1,651 | 8,560 |
| DC đầy đủ | 5 | 6,458 | 8,842 | 1,697 | 10,899 |
| DC 0,35 riêng vai–khuỷu | 5 | 6,324 | 8,728 | 1,698 | 10,835 |

Ở 3 NFE, giảm DC vai–khuỷu cho **JPE thân −0,101 [−0,122; −0,081]** và **JPE tay −0,089 [−0,119; −0,061]**. PA tay chênh **+0,0005 [−0,0008; 0,0017]**. CI 95% bootstrap theo clip. Ở cùng 5 NFE, chênh point estimate là **−0,135** JPE thân, **−0,113** JPE tay, **+0,002** PA tay và **−0,064** BLEU-4. Chiều JPE lặp lại ở hai seed fine-tune cùng checkpoint pretrain. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_dc_nfe_seed1_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_dc_nfe_seed1_signspark.json)

| Chọn donor, cùng checkpoint seed 1 và 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF ký tự top-1 | 6,458 | 8,842 | 1,697 | 10,899 |
| mBART rerank top-8 | 6,419 | 8,794 | 1,679 | 8,804 |

Rerank đổi donor ở **574/797 caption duy nhất**. Chênh JPE tay **−0,048 [−0,122; 0,026]**, PA tay **−0,018 [−0,035; −0,002]**, PA tay mỗi bước **−0,086 mm [−0,206; 0,030]** và BLEU-4 **−2,096** điểm. CI 95% bootstrap theo clip. Giảm PA theo tổng DTW đi kèm khoảng tin cậy bao gồm 0 ở số đo trên mỗi bước. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_mbart_rerank_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_mbart_rerank_signspark.json)

### Hai solver ở 4 NFE và ngưỡng TF-IDF cho rerank

| CSL-Daily dev 1.077 clip, dropout 20%, seed 1 | NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler 3, DC vai–khuỷu 0,35 | 3 | 6,037 | 8,394 | 1,651 | 8,560 |
| Euler 4, DC vai–khuỷu 0,35 | 4 | 6,187 | 8,588 | 1,681 | 10,195 |
| Euler 4, DC đầy đủ | 4 | 6,304 | 8,692 | 1,680 | 10,302 |
| Midpoint 2, DC vai–khuỷu 0,35 | 4 | 6,654 | 9,069 | 1,780 | 11,084 |
| Euler 5, DC vai–khuỷu 0,35 | 5 | 6,324 | 8,728 | 1,698 | 10,835 |

Cùng 4 NFE và giảm DC vai–khuỷu, midpoint trừ Euler cho **JPE tay +0,481 [0,463; 0,500]**, **PA tay +0,100 [0,097; 0,103]** và BLEU-4 **+0,889** điểm. Trong hai lượt Euler 4, giảm DC vai–khuỷu cho **JPE thân −0,117 [−0,142; −0,095]**, **JPE tay −0,105 [−0,137; −0,073]**, **PA tay +0,001 [−0,001; 0,002]** và BLEU-4 **−0,107** điểm so với DC đầy đủ. CI 95% bootstrap theo clip. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_solver4_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_solver4_signspark.json)

| Chọn donor, cùng checkpoint seed 1, 5 NFE | Số caption đổi donor | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF top-1 | 0 | 6,458 | 8,842 | 1,697 | 10,899 |
| mBART top-8 không ngưỡng | 574 | 6,419 | 8,794 | 1,679 | 8,804 |
| mBART top-8, ngưỡng 0,80 | 268 | 6,426 | 8,783 | 1,691 | 10,950 |
| mBART top-8, ngưỡng 0,95 | 74 | 6,465 | 8,842 | 1,697 | 11,152 |

So với top-1, ngưỡng 0,80 cho **JPE tay −0,059 [−0,108; −0,008]**, **PA tay −0,006 [−0,017; 0,005]** và BLEU-4 **+0,050** điểm. Ngưỡng 0,95 cho BLEU-4 **+0,253** điểm, với JPE tay **+0,001 [−0,027; 0,028]**. CI 95% theo clip cho geometry. Các chênh lệch BLEU-4 ở bảng này là point estimate. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_mbart_lexical_gate_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_mbart_lexical_gate_signspark.json)

### Rerank kết hợp giảm DC và lặp ở seed fine-tune 0

| CSL-Daily dev 1.077 clip, seed fine-tune 1, Euler 4 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF top-1, DC đầy đủ | 6,304 | 8,692 | 1,680 | 10,302 |
| TF-IDF top-1, DC vai–khuỷu 0,35 | 6,187 | 8,588 | 1,681 | 10,195 |
| Rerank 0,80, DC đầy đủ | 6,274 | 8,637 | 1,674 | 10,354 |
| Rerank 0,80, DC vai–khuỷu 0,35 | 6,184 | 8,572 | 1,675 | 10,173 |

Phương án kết hợp trừ mốc TF-IDF top-1, DC đầy đủ cho **JPE thân −0,119 [−0,156; −0,083]**, **JPE tay −0,120 [−0,170; −0,069]**, **PA tay −0,004 [−0,015; 0,006]** và **BLEU-4 −0,129 [−0,632; 0,396]**. So với chỉ giảm DC vai–khuỷu, thêm rerank 0,80 hạ JPE tay **0,016** và BLEU-4 chênh **−0,022** theo point estimate. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_rerank_euler4_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_rerank_euler4_signspark.json)

| Cùng checkpoint pretrain, seed fine-tune 0, Euler 5 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF top-1 | 6,440 | 8,764 | 1,726 | 11,165 |
| mBART top-8, ngưỡng 0,80 | 6,407 | 8,729 | 1,718 | 11,402 |
| mBART top-8, ngưỡng 0,95 | 6,442 | 8,764 | 1,725 | 11,467 |

Ngưỡng 0,80 cho **JPE tay −0,035 [−0,084; 0,013]** và **BLEU-4 +0,237 [−0,155; 0,665]** so với top-1. Ngưỡng 0,95 cho **BLEU-4 +0,301 [0,103; 0,512]** và **JPE tay +0,0002 [−0,027; 0,028]**. CI 95% bootstrap theo clip cho hình học và theo 797 nhóm caption tham chiếu cho BLEU-4. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_mbart_lexical_gate_seed0_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_mbart_lexical_gate_seed0_signspark.json)

### Rerank 0,95 kết hợp giảm DC và backbone pretrain độc lập

| CSL-Daily dev 1.077 clip, pretrain và fine-tune seed 1, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF top-1, DC đầy đủ | 6,458 | 8,842 | 1,697 | 10,899 |
| TF-IDF top-1, DC vai–khuỷu 0,35 | 6,324 | 8,728 | 1,698 | 10,835 |
| Rerank 0,95, DC đầy đủ | 6,465 | 8,842 | 1,697 | 11,152 |
| Rerank 0,95, DC vai–khuỷu 0,35 | 6,332 | 8,738 | 1,699 | 11,124 |

So với top-1, DC đầy đủ, nhánh ghép cho **JPE thân −0,126 [−0,155; −0,098]**, **JPE tay −0,104 [−0,146; −0,062]**, **PA tay +0,002 [−0,004; 0,008]** và **BLEU-4 +0,225 [−0,171; 0,664]**. Chỉ rerank 0,95 cho **BLEU-4 +0,253 [0,060; 0,460]**. Hiệu ứng BLEU dương của riêng rerank lặp qua hai seed fine-tune cùng backbone pretrain. [Hình học](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_rerank095_euler5_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_donor_drop20_arms_rerank095_euler5_signspark.json)

| Backbone Temporal pretrain độc lập seed 0, fine-tune seed 0, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Text-only, 2 epoch | 6,186 | 8,463 | 1,739 | 0,000 |
| Donor top-1, DC đầy đủ, 2 epoch | 6,442 | 8,768 | 1,737 | 11,026 |
| Cùng donor, rerank 0,95 và DC vai–khuỷu 0,35 | 6,347 | 8,733 | 1,738 | 10,962 |

Donor top-1 trừ text-only cho **JPE tay +0,305 [0,230; 0,382]**, **PA tay −0,002 [−0,020; 0,016]**, **PA tay mỗi bước −0,181 mm [−0,312; −0,049]** và **BLEU-4 +11,026 [10,125; 11,998]**. Nhánh ghép trừ donor top-1 cho **JPE thân −0,094 [−0,122; −0,070]**, **JPE tay −0,035 [−0,073; 0,001]** và **BLEU-4 −0,064 [−0,366; 0,254]**. CI 95% bootstrap theo clip cho hình học, theo caption tham chiếu cho BLEU-4. [Hình học](../../outputs/articulator_spectral_flow/csl_independent_pretrain_seed0_donor_replication_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_independent_pretrain_seed0_donor_replication_signspark.json)

### Cùng 3 NFE và thời điểm bắt đầu đường donor trên backbone độc lập

| CSL-Daily dev 1.077 clip, pretrain và fine-tune seed 0 | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Text-only, Euler 3 | 5,992 | 8,265 | 1,736 | 0,333 |
| Donor top-1, τ 0,20, Euler 3 | 6,106 | 8,429 | 1,681 | 9,109 |
| Donor rerank 0,95 và DC vai–khuỷu 0,35, Euler 3 | 6,052 | 8,426 | 1,682 | 8,952 |
| Bản tái hiện SignNMFlow, cấu hình sinh riêng | 5,719 | 7,381 | 1,333 | 6,712 |

Donor top-1 trừ text-only ở cùng 3 NFE cho **JPE tay +0,164 [0,103; 0,227]**, **PA tay −0,055 [−0,070; −0,039]**, **PA tay mỗi bước −0,794 mm [−0,913; −0,675]** và **BLEU-4 +8,776 [7,915; 9,725]**. So với bản tái hiện SignNMFlow cùng dev, donor top-1 có BLEU-4 cao hơn **2,397** và JPE tay cao hơn **1,049** theo point estimate. [Hình học](../../outputs/articulator_spectral_flow/csl_independent_pretrain_seed0_matched_euler3_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_independent_pretrain_seed0_matched_euler3_signspark.json)

| Cùng pretrain độc lập seed 0, 2 epoch fine-tune, 5 NFE | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | SignSparK-BT BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Text-only | 6,186 | 8,463 | 1,739 | 0,000 |
| Donor τ 0,10 | 6,303 | 8,545 | 1,688 | 2,889 |
| Donor τ 0,20 | 6,442 | 8,768 | 1,737 | 11,026 |
| Donor τ 0,30 | 6,565 | 8,854 | 1,730 | 14,503 |

So với τ 0,20, τ 0,10 cho **JPE tay −0,224 [−0,257; −0,191]**, **PA tay −0,048 [−0,055; −0,042]** và **BLEU-4 −8,136 [−9,065; −7,296]**. τ 0,30 cho **JPE tay +0,086 [0,065; 0,108]**, **PA tay −0,007 [−0,011; −0,004]** và **BLEU-4 +3,477 [2,909; 4,122]**. Chênh PA tay mỗi bước ở τ 0,30 là **−0,021 mm [−0,060; 0,017]**. CI 95% bootstrap theo clip cho hình học, theo caption tham chiếu cho BLEU-4. [Hình học](../../outputs/articulator_spectral_flow/csl_independent_pretrain_seed0_source_time_geometry.json) · [SignSparK-BT](../../outputs/articulator_spectral_flow/csl_independent_pretrain_seed0_source_time_signspark.json)

### Hai lượt đang chạy

- **τ 0,30 ở cùng 3 NFE.** Chấm lại checkpoint τ 0,30 với DC đầy đủ và DC vai–khuỷu 0,35. Dùng lại τ 0,20 và text-only ở Euler 3. Giữ cùng backbone, seed nhiễu và quy tắc truy hồi top-1. Đích outputs/articulator_spectral_flow/csl_seed0_tau030_euler3_{geometry,signspark}.json.
- **Khớp hệ số donor giữa τ 0,20 và 0,30.** Áp gain 2/3 cho cả DC lẫn dynamics ở τ 0,30, đưa tích τ × gain về 0,20. So một nhánh có gain này từ lúc fine-tune hai epoch với nhánh chỉ giảm gain khi suy luận. Dùng lại hai mốc gain 1 ở τ 0,20 và 0,30. Mọi nhánh dùng 5 NFE, dropout 20% khi train và proximal gain 0,5. Đích outputs/articulator_spectral_flow/csl_seed0_tau030_matched_donor_weight_{geometry,signspark}.json.

Chưa mở test.
