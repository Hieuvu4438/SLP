# Kết quả và chẩn đoán Multi-Mask JEPA + Compact RAE trên PHOENIX

## Material Passport

- Origin Skill `academic-research-suite/experiment-agent`
- Origin Mode `validate`, phân tích artifact và đối chiếu checkpoint
- Origin Date `2026-12-07`, Asia/Ho_Chi_Minh
- Verification Status `ANALYZED`, kiểm số liệu lưu sẵn và trọng số xuất từ từng stage
- Version `phoenix_full_seed17_v1`
- Phạm vi gồm một lượt train PHOENIX, seed 17, năm stage và hai lần chấm end-to-end đã lưu. Báo cáo không sử dụng kết quả test để chọn checkpoint hay chạy lại benchmark.

## Kết quả chính

**Test PHOENIX, 642/642 clip**. Multi-Mask đạt **5,49789 DTW-JPE thân và 7,03546 DTW-JPE tay**. DTW-PA-JPE tay là **1,37791**. Trên dev 20 fps, tỷ lệ tốc độ và gia tốc ngón/tay so với reference gần 1, trong khi DTW cao hơn ba baseline được chấm lại cùng điều kiện. Các tỷ lệ đó phản ánh mức chuyển động tổng thể quanh cổ tay và không xác định tay có chuyển động đúng đoạn câu. [Metrics test](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/metrics_test.json) · [Metrics dev](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/validation.json) · [Giao thức chấm](SOKE_EVALUATION_PROTOCOL.md).

Ba điểm cần kiểm tra trước khi đổi kiến trúc. **C1** chọn teacher ở 4k theo loss với mục tiêu EMA thay đổi theo checkpoint. Chưa có so sánh khả năng đọc pose giữa teacher sớm và muộn trên cùng mẫu. **C2/C3** cho thấy codec tái dựng cải thiện, nhưng kết quả hiện có không đo trực tiếp phần chất lượng mất khi decoder nhận latent do flow sinh. **C4** có khoảng cách train–dev tăng rõ sau 26k. Đây là tín hiệu mạnh nhất trong log huấn luyện để ưu tiên kiểm tra checkpoint, chất lượng latent sinh và mức bám text. Đường loss C4 chưa xác định được nguyên nhân của khoảng cách DTW so với baseline. [Log đầy đủ](PHOENIX_SEED17_TRAINING.csv).

## 1. Dữ liệu, cấu hình và checkpoint

Train vòng đầy đủ trên **7.092 clip PHOENIX**, với **519 clip dev**. Đầu vào là SOKE SMPL-X ở cadence gốc 25 fps, chuyển sang 20 fps cho train. Dùng 40 khớp manual gồm 10 body, 15 tay trái, 15 tay phải. Mỗi frame có 240 giá trị rot6d trước chuẩn hóa. Patch gồm 2 frame. C1 lấy crop 64/96/128/192. C2–C4 và head độ dài dùng toàn clip. Manifest train/dev của lượt này có 100% coverage manual, mỗi split có SHA-256 manual riêng cho từng clip. Độ dài tại 20 fps của train là 8–378 frame, median 87. Dev là 13–217 frame, median 82. Test audit khớp đủ 642 ID và kiểm train/dev ID không giao với test. [Manifest](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/manifest.json) · [Audit nguồn dữ liệu](../../../outputs/multimask_jepa_rae_audit/sources.json) · [Phép chấm test](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/evaluate_test.py).

Một GPU RTX 5880 Ada, BF16, batch hiệu dụng 32. AdamW dùng betas 0,9/0,99, weight decay 0,01, grad clip 1,0 và cosine schedule sau warmup. C1/C2 dùng LR đỉnh `2e-4`, warmup 2k. C3 dùng `1e-4`, warmup 500. C4 dùng `2e-4`, warmup 3k. Head độ dài dùng `2e-4`, warmup 500. Mã nguồn train được pin bằng snapshot và checksum. Ở C2 step 20k, job resume từ checkpoint, cache pose trong RAM và tăng trần microbatch 4 → 16, token budget 12.800 → 51.200 qua `MULTIMASK_FAST_BATCH=1`. Việc gom batch thay đổi nhóm padding và thứ tự phép tính ngẫu nhiên. Thông số `microbatch: 4` trong YAML là giá trị trước override runtime. Batch hiệu dụng giữ 32. [Config](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/config.resolved.yaml) · [Job launcher](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/run.sh) · [Checksum snapshot](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/source.sha256).

| Stage | Update hoàn tất | Checkpoint dùng | Chỉ số chọn trên dev | Giá trị cuối | Thời gian stage từ log | Đỉnh PyTorch GiB |
|---|---:|---:|---:|---:|---:|---:|
| C1 encoder/predictor/teacher EMA | 80.000 | 4.000 | 0,05045 Smooth L1 latent | 0,05484 | 17h02m | 1,69 |
| C2 compressor + decoder | 80.000 | 46.000 | 0,11379 loss codec | 0,12285 | 14h20m | 3,87 |
| C3 decoder refinement | 15.000 | 4.000 | 0,11082 loss codec | 0,11147 | 2h07m | 3,60 |
| C4 flow | 100.000 | 26.000 | 0,68358 MSE vận tốc latent | 0,77679 | 5h14m | 2,70 |
| Duration head | 10.000 | 4.000 | 12,33719 MAE frame | 12,59345 | 4m47s | 1,85 |

Job chạy **285.000 update**, từ 16:56:40 ngày 05/12 đến 07:50:43 ngày 07/12, khoảng **38h54m** tính cả khởi tạo, resume và chấm dev. Thời gian C2 cộng hai đoạn trước/sau resume, vì đồng hồ trong log bắt đầu lại ở 20k. Khoảng 18k→20k mất 1.461,65 giây, khoảng 22k→24k mất 1.006,33 giây. Các số VRAM là peak allocated của PyTorch trong log. Một lần lấy mẫu `nvidia-smi` sau resume cho 8.350 MiB đối với tiến trình, gồm bộ nhớ driver/allocator. Lượt chấm dev cuối mất 166 giây. [Job log](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/job.log) · [CSV theo checkpoint](PHOENIX_SEED17_TRAINING.csv).

Kiểm trực tiếp bằng `torch.equal` xác nhận 161 tensor/buffer của teacher C1-best bằng encoder của C2-best. Toàn bộ encoder và 37 tensor/buffer compressor giữ nguyên giữa C2-best và C3-best. Trong `model.pt`, decoder, flow và duration khớp từng tensor với C3-best, C4-best và length-best tương ứng, gồm 131, 183 và 5 tensor/buffer. Ba buffer thống kê latent cũng khớp `latent_stats.pt`. `*.latest.pt` giữ trạng thái cuối để resume. [Trainer chọn checkpoint](../training.py) · [Đóng gói checkpoint inference](../method.py).

## 2. Đọc log huấn luyện

[CSV 148 mốc](PHOENIX_SEED17_TRAINING.csv) giữ mọi số có trong [JSONL gốc](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/metrics.jsonl), theo 41 mốc C1, 41 C2, 9 C3, 51 C4 và 6 duration. Cột rỗng nghĩa là stage không log metric đó. Các giá trị CSV dùng dấu chấm thập phân.

- `train.*` tổng hợp từ `train_window_start_step` đến `step`, theo cách tính của trainer. Điểm train ở mốc 1 đo update đầu. `dev.*` là phép chạy trên dev của checkpoint tại mốc ghi. Đây là một corpus nên `dev.selection_score` bằng loss dev ở C1–C4 hoặc `dev.mae_frames` ở duration.
- `elapsed_seconds` và `peak_allocated_cuda_mib` bắt đầu lại khi vào stage hoặc resume. `segment_start_after_step` bằng 20.000 ở phần C2 sau resume. Dùng chênh thời gian trong cùng đoạn để tính giây/update.
- `train.grad_norm` là chuẩn gradient trả về trước clipping. `frames_per_update` và `observed_patches_per_update` ghi ngân sách quan sát. Các cột theo mask dùng định nghĩa ở mục C1. Giảm loss có ý nghĩa trong đúng objective và cùng cách lấy reference của stage đó. Mức tuyệt đối giữa C1, C2 và C4 không đo cùng đại lượng.
- Dev đặt lại RNG cố định cho mỗi lần chấm. Giá trị `train.loss` lấy từ optimizer windows và có train-mode dropout. Việc thay microbatch ở C2 có thể ảnh hưởng nghiệm số và cách ghép trong batch. So sánh codec chính bên dưới dùng checkpoint sau khi đã tăng microbatch. [Cách log, chọn và resume](../training.py).

## 3. C1 — Mask sampler, encoder, EMA teacher và predictor

Encoder online có width 192, 6 heads, 2 block local và 4 block global. Predictor width 128, 4 heads, 3 block. Mỗi crop chọn một họ mask. Sampler che cả patch 2 frame tại các joint đã chọn và giữ tối thiểu 20% slot quan sát được, với context ở từng part nếu có dữ liệu. SPM/TAM lấy motion event theo biến thiên cổ tay và góc ngón tay. Các event là heuristic chuyển động, chưa được đối chiếu với ranh giới gloss. Teacher EMA đọc pose sạch tại các slot có dữ liệu, tạo target latent đã layer-normalize. Predictor dự đoán target từ các slot visible của encoder online. Smooth L1 có trọng số confidence và tổng hợp theo part. [Sampler](../masks.py) · [Encoder](../encoder.py) · [JEPA](../jepa.py).

| Update | Train loss | Dev loss | Xáo context | Dự đoán latent hằng | Phương sai teacher cùng vị trí |
|---|---:|---:|---:|---:|---:|
| 1 | 0,54010 | 0,53876 | 0,53881 | 0,30986 | 0,05505 |
| 2.000 | 0,10999 | 0,05863 | 0,12726 | 0,33208 | 0,13022 |
| **4.000** | **0,05013** | **0,05045** | 0,13287 | 0,36152 | 0,14534 |
| 10.000 | 0,07264 | 0,07110 | 0,26847 | 0,37256 | 0,31078 |
| 20.000 | 0,08931 | 0,08296 | 0,32968 | 0,38490 | 0,38825 |
| 40.000 | 0,07785 | 0,06523 | 0,38922 | 0,40338 | 0,44808 |
| 60.000 | 0,07073 | 0,05713 | 0,40384 | 0,40477 | 0,46167 |
| 80.000 | 0,06766 | 0,05484 | 0,40464 | 0,40421 | 0,46163 |

Xáo context hoán đổi khoảng 88,64% slot visible tương thích giữa các clip trong batch dev. Vị trí target vẫn giữ nguyên. Dự đoán hằng dùng trung bình target trong batch. Khoảng cách giữa prediction thật và xáo context tăng từ **0,08242 ở 4k** lên **0,34980 ở 80k**. Cùng lúc, phương sai teacher tăng từ **0,14534** lên **0,46163**. Encoder late-stage có dấu hiệu sử dụng context trong nhiệm vụ JEPA. Chọn teacher chỉ theo raw dev loss khi target EMA thay đổi có thể ưu tiên một target dễ dự đoán hơn. Probe cùng clip và cùng thiết lập giữa teacher 4k, checkpoint muộn và random encoder mới xác định được lựa chọn nào giúp codec.

| Họ mask | Xác suất | Mask ratio dev | Slot bị che / clip | Tỷ lệ fallback dev | Loss dev 4k | Loss dev 80k |
|---|---:|---:|---:|---:|---:|---:|
| HAM, 1–2 ngón một tay | 30% | 6,89% | 114,08 | 0,00% | 0,04522 | 0,02490 |
| CAM, một tay hoặc chuỗi cánh tay | 25% | 11,26% | 183,04 | 0,00% | 0,06155 | 0,04455 |
| SPM, đoạn chuyển động với mốc | 25% | 12,97% | 186,14 | 1,57% | 0,04497 | 0,07670 |
| TAM, quanh điểm chuyển tiếp | 15% | 15,95% | 230,65 | 0,00% | 0,05172 | 0,09831 |
| Random, nhóm khớp ngẫu nhiên theo đoạn | 5% | 7,11% | 114,39 | 0,00% | 0,04564 | 0,05162 |

Mask ratio là tỷ lệ slot patch–joint khả dụng bị che trong các clip được giao cho họ đó. Tỷ lệ fallback tính theo lượt lấy mẫu của từng họ. SPM và TAM có nhiều target hơn HAM, độ dài và context cũng khác. TAM có loss cao nhất ở 80k, phù hợp việc che vùng chuyển tiếp trên nhiều khớp, nhưng bảng này chưa đo tác động của từng họ lên đầu ra text-to-pose. HAM tập trung vào ngón và CAM thường ưu tiên tay. Thân có target qua SPM/TAM, random và một phần CAM. Hiện chưa có đối chứng chuyên mask thân. [Log theo họ mask](PHOENIX_SEED17_TRAINING.csv).

**Probe teacher được chọn (4k)**. Ridge readout theo joint/subframe, fit trên 24 train clip và chấm trên 24 dev clip cùng cách lấy mẫu rải theo chỉ số, với crop giữa tối đa 96 frame. Input là pose sạch.

| Chỉ số | Thân | Tay trái | Tay phải |
|---|---:|---:|---:|
| Rotation MSE chuẩn hóa | 0,01946 | 0,01900 | 0,01786 |
| MSE dự đoán trung bình từ train | 0,97249 | 0,98837 | 0,95892 |
| Fingertip MPJPE Euclid trong hệ tọa độ cổ tay, mm | — | 3,657 | 3,863 |

Covariance đã center theo joint/time có effective rank **19,92**, 191 eigenvalue trên ngưỡng tương đối `1e-6`, trace **38,90** trong probe này. Encoder clean giữ thông tin pose đủ để linear readout tái dựng trên mẫu probe. Đối chứng pilot trên **8 dev clip** cho fingertip trái/phải **1,396/1,451 mm** với structured mask, **1,396/1,451 mm** với random khớp số slot/span, **1,399/1,452 mm** với random encoder. Các nhánh JEPA pilot có 24 update. Pilot và full run dùng tập probe khác, nên không dùng chênh lệch tuyệt đối giữa hai bảng để suy ra chất lượng C1 thay đổi. Các số pilot sát nhau và chưa cô lập được lợi ích của mask. [Probe đầy đủ](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/c1.probe.json) · [Code probe](../diagnostics.py) · [Pilot structured](../../../outputs/multimask_jepa_rae_probe_structured/c1.probe.json) · [Pilot random matched](../../../outputs/multimask_jepa_rae_probe_random_matched/c1.probe.json) · [Pilot random encoder](../../../outputs/multimask_jepa_rae_probe_random_encoder/c1.probe.json).

## 4. C2/C3 — Compressor, decoder, loss hình học và độ phủ latent

C2 đóng băng teacher EMA 4k. Compressor pool theo part để mỗi patch còn 3 token thân/trái/phải, mỗi token **64 chiều**. Decoder dùng width 192, 2 block local, 2 block global và phục hồi 40 rotation từ các part token. C3 khởi tạo từ C2-best 46k, đóng băng cả compressor và encoder, chỉ train decoder. Config C3 của lượt này có `noise_stds=[0.0]`. Đây là clean refinement. Stats latent fit trên train khi đã khóa compressor và được lưu trước C3, sau đó dùng lại ở C4. [Codec](../codec.py) · [Loss hình học](../pose.py) · [Luồng stage](../training.py).

| Stage và update | Train total | Dev total | rot6 | Geo rad | FK m | Hand m | Location m | Velocity m/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C2 · 1 | 1,54604 | 1,53780 | 0,50583 | 0,38478 | 0,06203 | 0,02132 | 0,06869 | 0,50683 |
| C2 · 10k | 0,20885 | 0,18642 | 0,05013 | 0,08506 | 0,00750 | 0,00262 | 0,00584 | 0,13957 |
| C2 · 20k | 0,15119 | 0,14123 | 0,03418 | 0,06845 | 0,00595 | 0,00202 | 0,00441 | 0,11282 |
| C2 · 40k | 0,12178 | 0,11457 | 0,02674 | 0,06057 | 0,00457 | 0,00187 | 0,00325 | 0,09596 |
| **C2 · 46k** | **0,12048** | **0,11379** | 0,02642 | 0,06010 | 0,00455 | 0,00189 | 0,00325 | 0,09392 |
| C2 · 60k | 0,13914 | 0,12357 | 0,03000 | 0,06423 | 0,00479 | 0,00210 | 0,00353 | 0,09817 |
| C2 · 80k | 0,13350 | 0,12285 | 0,02949 | 0,06332 | 0,00473 | 0,00209 | 0,00360 | 0,09782 |
| C3 · 1 | 0,11673 | 0,11374 | 0,02642 | 0,06009 | 0,00454 | 0,00189 | 0,00324 | 0,09392 |
| **C3 · 4k** | **0,11693** | **0,11082** | 0,02557 | 0,05913 | 0,00443 | 0,00184 | 0,00312 | 0,09256 |
| C3 · 15k | 0,12088 | 0,11147 | 0,02584 | 0,05930 | 0,00441 | 0,00184 | 0,00316 | 0,09369 |

Các cột thành phần là **dev chưa nhân trọng số**. Objective thực tế là `rot6 + 0.1*geo + 5*fk + 10*hand + 5*location + 0.25*velocity`. Rotation Smooth L1 trên rot6d đã chuẩn hóa với kênh biến thiên, geo là góc SO(3). Các lỗi vị trí là trung bình trị tuyệt đối theo tọa độ, không dùng chuẩn Euclid của MPJPE. FK xét tọa độ tương đối thân, hand là sai số đầu ngón trong hệ cổ tay, location dùng cổ tay và chênh hai cổ tay, velocity lấy sai khác frame cặp hợp lệ nhân FPS. Các chỉ số này đo tái dựng khi encoder nhận pose thật. Tại C3-best, đóng góp có trọng số lần lượt xấp xỉ **0,02557 / 0,00591 / 0,02217 / 0,01843 / 0,01561 / 0,02314**. [Định nghĩa loss](../pose.py) · [Giá trị gốc](PHOENIX_SEED17_TRAINING.csv).

C2 giảm nhanh đến 20k và cải thiện tiếp đến 46k. Tổng dev ở 80k cao hơn best **8,0%** với nhiều thành phần cùng tăng, còn train cũng tăng so với cửa sổ 46k. Log chưa đủ phân biệt dao động tối ưu với thay đổi codec representation ở cuối lịch. C3 giảm khoảng **2,6%** total so với C2-best. Lợi ích nhỏ nhưng thấy ở cả rotation, location và velocity tại checkpoint được chọn. Lượt này chưa có DTW end-to-end đối chứng bỏ C3 hay DTW riêng của oracle codec, nên chưa quy được phần cải thiện cho chất lượng khi latent do flow tạo.

| Part latent | Slot đầy đủ | Effective rank trước chuẩn hóa | Effective rank sau chuẩn hóa | Rank ngưỡng tương đối `1e-6` | Trace trước → sau |
|---|---:|---:|---:|---:|---:|
| Thân (64D) | 1.189 | 14,66 | 17,33 | 64 | 4,450 → 62,733 |
| Trái (64D) | 1.189 | 14,75 | 18,30 | 64 | 3,606 → 64,422 |
| Phải (64D) | 1.189 | 19,09 | 23,40 | 64 | 2,760 → 60,960 |
| Ghép 3 part (192D) | 1.189 | 37,70 | 47,43 | 192 | 10,816 → 188,115 |

Spectrum đo trên **24 clip train** sau C2-best, chuẩn hóa theo stats toàn train. Effective rank là số chiều hiệu dụng dựa trên entropy của phổ trị riêng. Sau chuẩn hóa, covariance vẫn tập trung vào một phần chiều dù rank theo ngưỡng đầy đủ trên mẫu này. Cánh tay/ngón bị mất chi tiết hay latent codec bị flow làm lệch phân phối cần đo qua cặp **decode latent thật và decode latent sinh** trên cùng dev. [Spectrum gốc](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/latent.spectrum.json) · [Cách đo](../diagnostics.py).

## 5. C4 — Điều kiện text, flow và sampler

Flow học trường vận tốc trên đường thẳng từ Gaussian đến latent pose sạch đã chuẩn hóa. Objective MSE lấy theo part hợp lệ và trung bình theo mẫu. Bộ mã hóa text mBART-large-cc25 đông cứng, revision `f417e5563320b2cc8aabe4329d986b238809067f`, tối đa 128 token. Flow rộng 384, 8 block, 8 heads. Lượt train có text dropout 10%, dev tính với text đầy đủ. Codec đông cứng trong stage này. Loss trên một cặp latent/noise chưa đo chất lượng toàn quỹ đạo Heun, fidelity của decoder dưới latent sinh hay ý nghĩa của chuyển động từ caption. [Flow và objective](../flow.py) · [Trainer](../training.py).

| Update | Train MSE | Dev MSE | Gradient trước clipping |
|---|---:|---:|---:|
| 1 | 2,36119 | 2,38655 | 1,43685 |
| 2.000 | 1,27030 | 0,91302 | 0,63932 |
| 10.000 | 0,71632 | 0,70876 | 0,22732 |
| 20.000 | 0,66606 | 0,68621 | 0,21631 |
| **26.000** | **0,64832** | **0,68358** | 0,21853 |
| 40.000 | 0,61531 | 0,69282 | 0,22689 |
| 60.000 | 0,58090 | 0,72287 | 0,23600 |
| 80.000 | 0,56023 | 0,75761 | 0,24145 |
| 100.000 | 0,55181 | 0,77679 | 0,24388 |

Từ 26k đến 100k, train loss giảm khoảng **14,9%** và dev loss tăng **13,6%**. Đây là dấu hiệu quá khớp trên objective latent của C4. Chưa có phép đo text-to-pose cho nhiều checkpoint C4 để biết thứ hạng theo DTW, dynamics hay semantics. Job giữ C4-best 26k và chạy hết lịch đã đặt. Kết quả end-to-end dùng Heun 25 bước, CFG 1.0. Các lựa chọn về solver, guidance, số mẫu hoặc stochasticity chỉ có thể so sánh bằng protocol chấm cố định. [CSV](PHOENIX_SEED17_TRAINING.csv) · [Inference và solver](../method.py).

## 6. Duration head

Head dùng mean pooling theo token hợp lệ của mBART và embedding ngôn ngữ, train Smooth L1 trên `log1p(frames)`. Đầu ra được hoàn nguyên, làm tròn và chặn trong 2–640 frame. Bias ban đầu là median log-duration train. Code chọn checkpoint theo **MAE frame dev**. `train.loss` và `dev.loss` trong CSV của stage này đo ở log-space. [Duration và loss](../flow.py) · [Khởi tạo và chọn model](../training.py).

| Update | Train Smooth L1 | Dev Smooth L1 | Dev MAE frame @20 fps |
|---|---:|---:|---:|
| 1 | 0,10059 | 0,11700 | 28,24856 |
| 2.000 | 0,03012 | 0,02671 | 12,72254 |
| **4.000** | **0,02158** | **0,02654** | **12,33719** |
| 6.000 | 0,02010 | 0,02666 | 12,58574 |
| 8.000 | 0,01933 | 0,02812 | 12,73988 |
| 10.000 | 0,01866 | 0,02751 | 12,59345 |

MAE lúc chấm end-to-end trên dev là **12,37958 frame**, khoảng **0,62 giây**. Head được chấm theo nhánh autocast BF16 trong stage validation, còn đường `predict` trực tiếp khác về precision/gom batch. Chưa cô lập từng nguyên nhân của chênh nhẹ giữa hai số. Prediction test được lưu sau nội suy có min/median/max **27/99/229 frame ở 25 fps**. Artifacts hiện chưa có test MAE hay sai số signed theo bin độ dài. DTW tích lũy nhạy với đường căn, nên cần đối chứng **độ dài dự đoán / độ dài oracle** trên cùng dev và đo DTW trên mỗi bước để xác định phần lỗi do duration. [End-to-end dev](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/validation.json) · [Archive test](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/predictions_test_25fps.npz).

## 7. Kết quả end-to-end và đối chiếu nội bộ

### Dev · 519 clip · cùng reference 20 fps và mặt trung tính

Prediction của baseline có sẵn được resample từ cadence giả định 25 fps sang 20 fps bằng SLERP, đưa jaw/expression về trung tính rồi chấm lại với cùng reference. Các run có seed, cách train/sinh và độ dài dự đoán riêng. Tỷ lệ dynamics là trung bình nhóm prediction chia trung bình nhóm reference sau lọc chuyển động wrist-relative. Tỷ lệ gần 1 phản ánh mức biến thiên trung bình. Thời điểm chuyển động và nội dung câu cần metric riêng.

| Method | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | Speed tay / GT | Accel tay / GT |
|---|---:|---:|---:|---:|---:|
| Multi-Mask JEPA + RAE, seed 17 | 4,690 | 6,034 | 1,156 | 0,982 | 0,958 |
| SignNMFlow v2 | 4,123 | 5,521 | 1,070 | 0,800 | 0,699 |
| MoRAE JEPA | 4,105 | 5,453 | 1,052 | 0,785 | 0,717 |
| MoRAE AE | 4,074 | 5,429 | 1,052 | 0,767 | 0,705 |

Multi-Mask có JPE tay cao hơn MoRAE AE **0,606 điểm**, khoảng **11,2%**, cùng lúc có biên độ thay đổi gần reference hơn trên hai chỉ số động học này. Chưa có CI ghép clip hay phép chấm ngữ nghĩa của Multi-Mask cho bảng. [Multi-Mask dev](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/validation.json) · [Chấm lại baseline 20 fps](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/comparison_20fps.json) · [Định nghĩa dynamics trong evaluator](../../../src/slp/evaluation/metrics.py#L380).

### Test · 642 clip · số đã lưu

Cột PA thân bên dưới fit trên toàn skeleton. Cột `PA thân UA` là biến thể fit trên 12 điểm upper-body. Lượt Multi-Mask dùng reference SOKE gốc ở 25 fps, prediction nội suy 20→25 fps và mặt trung tính. Các baseline lịch sử dùng recipe riêng. Donor SignRAE thêm gloss dự đoán và tài nguyên text-to-gloss. BLEU-4 trong bảng dùng các artifact scorer nội bộ đã lưu. Chưa có BLEU-4 cho Multi-Mask. Xem [protocol](SOKE_EVALUATION_PROTOCOL.md) trước khi đưa kết quả vào bảng so với paper.

| Method | Seed | JPE thân ↓ | JPE tay ↓ | PA thân ↓ | PA thân UA ↓ | PA tay ↓ | BLEU-4 nội bộ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SignRAE V3 + donor | 0 | 4,883 | 6,349 | 5,493 | 4,314 | 1,278 | 13,42 |
| SignRAE V3 | 0 | 4,882 | 6,440 | 5,510 | 4,314 | 1,279 | 13,68 |
| SignNMFlow v2, bản tái lập | 0 | 4,926 | 6,539 | 5,562 | 4,351 | 1,300 | 12,81 |
| Articulatory Hierarchical Flow Matching | 0 | 5,126 | 6,776 | 5,791 | 4,519 | 1,363 | 11,39 |
| MotionHiFlow + FK | 0 | 5,306 | 6,789 | 5,953 | 4,646 | 1,371 | 13,67 |
| MotionHiFlow, ba tầng | 0 | 5,373 | 6,807 | 6,018 | 4,717 | 1,370 | 13,35 |
| MotionHiFlow, một tầng | 0 | 5,406 | 6,869 | 6,048 | 4,730 | 1,379 | 13,94 |
| MotionHiFlow, bản gốc | 0 | 5,432 | 6,972 | 6,096 | 4,788 | 1,389 | 10,28 |
| **Multi-Mask JEPA + RAE** | **17** | **5,498** | **7,035** | **6,223** | **4,852** | **1,378** | — |

Multi-Mask cao hơn SignRAE V3 **0,595 JPE tay (9,2%)**, cao hơn SignNMFlow v2 tái lập **0,497 (7,6%)**. So với MotionHiFlow bản gốc, JPE tay cao hơn khoảng **0,064**, còn PA tay thấp hơn khoảng **0,011**. Đây là chênh lệch trên các số lưu sẵn của một seed mỗi run. Các yếu tố như seed, dữ liệu tiền huấn luyện, cadence sinh, biểu cảm, length và sampler làm khác điều kiện, nên chưa thể gán chênh lệch cho encoder, mask hay mô hình flow. [Multi-Mask test](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/metrics_test.json) · [SignRAE geometry](../../../outputs/morae_slp/receiver_frozen_test/phoenix/scores.json) · [SignRAE B-T](../../../outputs/morae_slp/receiver_frozen_test/phoenix/backtranslation.json) · [SignNMFlow](../../../outputs/signmflow/phoenix_test_with_how2sign_paused/report.md) · [MotionHiFlow và Articulatory](../../../outputs/jobs/motionhiflow_all_phoenix_test_20261126/results.json).

## 8. Thứ tự chẩn đoán trên dev

| Ưu tiên | Phép đo có thể cô lập nguyên nhân | Cách đọc kết quả |
|---|---|---|
| 1. Codec → flow | Trên cùng clip, decode latent thật với chiều dài thật, rồi sinh và decode latent bằng flow với **cùng chiều dài**. So DTW tích lũy, lỗi theo bước DTW, FK thân/tay, fingertip trong hệ cổ tay, wrist trajectory, dynamics, tốc độ theo part và ngữ nghĩa nếu có scorer. | Khoảng cách lớn từ codec reconstruction sang generation ở cùng chiều dài ưu tiên xem flow/conditioning/sampling. Sai số lớn đã xuất hiện ở codec reconstruction ưu tiên encoder, compressor hoặc decoder. |
| 2. Checkpoint flow và điều kiện text | So các checkpoint dev được lưu trước, quanh và sau mốc 26k, trên bộ prompt, noise seed, length và sampler cố định. So caption đúng và caption tráo ở độ dài tương tự. | MSE dev thấp hơn cần đi kèm cải thiện output. Caption tráo cho chuyển động gần như cũ là tín hiệu cần kiểm điều kiện text, mặc dù dynamics có thể đúng. Checkpoint trung gian nào không còn lưu cần được tạo lại trong lần chạy có lưu checkpoint theo bước. |
| 3. Duration | Cùng flow và decoder, đo chiều dài dự đoán và oracle riêng trên dev. Báo MAE, sai lệch signed, phân vị theo chiều dài và metric theo bước DTW. | Khoảng cách lớn chỉ có khi dùng duration dự đoán ưu tiên sửa head độ dài. Phân tích theo bin tránh để trung bình che lỗi clip dài/ngắn. |
| 4. Encoder và mask | Dùng cùng crop/dev IDs, cùng probe budget cho teacher 4k, teacher muộn và random encoder. Sau đó làm đối chứng full budget structured/random matched với cùng codec/flow. Đo theo khớp thân, tay và họ mask. | Nếu teacher late cải thiện probe/reconstruction dù raw JEPA loss cao hơn, thay tiêu chí chọn C1 theo chỉ số downstream dev. Nếu thân thiếu thông tin, thử phân bổ body mask và báo mask coverage theo part. |
| 5. Compressor và refinement | Đo C2-best và C3-best với cùng latent thật và latent sinh từ cùng flow, cùng length. Khi nghi bottleneck, chạy so sánh 64D mỗi part với cấu hình thay đổi dung lượng có cùng ngân sách. | Nếu cải thiện chỉ ở latent thật, C3 clean chưa giải quyết được lệch phân phối latent sinh. Nếu variant dung lượng giúp oracle codec mà đầu ra flow vẫn yếu, muốn cải thiện end-to-end cần xét đồng thời khả năng học latent của C4. |

Các kiểm tra chẩn đoán ở bảng là đề xuất, file hiện có chưa chứa kết quả cho chúng. Lượt hiện tại chỉ có teacher probe 4k, loss codec trên pose thật, một spectrum trên train và một kết quả sinh theo cấu hình cuối cho mỗi split. Với seed 17, chưa có ablation full run có đối chứng cho lợi ích của masking. Chênh lệch so với baseline nên được đọc ở cấp run. Để xác định hiệu quả của một thay đổi, giữ nguyên cohort và nguồn duration, đo paired theo clip/broadcast với cấu hình đã chốt trên dev, rồi bổ sung seed khi cần ước lượng độ ổn định.

Rà soát diễn giải đã xét 11 nhóm của workflow validate. Hiệu ứng gộp theo corpus và suy diễn từ mức nhóm không thay cho chấm theo clip/part. Các tập clip được ghi rõ và test không loại mẫu, còn probe là tập con. Chọn checkpoint thấp nhất có thể hưởng dao động về trung bình và có nhiều mốc/cấu hình để lựa chọn. Loss, tốc độ tay và DTW là các đại lượng khác nhau. So sánh lịch sử chưa đủ tách yếu tố chọn mẫu, seed hay kiến trúc, và chưa xác định quan hệ nhân quả giữa việc tối ưu một module và kết quả end-to-end.
