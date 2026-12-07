# Pilot C4 với giám sát hình học ở điểm cuối

## Câu hỏi và đối chứng

Trên PHOENIX dev, bước giải mã latent thật đạt **0,796 DTW-JPE tay**, còn sinh latent với C4 từ text rồi giải mã với cùng chiều dài thật đạt **5,964**. Việc dùng decoder C2 hoặc C3 trên cùng latent sinh thay đổi khoảng 0,002 điểm. Lượt này kiểm tra liệu đưa loss hình học qua decoder trong khi tinh chỉnh flow có giảm chênh lệch khi sinh hay không. [Chẩn đoán ghép cặp](PHOENIX_DEV_DIAGNOSTICS.md).

Pilot dùng **seed 17**, khởi tạo flow từ C4 100k của run gốc và tạo optimizer mới. Encoder, compressor, text encoder, decoder C3, pose/latent stats và duration head lấy từ cùng run gốc. Việc tinh chỉnh chỉ cập nhật C4. Thí nghiệm dùng 7.092 clip train và 519 clip dev của manifest gốc. Trước train, script kiểm identity, hash manifest và tensor của decoder/latent stats. [Mã pilot](../finetune_c4.py) · [Run gốc](PHOENIX_SEED17_RESULTS.md).

## Objective và lịch train

Giữ flow matching theo đường thẳng `z_t = (1 - t) noise + t z_clean`. Với trường vận tốc dự đoán `v`, ước lượng điểm cuối bằng `z_hat = z_t + (1 - t) v`. Giải chuẩn hóa latent, chạy decoder đông cứng và tính các loss rot6d, geodesic, FK, fingertip, wrist location và velocity đã dùng cho codec trên cùng cửa sổ pose thật. Gradient từ loss này đi qua decoder về C4. Nhánh phụ dùng tối đa hai clip còn điều kiện text trong mỗi microbatch, với `0,25 ≤ t ≤ 0,85`, trên cửa sổ ngẫu nhiên dài tối đa 24 frame căn theo patch. Flow vẫn dự đoán trên latent cả clip. Decoder trong loss phụ chỉ nhìn cửa sổ, nên đây là xấp xỉ cục bộ của bài toán sinh toàn clip. [Flow objective](../flow.py) · [Giám sát hình học](../pose.py) · [Flow Matching](https://arxiv.org/abs/2210.02747).

Train dùng `MSE vận tốc + 0,15 × loss pose điểm cuối`, 20.000 update, LR đỉnh `3e-5`, warmup 500, floor `3e-6`, batch hiệu dụng 32, microbatch tối đa 16 và BF16. Latent thật và text được cache theo clip từ module đông cứng. Dev loss trong quá trình train giữ MSE vận tốc để theo dõi objective gốc. Pilot dùng đoạn train ngắn được khởi tạo từ 100k. So sánh với 100k đo hiệu ứng tổng của lịch tinh chỉnh và loss phụ. Cần một nhánh tinh chỉnh với cùng lịch và trọng số loss phụ bằng 0 để tách riêng tác động của loss này.

## Cách chấm

Lưu snapshot tại 5k, 10k, 20k update của pilot. Chấm cả ba trên **519 clip dev theo SOKE 25 fps**, với cùng decoder, duration tự dự đoán, Heun 25 bước, CFG 1 và seed noise theo clip. Chọn snapshot có DTW-JPE tay dev thấp nhất. DTW-PA-JPE tay dùng để phân xử khi bằng điểm JPE tay. Kiểm số clip, ID và số frame dự đoán trên từng clip so với C4 100k gốc. Sau khi khóa checkpoint, chấm pilot được chọn và C4 100k gốc trên toàn bộ **642 clip test**. Bảng test 26k từ lượt trước được giữ làm mốc bổ sung. Cột PA thân UA dùng phép căn trên 12 điểm thân trên. Thêm tốc độ/gia tốc tay để phát hiện cải thiện DTW đi kèm giảm biên độ chuyển động. [Giao thức SOKE](SOKE_EVALUATION_PROTOCOL.md).

BLEU-4 của paper phụ thuộc checkpoint back-translator PHOENIX gốc. Lượt này dùng các metric hình học SOKE và chỉ số động học bổ sung đã định nghĩa trong repo.

## Đo thăm dò ở 1.000 update

Chấm sớm trên 64 ID lấy cách đều từ PHOENIX dev, mỗi ID thuộc một broadcast khác nhau. Cả hai nhánh đều sinh bằng CPU với cùng seed noise, text, số frame dự đoán và cấu hình Heun/CFG. Bảng này ghi một mốc thăm dò ngoài ba snapshot đã định để chọn checkpoint.

| Nhánh | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | Tốc độ tay / GT | Gia tốc tay / GT |
|---|---:|---:|---:|---:|---:|
| C4 100k gốc | 5,820 | 7,163 | 1,420 | 0,925 | 0,874 |
| Pilot 1k | 5,801 | 7,216 | 1,429 | 0,912 | 0,856 |

Ở mốc này, pilot tăng **0,0528 JPE tay**, CI 95% ghép theo broadcast [0,0007 đến 0,1087], và tăng **0,0096 PA tay**, CI [0,0019 đến 0,0172]. Lỗi thân thay đổi ít và tỷ lệ động học giảm nhẹ. Đây là tín hiệu sớm trên 64 clip ở một seed. Kết quả toàn dev ở ba snapshot 5k, 10k và 20k nằm bên dưới. [So sánh ghép CPU](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/interim_1000/comparison_matched_cpu.json).

## Artifact

[Job log](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/job.log) · [Trạng thái](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/status.txt) · [Cấu hình pilot](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/training/pilot_config.json) · [Launcher](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/run.sh).

## Tái lập từ checkpoint PHOENIX đã train

Chạy từ root repo với tài sản SOKE và mBART đã cache. Khi resume, dùng cùng thư mục và cùng tham số. Lượt điều chỉnh tham số cần một thư mục mới để lưu cấu hình và provenance riêng.

```bash
base=outputs/multimask_jepa_rae_phoenix_full_seed17
pilot=outputs/c4_endpoint_reproduction
python -m methods.multimask_jepa_rae.finetune_c4 \
  --run "$base" --flow-checkpoint "$base/c4.latest.pt" --output "$pilot"
for step in 005000 010000 020000; do
  python -m methods.multimask_jepa_rae evaluate-soke --checkpoint "$pilot/model.pt" \
    --flow-checkpoint "$pilot/c4.step$step.pt" --split val --output "$pilot/dev_$step"
done
```

Sau khi chọn bước trên dev theo tiêu chí đã ghi, dùng đúng `--flow-checkpoint` đó với `--split test`. Lệnh `generate` cũng nhận cùng flow checkpoint để sinh pose cho kiểm tra định tính. Kết quả test cần lưu hash checkpoint và annotation, cùng các trường để tái lập cadence, SMPL-X FK và length protocol.

## Kết quả đã đo

### SOKE dev · 519 clip

| Nhánh | JPE thân ↓ | JPE tay ↓ | PA thân ↓ | PA thân UA ↓ | PA tay ↓ | Speed tay / GT | Accel tay / GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| C4 26k gốc | 5,822 | 7,510 | 6,636 | 5,155 | 1,444 | — | — |
| C4 100k gốc | 5,553 | 7,204 | 6,264 | 4,888 | 1,422 | — | — |
| Pilot 5,000 update · được chọn | 5,533 | 7,197 | 6,246 | 4,873 | 1,427 | 0,913 | 0,851 |
| Pilot 10,000 update | 5,539 | 7,213 | 6,260 | 4,878 | 1,422 | 0,920 | 0,863 |
| Pilot 20,000 update | 5,545 | 7,199 | 6,259 | 4,880 | 1,426 | 0,920 | 0,861 |

### SOKE test · 642 clip

| Nhánh | JPE thân ↓ | JPE tay ↓ | PA thân ↓ | PA thân UA ↓ | PA tay ↓ | Speed tay / GT | Accel tay / GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| C4 26k gốc, lượt đã lưu | 5,498 | 7,035 | 6,223 | 4,852 | 1,378 | — | — |
| C4 100k gốc | 5,209 | 6,716 | 5,895 | 4,591 | 1,353 | 0,926 | 0,862 |
| Pilot 5,000 update | 5,205 | 6,716 | 5,883 | 4,585 | 1,360 | 0,919 | 0,850 |

Pilot 5k có JPE tay dev thấp hơn C4 100k gốc **0,0068 điểm**, khoảng **0,09%**. Trên test, JPE tay gần như giữ nguyên, với hiệu số pilot trừ gốc **−0,00043** và CI 95% **[−0,01976 đến +0,01824]** trên 331 broadcast. PA tay tăng **0,00733** với CI **[+0,00397 đến +0,01084]**. Tốc độ và gia tốc tay đã thấp hơn reference ở checkpoint gốc và giảm thêm từ **0,926/0,862** xuống **0,919/0,850** sau tinh chỉnh. Trong thử nghiệm một seed này, C4 100k gốc là lựa chọn tốt hơn cho chất lượng tay. Phần giảm JPE tay từ **7,035** ở C4 26k xuống **6,716** đã có ở C4 100k trước khi tinh chỉnh.

| Pilot − C4 100k trên test | Hiệu số | CI 95% theo broadcast |
|---|---:|---:|
| JPE thân | -0,0049 | [-0,0189 đến 0,0086] |
| JPE tay | -0,0004 | [-0,0198 đến 0,0182] |
| PA thân | -0,0122 | [-0,0281 đến 0,0035] |
| PA thân UA | -0,0055 | [-0,0186 đến 0,0078] |
| PA tay | 0,0073 | [0,0040 đến 0,0108] |

Pilot và C4 100k dùng cùng ID, cùng số frame dự đoán ở từng clip và cùng checkpoint codec/duration. Hiệu số đo tác động của toàn bộ quy trình tinh chỉnh. Cần đối chứng tiếp tục train với loss endpoint bằng 0 để quy riêng phần cải thiện cho loss hình học.

Job chạy đủ 20.000 update. Vòng train gồm các lần chấm MSE dev mất khoảng **3 giờ 49 phút**. Tính cả khởi tạo, chấm ba snapshot trên dev và chấm hai checkpoint trên test, job mất **4 giờ 10 phút**, hoàn tất lúc **19:28 ngày 07/12** theo giờ Việt Nam. Lượt test của pilot 5k mất **4 phút 05 giây**. BLEU-4 từ bộ dịch ngược gốc của SOKE vẫn chưa có. [Job log](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/job.log).

[Chọn checkpoint trên dev](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/selection.json) · [Test pilot](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/test_selected/metrics.json) · [Test C4 100k](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/test_anchor_c4_100k/metrics.json) · [Hiệu số theo clip](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/assessment.json) · [Log train](../../../outputs/multimask_phoenix_c4_endpoint_pilot_seed17/training/metrics.jsonl).
