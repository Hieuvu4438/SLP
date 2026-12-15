# Multi-Mask JEPA + Compact RAE

status: exploring

Tiền huấn luyện encoder chỉ từ pose, sau đó sinh chuỗi SMPL-X từ text và ngôn ngữ ký hiệu đích. [Proposal C](../../docs/multi_mask_SSL/03_MultiMask_JEPA_RAE_SLP.md) mô tả các giả thuyết và kế hoạch thí nghiệm. [Đối chiếu nghiên cứu và bằng chứng triển khai](RESEARCH.md) ghi quyết định về dữ liệu, kiến trúc và kết quả pilot.

Kết quả của lượt PHOENIX seed 17, chẩn đoán từng stage và số liệu đối chứng nằm trong [báo cáo kết quả](docs/PHOENIX_SEED17_RESULTS.md) và [log 148 mốc](docs/PHOENIX_SEED17_TRAINING.csv). Cách chuẩn bị pose, chọn split và chấm test được ghi trong [giao thức SOKE](docs/SOKE_EVALUATION_PROTOCOL.md).

[Chẩn đoán ghép cặp trên 519 clip PHOENIX dev](docs/PHOENIX_DEV_DIAGNOSTICS.md) kiểm tra codec, flow, caption và độ dài bằng các checkpoint đã lưu. [Pilot C4](docs/PHOENIX_C4_ENDPOINT_PILOT.md) ghi thiết lập tinh chỉnh và cách chọn checkpoint bằng SOKE dev.

Dữ liệu packed SOKE trong repo chứa **40 khớp manual**. Encoder đọc 10 khớp thân và 15 khớp mỗi tay, ở 240D rot6d/frame. Khi xuất 133D, ba kênh hàm và mười kênh biểu cảm bằng 0 trong không gian SOKE chưa chuẩn hóa.

## Cấu trúc package

Mã nguồn được phân tách theo từng giai đoạn / giao thức (các import phẳng cũ `methods.multimask_jepa_rae.<module>` và `affinity_v3.exhaustive*` được alias trong suốt qua `__init__.py`):

| Subpackage | Phạm vi |
| --- | --- |
| `backbone/` | Backbone Method C dùng chung (`pose`, `data`, `encoder`, `jepa`, `codec`, `flow`, `masks`, `training`, `scoring`, `soke_eval`, `diagnostics`) |
| `v1_legacy_20fps/` | Entrypoint v1 20 fps (`method`) và các script chẩn đoán/tinh chỉnh PHOENIX lịch sử (`diagnose_phoenix`, `score_diagnostics`, `finetune_c4`) |
| `v2_controlled_native25/` | Giao thức 03/05 native 25 fps, đánh giá đa-paper SOKE/MaDiS/SignNMFlow/SEEL và `union` |
| `v3_affinity_guided/` | Giao thức 07 affinity-guided multi-masking (Gram, TAG, ETAP, proxies, tracks, R1/R2 `ssl_slp/`) |
| `v4_exhaustive_search/` | Giao thức 08 exhaustive 32-arm L1 + L2–L5 multi-fidelity search (`exhaustive*`, `exhaustive.yaml`, `run_exhaustive.sh`) |

## Chạy từ root của repo

Cần PyTorch, SMPL-X và stats SOKE để huấn luyện, cùng `transformers` và `sentencepiece` cho C4 và duration. Dữ liệu đọc từ các split đã pack trong [data/README.md](../../data/README.md). mBART mặc định tải từ cache của revision đã khóa trong [config](config.yaml). Đặt `method.text.local_files_only=false` nếu muốn tải từ Hugging Face.

```bash
python -m methods.multimask_jepa_rae fit \
  --output outputs/multimask_jepa_rae_seed17 --seed 17 --until c1

python -m methods.multimask_jepa_rae fit \
  --output outputs/multimask_jepa_rae_seed17 --seed 17
```

Lệnh đầu chạy C1 trên PHOENIX-2014T, CSL-Daily và How2Sign. Lệnh sau dùng cùng config và manifest, tiếp tục C2, C3, C4 và mô hình độ dài. Có thể chọn một bộ dữ liệu qua `--data phoenix_smplx`. Dùng `--override method.stages.c3.steps=0` ở cả hai lệnh để bỏ refinement. Để chạy một đối chứng, dùng thư mục output riêng với `method.mask.control=random_matched`, `method.mask.control=whole_joint` hoặc `method.stages.c1.random_encoder_control=true`. Chọn một họ mask bằng cách đặt trọng số các họ còn lại bằng 0. `method.mask.boundary` hỗ trợ `heuristic`, `jitter` và `random`.

- `c1.best.pt` chứa teacher EMA dùng cho C2. `*.latest.pt` cho phép resume từ lần lưu gần nhất, gồm trạng thái AdamW, số update và trạng thái lấy mẫu/RNG. Learning rate và EMA được tính từ update hiện tại.
- `manifest.json` ghi SHA256 của rotation manual theo clip và FPS nguồn. `pose_stats.pt` và `latent_stats.pt` được fit trên train. `c1.probe.json`, `latent.spectrum.json` và `metrics.jsonl` ghi rotation/fingertip probe, phổ latent, tỷ lệ mask/fallback, loss theo họ mask và theo corpus, cùng ngân sách update.
- Pose-only pretraining crop 64/96/128/192 frame ở lưới 20 fps. Codec và flow dùng cả câu, giữ clip 2–640 frame với độ phủ quan sát tối thiểu 90%. Batch chọn corpus theo căn bậc hai kích thước split train rồi gom theo chiều dài. Log giữ độ phủ theo corpus.

## Sinh pose và chấm validation

```bash
python -m methods.multimask_jepa_rae generate \
  --checkpoint outputs/multimask_jepa_rae_seed17/model.pt \
  --text 'Morgen wird es wieder sonnig.' --lang de_DGS \
  --output outputs/multimask_jepa_rae_seed17/example.npz

python -m methods.multimask_jepa_rae validate \
  --checkpoint outputs/multimask_jepa_rae_seed17/model.pt
```

`generate` sinh pose với chiều dài dự đoán. NPZ gồm `soke_pose` dạng `[T,133]` chưa chuẩn hóa và `fps`. Generation tải mBART, mô hình độ dài, flow và decoder. `validate` gọi evaluator của repo trên validation từng ngôn ngữ, với cả prediction và reference ở cùng lưới 20 fps, hàm và biểu cảm trung tính. Có thể dùng `--limit 2` để kiểm tra nhanh. Do evaluator cần pose đầy đủ, lệnh báo số clip hợp lệ và số clip bị loại trong tập đã lấy. Test chính thức dùng giao thức và các đối chứng đã khóa trước khi chấm.

## Chấm PHOENIX theo SOKE và chọn checkpoint

```bash
python -m methods.multimask_jepa_rae evaluate-soke \
  --checkpoint outputs/multimask_jepa_rae_seed17/model.pt \
  --split val --output outputs/soke_phoenix_seed17_val
```

`evaluate-soke` dùng pose tham chiếu gốc của SOKE và chấm prediction ở 25 fps. Có thể dùng `--split test` sau khi đã khóa checkpoint bằng dev. Phần hình học gồm DTW-JPE và DTW-PA-JPE thân/tay, kèm PA thân chỉ căn trên các điểm thân trên. `score-soke-bt` tính BLEU-4 từ đầu ra pose-to-text đã gắn với đúng archive prediction. Xem [giao thức SOKE](docs/SOKE_EVALUATION_PROTOCOL.md) để biết format, nguồn scorer và lệnh tái lập.

Khi cần so sánh các checkpoint C4 trên dev, đặt `--override 'method.stages.c4.snapshot_steps=[10000,20000,26000,40000]'` lúc train. Lệnh chấm nhận thêm `--flow-checkpoint` trỏ đến snapshot C4 của cùng run. SHA-256 và số update của flow được lưu trong metrics. Các bước C1–C4 vẫn có thể điều chỉnh bằng `--override` trong thư mục train mới.

Chạy regression tests bằng `OMP_NUM_THREADS=3 pytest -q tests/multimask_jepa_rae tests/test_geometry.py`.

## Native v2 candidate study

The v2 command runs the native SOKE mask audit, the staged PHOENIX candidate search, throughput profiling, and locked evaluation. [Implementation, code review, and runbook](docs/06_V2_IMPLEMENTATION_AND_REVIEW.md).
