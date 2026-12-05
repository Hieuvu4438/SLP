# Multi-Mask JEPA + Compact RAE

status: exploring

Tiền huấn luyện encoder chỉ từ pose, sau đó sinh chuỗi SMPL-X từ text và ngôn ngữ ký hiệu đích. [Proposal C](../../docs/multi_mask_SSL/03_MultiMask_JEPA_RAE_SLP.md) mô tả các giả thuyết và kế hoạch thí nghiệm. [Đối chiếu nghiên cứu và bằng chứng triển khai](RESEARCH.md) ghi quyết định về dữ liệu, kiến trúc và kết quả pilot.

Dữ liệu packed SOKE trong repo chứa **40 khớp manual**. Encoder đọc 10 khớp thân và 15 khớp mỗi tay, ở 240D rot6d/frame. Khi xuất 133D, ba kênh hàm và mười kênh biểu cảm bằng 0 trong không gian SOKE chưa chuẩn hóa.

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

Chạy regression tests bằng `OMP_NUM_THREADS=3 pytest -q tests/multimask_jepa_rae tests/test_geometry.py`.
