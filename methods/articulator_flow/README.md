---
status: exploring   # exploring | promising | final | abandoned
created: 2026-12-25
---

# articulator_flow

Câu văn → chuyển động ngôn ngữ ký hiệu SMPL-X, **không dùng gloss**. Mạng ngôn ngữ phác chuyển động một lần; một mạng flow nhỏ, tách bốn bộ phận, hoàn thiện bản phác và nhìn lại tư thế 3D sau mỗi bước.

## Trạng thái (26/12/2026)

- **Bản báo cáo hiện tại là `residual`** (V23 rút gọn + neo theo ký hiệu + mẫu và phần sửa), đã chấm test một lần trên cả ba bộ. Mã, báo cáo và checkpoint của bản đó đã tách sang [`methods/sign_residual_flow/`](../sign_residual_flow/README.md) và không sửa nữa; folder này là nơi phát triển tiếp. Số test ở docs/03, mục 3.8.
- Kiến trúc bốn luồng (`cascade`) mới chạy trên CSL, validation, một seed, và **hụt điều kiện nhận**. Flow bốn luồng chỉ lợi khoảng 0,06 Hand, không thêm ký hiệu đúng, nên không phải đóng góp chính.
- Phần tăng nội dung đến từ *neo theo ký hiệu*, đã kiểm trên cả ba bộ.
- Phép thử với dãy ký hiệu đúng: trên CSL chỗ nghẽn là đoán dãy, nhưng học bằng gloss thật cũng chỉ được thêm ít, nên không dựng kiến trúc quanh việc lập dãy.
- Trên How2Sign, một bộ dịch bên ngoài chọn đúng câu từ chuyển động của `residual` nhiều hơn hẳn V23 (0,684 so với 0,573; người thật 0,757). Bộ dịch đó học cùng tập train; phần điểm do nhớ clip là 14 % [7; 21].
- Tách lõi ký hiệu khỏi đoạn nối (`<gap>`, bản `core`) lợi quá ít, không thay `residual`.
- **Mẫu cân theo bằng chứng + báo bằng chứng cho mạng (How2Sign, validation, 1 seed):** một mạng gióng chưa thấy clip cho biết từ nào thật sự được ký; 69 % số từ của How2Sign gần như không được ký. Hỏi tay "ký rõ", thân "như thường": DTW ngang V23, bộ dịch bên ngoài chọn đúng câu 0,921 (V23 0,573).
- Việc đang làm: cùng kỹ thuật trên PHOENIX và CSL, sau đó thêm seed. Xem docs/03, mục 3.9.

| CSL validation, 1.077 clip | Body ↓ | Hand ↓ | Ký hiệu, bộ đọc ↑ | Ký hiệu, hình học ↑ | Hình tay phải ↑ | Biên độ tay phải (thật = 1) |
|---|---:|---:|---:|---:|---:|---:|
| V23 (`chereme_anchor_flow`) | 5,274 | 6,976 | 22,2 % | 36,9 % | 19,1 % | 0,789 |
| V23 + neo theo ký hiệu | **5,231** | 6,815 | 35,5 % | 43,1 % | 22,4 % | 0,786 |
| **`articulator_flow`** | 5,233 | **6,772** | **38,2 %** | **44,8 %** | **22,9 %** | **0,813** |

Độ dài clip của mọi bản bằng nhau (0,969 so với thật).

## Giả thuyết

1. Chọn ký gì cần một mạng ngôn ngữ lớn; tạo hình bàn tay thì không. Tách hai việc thì mạng lớn chỉ phải chạy một lần, còn mạng nhỏ lo chuyển động.
2. Flow có ích khi xuất phát từ bản phác có nghĩa, không phải từ nhiễu mà mạng bỏ qua.
3. Bàn tay nên được tạo hình sau khi thân và cổ tay đã định, và mỗi bộ phận cần luồng riêng.

Giả thuyết 1 được ủng hộ một phần: Qwen chạy một lần là đủ. Giả thuyết 2 **đang lung lay**: flow hơn bản phác của chính nó, nhưng một bản phác được dạy trực tiếp thì gần bằng cả mô hình. Giả thuyết 3 chưa được kiểm chứng.

## Tài liệu

| Tệp | Nội dung |
|---|---|
| [docs/01_van_de_va_chan_doan.md](docs/01_van_de_va_chan_doan.md) | V23 sai ở đâu, đo bằng gì |
| [docs/02_kien_truc.md](docs/02_kien_truc.md) | Từng module, flow, cách train, cách sinh |
| [docs/03_ket_qua_thi_nghiem.md](docs/03_ket_qua_thi_nghiem.md) | Mọi vòng thí nghiệm, kể cả các vòng thất bại |
| [docs/04_tinh_moi_va_tai_lieu.md](docs/04_tinh_moi_va_tai_lieu.md) | Công trình gần nhất, điều được và không được nhận là mới |
| [docs/05_ke_hoach.md](docs/05_ke_hoach.md) | Đang chạy gì, còn thiếu gì, quy tắc quyết định |

Nhật ký gốc từng vòng, có giờ viết quy tắc: [`docs/caf_sign_improve/01_vong_nghien_cuu.md`](../../docs/caf_sign_improve/01_vong_nghien_cuu.md). Script đo: `docs/caf_sign_improve/audit/`.

## Cách chạy

```bash
# train rồi chấm trên validation (cần khoảng 18 GB bộ nhớ GPU, hơn 1 giờ cho CSL)
python scripts/run.py --method articulator_flow --data csl_smplx --name <tên> --seeds 0
# chỉ chấm một checkpoint đã có
python scripts/run.py --method articulator_flow --data csl_smplx --name <tên> method.trained=outputs/caf_improve/ckpt/csl/cascade.pt
# train trực tiếp, đủ mọi lựa chọn
PYTHONPATH=.:src python -m methods.articulator_flow.train csl <tên> --plans outputs/caf_improve/plans/csl.json --cascade chain --memory 28
# xem lại một bản: số liệu từng bộ phận, đường cổ tay, ảnh render
docs/caf_sign_improve/audit/review.sh csl <tên>
```

**Phụ thuộc.** Khởi tạo từ checkpoint V23, dùng codec và latent đã lưu của V23 (`outputs/chereme_anchor_flow/`), và tệp dãy ký hiệu làm sẵn (`outputs/caf_improve/plans/`), hiện chỉ có cho train và validation.

## Mã

| Tệp | Việc |
|---|---|
| `cascade.py` | **Phần mới chính:** bản phác, mạng flow bốn luồng, sáu bước |
| `model.py` | Qwen, thời lượng, neo theo ký hiệu |
| `train.py`, `infer.py`, `method.py` | Train, sinh, giao diện `scripts/run.py` |
| `plans.py` | Dãy ký hiệu thành tensor |
| `codec.py`, `geometry.py`, `language.py`, `objectives.py`, `data.py` | Rút nguyên văn từ V23, chỉ phần cần dùng; V23 không bị sửa |
| `prototypes.py`, `losses.py` và các cờ `--phases --residual --feel-prototype --signers --direct --sign-levels` | Các thử nghiệm đã loại hoặc tạm gác, giữ để tái lập được số trong docs/03 |

## Nhật ký

- 2026-12-26: bản báo cáo `residual` tách sang `methods/sign_residual_flow/`.
- 2026-12-25: tách khỏi `methods/chereme_anchor_flow/sign_anchor/`. Đầu ra của mã mới và mã cũ trùng nhau tuyệt đối trên ba checkpoint (CPU, 3 câu mỗi bản).
