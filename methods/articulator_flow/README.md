---
status: exploring   # exploring | promising | final | abandoned
created: 2026-12-25
---

# articulator_flow

Câu văn → chuyển động ngôn ngữ ký hiệu SMPL-X, **không dùng gloss**. Mạng viết ra dáng thường gặp của từng ký hiệu từ tên của nó, phác cả câu một lần bằng Qwen, rồi một mạng flow nhỏ tách bốn bộ phận hoàn thiện bản phác và nhìn lại cơ thể 3D sau mỗi bước.

## Trạng thái (27/12/2026, 13:10)

- **Bản báo cáo hiện tại là `residual`** (V23 rút gọn + neo theo ký hiệu + mẫu và phần sửa), đã chấm test một lần trên cả ba bộ. Mã, báo cáo và checkpoint của bản đó ở [`methods/sign_residual_flow/`](../sign_residual_flow/README.md) và không sửa nữa; folder này là nơi phát triển tiếp. Số test ở docs/03, mục 3.8.
- **Đang phát triển: `form1`**, một công thức train chung cho cả ba bộ: mạng tự viết dáng ký hiệu (không có kho mẫu), Qwen chạy một lần ra bản phác, một flow nhỏ bốn luồng hoàn thiện, và một mạng phê bình giữ cho chuyển động giống người. Mô tả ở docs/02, mục 2.8.

Validation, 1 seed, độ dài tự nhiên. "Biên độ" đo *bên trong* clip, bỏ nửa giây ở mỗi đầu (lý do: docs/03, 3.12 d3). "Tới người thật" = khoảng cách cánh tay / ngón tay tới chuyển động thật, cm.

| | Body ↓ | Hand ↓ | Ký hiệu đọc được % ↑ | Biên độ trái / phải | Tới người thật ↓ | FGD ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **CSL**: MaDiS | 5,781 | 7,650 | 15,0 | 0,98 / 0,70 | 3,03 / 0,68 | 44,1 |
| SignNMFlow (chạy lại) | 5,719 | 7,381 | 33,4 | 0,97 / 0,84 | 1,87 / 0,47 | 13,4 |
| `residual` (đã báo cáo) | 5,265 | **6,774** | **45,1** | 0,99 / 0,67 | 3,34 / 0,83 | 46,0 |
| `form1` + nửa phần phê bình | 5,276 | 6,905 | 44,1 | 0,94 / 0,83 | 2,35 / 0,51 | 25,3 |
| `form1` + phê bình 0,5 | 5,422 | 7,115 | 44,3 | 0,95 / 0,91 | 1,54 / 0,50 | 19,6 |
| **PHOENIX**: MaDiS | 5,186 | 6,942 | 17,3 | 0,67 / 0,65 | 3,06 / 0,80 | 101,5 |
| SignNMFlow (chạy lại) | 5,173 | 6,980 | 24,6 | 0,79 / 0,78 | 2,63 / 0,68 | 51,2 |
| `residual` (đã báo cáo) | 4,680 | 6,134 | 39,2 | 0,90 / 0,72 | 3,72 / 1,46 | 170,2 |
| `form1` + phê bình 0,5 (seed 1) | 4,705 | 6,469 | 37,4 | 0,77 / 0,77 | 2,83 / 0,79 | 108,2 |
| *`form1` chỉ học sai số (seed 1)* | *4,478* | *6,136* | *32,0* | *khoảng 0,5* | – | – |
| PRR (hướng tạm gác) | 4,641 | 6,393 | **44,3** | 0,85 / 0,79 | **2,43** / 0,86 | 58,2 |

- **Tốt:** ở mọi điểm, cả hai cột DTW thấp hơn MaDiS và SignNMFlow rõ rệt, và đọc được nhiều ký hiệu hơn 1,3–3 lần. Trên CSL, mạng phê bình đưa chuyển động tới gần người thật ngang SignNMFlow mà vẫn giữ DTW thấp hơn.
- **Chưa tốt:** trên PHOENIX công thức mới *kém hướng PRR* ở gần như mọi thước, và còn xa người thật hơn SignNMFlow. Đang tìm nguyên nhân (vòng 69: mạng không biết ai ký nên phải trộn dáng của chín người).
- **Chỉ học theo sai số thì "thắng" nhờ đứng yên:** Body thấp nhất từ trước tới nay nhưng tay chỉ cử động một nửa người thật. Vì vậy điểm báo cáo luôn đi cùng biên độ, độ dài clip và khoảng cách tới người thật.
- **Số hạng giữ biên độ đặt tay (`--size`) đã bị loại:** mạng đạt nó bằng cách buông thõng tay ở khung đầu và cuối.
- How2Sign chưa có bản `form1` nào.
- Công bằng về độ dài và biên độ của `residual`: docs/03, 3.8h. Các thước không ăn gian được bằng clip ngắn hay động tác nhỏ nằm trong bộ chấm chính thức (`src/slp/evaluation/metrics.py`).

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

**Phụ thuộc.** Khởi tạo từ checkpoint V23, dùng codec và latent đã lưu của V23 (`outputs/chereme_anchor_flow/`), và tệp dãy ký hiệu làm sẵn (`outputs/caf_improve/plans/`). Dãy dựng lại được từ đầu bằng `python scripts/make_sign_plans.py csl_smplx --out <thư mục>` (mã chung ở `src/slp/planning/`; cần `nltk` và `jieba`), không đọc gloss.

## Mã

| Tệp | Việc |
|---|---|
| `cascade.py` | **Phần mới chính:** bản phác, mạng flow bốn luồng, sáu bước |
| `model.py` | Qwen, thời lượng, neo theo ký hiệu |
| `train.py`, `infer.py`, `method.py` | Train, sinh, giao diện `scripts/run.py` |
| `plans.py` | Dãy ký hiệu thành tensor |
| `codec.py`, `geometry.py`, `language.py`, `objectives.py`, `data.py` | Rút nguyên văn từ V23, chỉ phần cần dùng; V23 không bị sửa |
| `losses.py` | Sai số của bài toán, sai số theo chuỗi cánh tay, phần trừ sai số tới câu khác, loss độ dài |
| `critic.py` | Mạng phê bình: nhìn khoảng 2,3 giây chuyển động 3D, không được biết câu |
| `prototypes.py` và các cờ `--feel-prototype --signers --direct --sign-levels --split` | Các thử nghiệm đã loại hoặc tạm gác, giữ để tái lập được số trong docs/03 |

## Nhật ký

- 2026-12-26: bản báo cáo `residual` tách sang `methods/sign_residual_flow/`.
- 2026-12-25: tách khỏi `methods/chereme_anchor_flow/sign_anchor/`. Đầu ra của mã mới và mã cũ trùng nhau tuyệt đối trên ba checkpoint (CPU, 3 câu mỗi bản).
