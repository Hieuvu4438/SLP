---
status: exploring   # exploring | promising | final | abandoned
created: 2026-12-25
---

# articulator_flow

Câu văn → chuyển động ngôn ngữ ký hiệu SMPL-X, **không dùng gloss**. Mạng viết ra dáng của từng ký hiệu từ tên của nó, Qwen chạy một lần để *ước lượng* chuyển động của cả câu, rồi một flow nhỏ *không được biết câu* vận chuyển bản ước lượng thành chuyển động giống người thật.

## Trạng thái (27/12/2026, 18:00)

- **Bản báo cáo là `residual`** (V23 rút gọn + neo theo ký hiệu + mẫu và phần sửa), đã chấm test một lần trên cả ba bộ. Mã, báo cáo và checkpoint ở [`methods/sign_residual_flow/`](../sign_residual_flow/README.md), không sửa nữa. Số test ở docs/03, mục 3.8.
- **Đang phát triển: "ước lượng rồi vận chuyển"**, một công thức cho cả ba bộ (docs/02, mục 2.9). Cấu hình mặc định của folder này chính là công thức đó.

Validation, 1 seed, độ dài tự nhiên. "Biên độ" đo bên trong clip, bỏ nửa giây ở mỗi đầu. FGD theo ba bộ chấm: hai bộ nhận dạng của ta, và SiCLIP của người ngoài.

| | Body ↓ | Hand ↓ | Ký hiệu đúng % (hình học / bộ đọc) ↑ | Biên độ trái / phải | FGD ↓ | SiCLIP-Fréchet ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **PHOENIX**: MaDiS | 5,186 | 6,942 | 18,0 / 17,3 | 0,67 / 0,65 | 101,5 / 82,7 | – |
| SignNMFlow (train lại) | 5,173 | 6,980 | 23,4 / 24,6 | 0,79 / 0,78 | 51,2 / 40,3 | **20,9** |
| `residual` (đã báo cáo) | 4,680 | **6,134** | 39,4 / 39,2 | 0,90 / 0,72 | 170,2 / 140,2 | – |
| **Công thức mới** | **4,632** | 6,533 | **39,8 / 39,6** | 0,69 / 0,73 | **46,0 / 36,5** | 29,8 |
| **CSL**: MaDiS | 5,781 | 7,650 | 14,6 / 15,0 | 0,98 / 0,70 | 44,1 / 37,4 | 37,7 |
| SignNMFlow (train lại) | 5,719 | 7,381 | 33,2 / 33,4 | 0,97 / 0,84 | 13,4 / 11,1 | **20,3** |
| `residual` (đã báo cáo) | **5,265** | **6,774** | 45,2 / 45,1 | 0,99 / 0,67 | 46,0 / 38,5 | 53,3 |
| **Công thức mới** | 5,355 | 7,067 | **45,7 / 45,8** | (đang đo) | **12,7 / 10,4** | 24,1 |
| *Mức ngang SEEL, ước lượng: PHOENIX / CSL* | *4,68 / 5,23* | *6,54 / 7,00* | | | | |

- **Tốt:** hơn MaDiS và SignNMFlow ở Body, Hand và nội dung trên cả hai bộ, và độ giống người lần đầu ngang SignNMFlow. PHOENIX đã qua mức ngang SEEL.
- **Chưa tốt:** theo bộ chấm của người ngoài thì vẫn xa chuyển động thật hơn SignNMFlow một chút; biên độ tay trên PHOENIX nhỏ hơn; CSL còn thiếu 0,12 Body và 0,07 Hand so với mức ngang SEEL. Đang sửa ở phần vận chuyển (vòng 73).
- **Chưa biết:** How2Sign (đang học); dao động giữa các seed (mọi số ở trên là 1 seed).
- Công bằng: điểm luôn chấm ở độ dài tự nhiên; lúc sinh chỉ có câu văn, không tra kho chuyển động nào.

## Giả thuyết

1. Một mạng học theo sai số cho ra trung bình của mọi chuyển động có thể có: đúng ký hiệu nhưng nhỏ và mượt. Muốn giống người thì phải có một bước khác, và bước đó **không được biết câu**; nếu biết, nó sẽ vẽ một chuyển động khác và ký hiệu mất đi. *Được ủng hộ: cho flow thấy bản ước lượng thì nội dung rơi từ 37,5 xuống 22,2 % (docs/03, 3.13a).*
2. Chuyển động chậm của cánh tay là tư thế và chỗ đứng của người ký, câu văn không nói tới, nên giữ ở trung bình; phần nhanh và ngón tay thì phải trả về như người thật. *Được ủng hộ: vận chuyển cả phần chậm thì Body tăng 1,0.*
3. Mạng cần được báo mỗi từ được ký chắc tới đâu, vì người ký bỏ nhiều từ. *Được ủng hộ trên How2Sign (docs/03, 3.9), nhỏ trên CSL.*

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
# cả công thức: ước lượng, vận chuyển, chấm trên validation (khoảng 18 GB bộ nhớ GPU; PHOENIX 35 phút, CSL hơn 1 giờ, How2Sign hơn 2 giờ khi máy chia đôi)
python scripts/run.py --method articulator_flow --data csl_smplx --name <tên> --seeds 0
# chỉ chấm một checkpoint đã có
python scripts/run.py --method articulator_flow --data csl_smplx --name <tên> method.trained=outputs/caf_improve/ckpt/csl/draft_carried.pt
# từng phần, đủ mọi lựa chọn (các hàng ablation)
PYTHONPATH=.:src python -m methods.articulator_flow.train csl <tên> --help
PYTHONPATH=.:src python -m methods.articulator_flow.transport csl <tên> --slow 0.7 0 0 --hold
# xem lại một bản: số liệu từng bộ phận, đường cổ tay, ảnh render
docs/caf_sign_improve/audit/review.sh csl <tên>
```

**Phụ thuộc.** Khởi tạo từ một checkpoint của V23 học trên tập train của cả ba bộ (phải công bố; `--init none` là bản không dùng nó), dùng codec và latent đã lưu của V23 (`outputs/chereme_anchor_flow/`), và tệp dãy ký hiệu làm sẵn (`outputs/caf_improve/plans/`). Dãy dựng lại được từ đầu bằng `python scripts/make_sign_plans.py csl_smplx --out <thư mục>` (mã chung ở `src/slp/planning/`; cần `nltk` và `jieba`), không đọc gloss.

## Mã

| Tệp | Việc |
|---|---|
| `transport.py` | **Phần mới chính:** flow mù đưa bản ước lượng tới chuyển động thật; giữ phần chậm |
| `model.py` | Qwen, thời lượng, dáng ký hiệu và cách trải theo thời gian |
| `prototypes.py` | Mạng viết dáng ký hiệu từ tên và độ chắc |
| `train.py`, `infer.py`, `method.py`, `config.yaml` | Học mạng ước lượng, sinh, giao diện `scripts/run.py`, công thức mặc định |
| `losses.py` | Sai số của bài toán, mỗi bàn tay chấm hai lần; loss độ dài |
| `plans.py` | Dãy ký hiệu thành tensor |
| `codec.py`, `geometry.py`, `language.py`, `objectives.py`, `data.py` | Rút nguyên văn từ V23, chỉ phần cần dùng; V23 không bị sửa |
| `cascade.py`, `critic.py` và các cờ `--cascade chain/together --critic --size --signers --direct --sign-levels --split …` | Các bản trước (flow nằm trong mạng ước lượng, mạng phê bình), giữ để tái lập được các hàng so sánh trong docs/03 |

## Nhật ký

- 2026-12-27: công thức "ước lượng rồi vận chuyển"; cấu hình mặc định đổi theo.
- 2026-12-26: bản báo cáo `residual` tách sang `methods/sign_residual_flow/`.
- 2026-12-25: tách khỏi `methods/chereme_anchor_flow/sign_anchor/`. Đầu ra của mã mới và mã cũ trùng nhau tuyệt đối trên ba checkpoint (CPU, 3 câu mỗi bản).
