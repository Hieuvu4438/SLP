---
status: final   # exploring | promising | final | abandoned
created: 2026-12-26
---

# sign_residual_flow

Câu văn → chuyển động ngôn ngữ ký hiệu SMPL-X, **không dùng gloss, không truy hồi clip**. Đây là bản `residual` đã báo cáo, đã chấm test một lần trên cả ba bộ. **Folder này giữ cố định**; phát triển tiếp ở [`methods/articulator_flow/`](../articulator_flow/README.md).

## Phương pháp

1. **Dãy ký hiệu.** Từ câu văn đoán các ký hiệu cần ký và thứ tự của chúng (lập sẵn trong tệp dãy).
2. **Neo theo ký hiệu.** Qwen3-0.6B đọc câu và dãy, đoán độ dài clip và thời lượng từng ký hiệu; mỗi token chuyển động nhận trạng thái của ký hiệu nó thuộc về.
3. **Mẫu ký hiệu.** Mỗi ký hiệu có một mẫu 6 pha, trung bình các lần ký trong tập train. Khi train, mẫu bỏ phần của chính clip đang học.
4. **Phần sửa.** Flow 6 bước dự đoán phần cần sửa so với mẫu, nhìn lại tư thế 3D sau mỗi bước.

## Kết quả test (1 seed)

| Body / Hand, thấp là tốt | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| SEEL (số trong bài báo) | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| V23, bản nền | 4,436 / 5,821 | 5,492 / 7,307 | 6,468 / 9,019 |
| **`sign_residual_flow`** | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |
| Ký hiệu đọc được, V23 → bản này | 26,1 → 38,0 % | 22,5 → 44,9 % | – |

Hand tốt hơn SEEL trên PHOENIX và CSL; Body kém xa SEEL trên How2Sign. Hạn chế, tính công bằng và bảng đầy đủ nằm trong báo cáo.

## Báo cáo

| Tệp | Nội dung |
|---|---|
| [bao_cao/BAO_CAO.md](bao_cao/BAO_CAO.md) | Báo cáo chính, có số test, ảnh và hạn chế |
| [bao_cao/latex/main.pdf](bao_cao/latex/main.pdf) | Bản LaTeX, viết theo tên module học thuật; nguồn `main.tex`, số liệu `so_lieu.tex`, mã vẽ hình `hinh/nguon/` |
| `bao_cao/test_*.json`, `bao_cao/test_table.py` | Số test ghép cặp với V23 và script tính từ chuyển động đã lưu |

## Cách chạy

```bash
# chấm lại trên validation bằng mạng đã báo cáo
python scripts/run.py --method sign_residual_flow --data csl_smplx --name <tên> method.trained=outputs/sign_residual_flow/ckpt/{corpus}.pt
# train lại từ đầu, đúng cấu hình báo cáo (khoảng 18 GB bộ nhớ GPU)
python scripts/run.py --method sign_residual_flow --data csl_smplx --name <tên> --seeds 0
```

Dữ liệu: `phoenix_smplx`, `csl_smplx`, `how2sign_smplx_soke`. Hệ số độ dài của từng bộ đã nằm trong `config.yaml`.

**Cần có sẵn** (không nằm trong git): `outputs/sign_residual_flow/` gồm checkpoint, dãy ký hiệu cho train, validation, test và mã băm; `outputs/chereme_anchor_flow/` gồm codec, latent và checkpoint V23 để khởi tạo.

## Mã

- Chép nguyên từ commit `9d82ca6`, bản đã chạy test. Chỉ `method.py` và `config.yaml` khác: mặc định là cấu hình báo cáo, và hệ số độ dài chọn theo bộ.
- Đầu ra trùng tuyệt đối với bản đóng băng trên cả ba bộ (CPU, 4 câu validation mỗi bộ; `outputs/sign_residual_flow/same_as_frozen.py`).
- `cascade.py`, `losses.py` và các cờ `--cascade --split --draft-dtw --direct --signers --sign-levels --feel-prototype` thuộc những thử nghiệm khác, **không dùng** ở bản này; giữ lại để mã đúng y bản đã chấm.
