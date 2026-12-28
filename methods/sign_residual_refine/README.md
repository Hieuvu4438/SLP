---
status: exploring
created: 2026-12-28
---

# sign_residual_refine

Thư mục phát triển tiếp từ mốc đã báo cáo [`sign_residual_flow`](../sign_residual_flow/README.md) (gọi tắt là Residual). Mốc đó giữ nguyên; mọi thay đổi nằm ở đây, bật tắt bằng cờ.

## Nguồn và khác biệt

- `codec.py`, `geometry.py`, `language.py`, `objectives.py`, `data.py`, `plans.py`, `prototypes.py`: chép nguyên từ `sign_residual_flow` tại commit 2612975.
- `model.py`, `train.py`, `infer.py`, `method.py`: cùng phép tính, đã bỏ các nhánh không thuộc bản báo cáo (`cascade`, `split`, `signers`, `sign_levels`, `feel_prototype`, `direct`, `draft_dtw`).
- Mới: `--estimator flow | refine | once`, `--steps`, `--absolute`.
- **Kiểm tra tương đương** (28/12, CSL, hạt giống 0, 100 bước pha 1): checkpoint của mã mới trùng từng bit với một lượt của mã cũ. Hai lượt của chính mã cũ có thể lệch nhau (GPU không tất định), nên cùng hạt giống không bảo đảm cùng kết quả. Test: `tests/sign_residual_refine/`.

## Cách chạy

```bash
python scripts/run.py --method sign_residual_refine --data csl_smplx --name <tên> --seeds 0 method.train.estimator=refine
```

Mặc định là Residual học lại. Đầu ra dùng độ dài mạng tự đoán. Đầu vào có sẵn cần có: `outputs/chereme_anchor_flow/v20/{caget,cache_caget}`, `v23/stage4`, `outputs/sign_residual_flow/plans`.

## Tài liệu

- [01, đường đi từ câu tới SMPL-X và bảng quyết định từng khối](docs/01_bang_module.md)
- [02, nhật ký: phiếu viết trước khi chạy, kết quả, quyết định](docs/02_nhat_ky.md)
- [03, giao thức so với SEEL và SignNMFlow, ô nào so được](docs/03_giao_thuc_so_sanh.md)
