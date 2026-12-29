# Bảng đích và điều kiện so sánh của tab 0

Đối chiếu nguồn gốc ngày 29/12/2026. Bảng dưới là **số bài báo**, dùng để định hướng. Điều kiện so sánh phải được kiểm riêng khi chốt. Không lấy chênh với validation để tuyên bố vượt hoặc chọn hyperparameter. Không suy ra SOTA toàn lĩnh vực chỉ từ ba bài này.

| Hệ và nguồn | PHOENIX-2014T | CSL-Daily | How2Sign |
|---|---|---|---|
| [SEEL, bảng 1, §4, A.2](https://arxiv.org/html/2611.33588v1#S4) | 4,45 / 6,19 / 62,46 | 5,48 / 7,36 / 41,84 | 5,62 / 8,88 / 36,05 |
| [MaDiS, bảng 1](https://arxiv.org/html/2601.19577#S4) | 4,97 / 6,59 / 57,94 | 5,99 / 7,96 / 38,61 | 6,59 / 9,45 / 34,27 |
| [SignNMFlow, bảng 1–2](https://arxiv.org/html/2609.33339v1#S4) | 4,37 / 5,57 / — | 5,73 / 7,43 / — | 6,76 / 9,72 / — |
| [SignNMFlow-M, bảng 1–2](https://arxiv.org/html/2609.33339v1#S4) | 4,42 / 5,75 / — | 5,94 / 7,73 / — | 6,74 / 9,77 / — |

Mỗi ô gồm **DTW-JPE Body ↓ / Hands ↓ / SiCLIP R@1 (%) ↑**. Dấu — là bài không báo cột đó. Bảng gốc sắp thứ tự bộ khác nhau. Khi đọc luôn dò tiêu đề. Tách hẳn cột All.

| Đích bổ sung, DTW-PA-JPE Body ↓ / Hands ↓ | PHOENIX-2014T | CSL-Daily | How2Sign |
|---|---|---|---|
| [SignNMFlow](https://arxiv.org/html/2609.33339v1#S4.SS2) | 3,85 / 1,07 | 5,10 / 1,30 | 6,01 / 2,07 |
| [SignNMFlow-M](https://arxiv.org/html/2609.33339v1#S4.SS2) | 3,91 / 1,08 | 5,31 / 1,33 | 5,99 / 2,06 |

## Điều kiện phải đối chiếu

1. **Tách protocol.** SignNMFlow §4.1 lấy How2Sign từ NSA và PHOENIX, CSL từ SOKE. How2Sign nội bộ `how2sign_smplx_soke` phải xác minh reference, lọc, FPS và ID trước so thẳng. Phân biệt train một bộ với -M và tiền huấn luyện đa ngữ của V23. Đối chiếu độ dài, EOS, text-only, giám sát, keyframe, sampling và cách chọn checkpoint. Lưu số công bố, tái hiện, val và test thành các hàng riêng.
2. **DTW.** Dùng [metrics.py](../../src/slp/evaluation/metrics.py) trong các run hợp lệ. Body 12 điểm gốc chậu, Hands 21 điểm mỗi tay gốc cổ tay, trung bình hai tay. Cộng dồn theo đường DTW riêng, sau đó trung bình clip. Tỷ lệ tổng số khung và phân bố theo nhóm độ dài đi cùng điểm. Kéo giãn đồng đều, oracle, độ dài GT hay V23 chỉ để chẩn đoán. Kiểm tay vươn theo không gian thân riêng vì Hands đã trừ cổ tay.
3. **PA.** `soke_dtw_pa_jpe_body` fit toàn bộ khớp rồi đo 12 điểm, `soke_dtw_pa_jpe_body_ua` fit trên đúng 12 điểm. Giữ cả hai với nhãn rõ. Hands dùng `soke_dtw_pa_jpe_hand`. Tìm mã hoặc đối chứng tái lập trước kết luận cùng protocol SignNMFlow, không tự chọn biến thể thấp hơn.
4. **SiCLIP.** MaDiS commit [071828e, ma trận](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/models/madis.py#L248-L322), [xếp hạng](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/clip.py). Bản release dùng `dim=1`, đúng chỉ số đường chéo, batch 45, giữ batch cuối, cố định thứ tự validation. SEEL mô tả sign→text. Tên logits và trục thực tế, mask độ dài, caption trùng, crop và tập negative đều cần kiểm tra trước khi nhận là khớp hoàn toàn. [Kiểm toán sẵn có](../slp-motion-research/03-do-luong.md). Báo bản release làm cột chính, bản corrected của [siclip.py](../slp_redesign/audit/siclip.py) là chẩn đoán riêng. Dùng kiểm tĩnh và tráo câu cùng độ dài. Không train theo chính evaluator, chọn best-of-N bằng reference hay đổi batch để tăng điểm.

## Chấm cùng dự đoán trên validation

Từ gốc repo, thay biến bằng thư mục run đã kiểm tra. Đối số đầu là đối chứng, các run cùng seed. Dùng đường dẫn đầu ra chưa tồn tại.

```bash
nice -n 10 outputs/slp_redesign/venv_siclip/bin/python -B -u .claude/skills/slp-research/scripts/compare_val.py phoenix "$CONTROL" "$PILOT" --out outputs/residual/reviews/"$ID"/comparison.json
```

[compare_val.py](../../.claude/skills/slp-research/scripts/compare_val.py) dùng [bộ chấm đã có](../../configs/experiments/morae_slp/score_ssl_siclip.py) trên CPU, đọc DTW và PA từ `metrics.json`, kiểm metadata, đủ ID, pose, seed run và phát hiện dự đoán trùng. Ghi hash checkpoint, evaluator, config, pose, thứ tự câu, kết quả theo ID và CI chênh lệch SiCLIP lấy mẫu lại cả nhóm truy hồi. Đây là CI có điều kiện trên cách chia batch hiện tại. Phải đối chiếu riêng seed huấn luyện, đường sinh tự dự đoán độ dài, config/commit và độ biến thiên giữa seed. Để đưa vào bảng cuối, thực hiện theo [protocol của repo](../experiment_protocol.md) với kiểm thử scorer dùng chung.

Bản kiểm tra mở đầu được lưu ở `outputs/slp_research/review_20261229_205901/` theo bộ. Giữ nguyên cả kết quả âm và cảnh báo.
