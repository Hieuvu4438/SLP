# Pilot latent flow trên PHOENIX

Dùng checkpoint seed 0 của SignRAE PHOENIX, gồm codec d64 đã hiệu chuẩn và DiT/mBART/duration đã học. Khóa codec, mBART và duration head. Mỗi nhánh tiếp tục học DiT 5.000 update trên cùng 7.092 clip train. Chấm một mẫu mỗi câu trên 519 clip dev với Euler 5 bước, CFG 1 và nhiệt độ 1. Kết quả áp dụng cho pilot warm-start một seed.

| Nhánh | Thay đổi |
|---|---|
| `iid` | Đường thẳng gốc, tiếp tục huấn luyện cùng ngân sách |
| `colored` | Noise Gaussian với tỷ lệ phương sai hai dải fit từ train và tổng phương sai khớp iid. Dùng cùng phép biến đổi lúc học và sinh. |
| `band_clock` | Đưa tín hiệu dải cao lên sớm hơn và dải thấp muộn hơn, giữ nguồn iid |
| `common_clock` | Cùng lịch tăng tốc trên tất cả dải |
| `fixed_covariance` | Covariance chéo giữa các mode cổ tay và hình tay, cố định theo tay và khớp RMS của nhánh theo pha |
| `phase_covariance` | Covariance thay đổi theo mức đồng hoạt động của cổ tay và hình tay ở cửa sổ 12 frame |
| `shuffled_phase` | Tráo hệ số theo từng tay trong các nhóm hoạt động gần nhau, giữ histogram của hệ số |

Fit hướng và ngưỡng hoạt động từ train. Số trong `articulation.json` gồm tương quan có dấu trên fold fit và fold broadcast giữ lại, mức bao phủ cửa sổ và tỷ lệ tráo giữa clip. Bootstrap theo bản tin cho JPE và PA-JPE tay. Job chỉ ghép cặp khi tên, nhóm bản tin và độ dài sinh của hai nhánh trùng hoàn toàn. Kết quả mô tả hình học và động học dev. Đánh giá nội dung và kết luận về nhiều seed cần dữ liệu riêng.

Chạy từ root của repo.

```bash
python -u configs/experiments/morae_slp/latent_flow_phoenix.py --name phoenix_seed0_5k
```

Chỉ có một tiến trình Python thực thi. Lock dùng chung giữ các nhánh và các lần chạy pilot tuần tự. DataLoader dùng 0 worker. Job chờ đủ bộ nhớ GPU giữa các nhánh. Để tiếp tục sau khi tiến trình đã dừng, chạy lại cùng lệnh và cùng tên. Các nhánh đã chấm xong được đọc từ trạng thái đã lưu. Nhánh bị dừng giữa training chạy lại từ cùng checkpoint V3. Tên job gắn với SHA nguồn và checkpoint để giữ tính nhất quán giữa các lượt chạy.

- `outputs/morae_slp/latent_flow_pilots/<name>/plan.json` lưu cấu hình và SHA.
- `status.json` ghi PID, nhánh đang chạy và các nhánh đã chấm.
- `results.json` ghi điểm đầy đủ và hiệu số ghép cặp.
- Mỗi nhánh có `metrics_history.jsonl`, `metrics.json`, `paired_dev.npz`, `predictions.npz` và checkpoint trong `outputs/runs/<name>_<arm>/morae_slp/`.

Mã đường flow nằm cạnh SignRAE trong các mô-đun pilot riêng. Job chọn lớp pilot qua API runner. Các CLI V3 vẫn nạp lớp và định dạng checkpoint cũ. Để nạp lại checkpoint của pilot, tạo `PilotMethod` từ `config.yaml` của run và gọi `load_checkpoint`. [Đặc tả nghiên cứu](../../../methods/morae_slp/LATENT_FLOW_RESEARCH.md)
