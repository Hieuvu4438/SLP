# Giao thức đánh giá SOKE cho Multi-Mask JEPA + Compact RAE

Tài liệu này mô tả cách chấm text-to-pose trên PHOENIX-2014T theo reference và hình học của SOKE. Lượt đã chạy dùng checkpoint Multi-Mask seed 17, prediction có mặt trung tính và reference giữ biểu cảm gốc. Bảng 1 của SOKE còn có back-translation BLEU-4. Cột đó còn thiếu trong lượt này vì checkpoint dịch ngược PHOENIX dùng trong paper chưa được xác minh. [Signs as Tokens, §4.1 và Bảng 1](https://arxiv.org/html/2411.17799v3#S4.SS1) · [Implementation SOKE](https://github.com/2000ZRL/SOKE).

## 1. Khóa split, checkpoint và đầu vào sinh

1. Dùng annotation gốc `data/raw/soke/Phoenix_2014T/phoenix14t.test` và các fit đi kèm. Lượt này có **642 ID test duy nhất**, khớp tập ID của packed `phoenix_smplx`, không giao với manifest train/validation. Run train có **7.092 clip train, 519 clip validation**. Khớp theo ID gốc. Hậu tố trong NPZ thay `/` bằng `__`. Ghi số annotation, số dự đoán, số clip chấm và nguyên nhân loại nếu có.
2. Chốt checkpoint và cấu hình sinh bằng validation trước khi chấm test. Lượt này dùng [model.pt](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/model.pt) với SHA-256 `5d0698a8d4e2bed15e56b6a360a386cd2d7008683e23b6a5b4e4c53602f686aa`. Ghi checkpoint, seed, sampler, số lần gọi trường vận tốc, guidance, cadence và nguồn duration. Giữ test cho đánh giá sau khi đã chốt các lựa chọn.
3. Gọi `predict` trên text tiếng Đức và ngôn ngữ `de_DGS`, để head duration tự quyết định số frame. Lượt này lấy một mẫu mỗi clip, seed 17, Heun 25 bước (50 lần gọi trường vận tốc), CFG 1.0. Prediction dùng noise xác định từ seed, ID và text. Giữ nguyên độ dài theo thời lượng mô hình sinh. Một thí nghiệm dùng độ dài ground truth phải có nhãn oracle riêng. [Đường infer](../method.py) · [Sampler](../flow.py) · [Thiết lập lượt PHOENIX](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/config.resolved.yaml).

## 2. Cadence và pose đưa vào evaluator

| Thành phần | Quy tắc PHOENIX của lượt chấm test |
|---|---|
| Nguồn reference | Dùng `load_phoenix_sample` của SOKE revision `5cbc55d84b5a7cbf05a9cf020c468052e8d94d00`. Loader đọc frame theo thứ tự tên và giữ cadence gốc của pose PHOENIX. RWTH công bố video ở 25 fps. `FRAME_RATE: 20.0` trong config SOKE là giá trị cấu hình và riêng đường đọc PHOENIX này không dùng nó để resample. |
| Chuẩn hóa reference | `(raw - SOKE_mean) / (SOKE_std + 1e-10)`. Stats lấy từ release SOKE. Giữ 133 chiều, gồm jaw/expression gốc. |
| Chiều dài reference | Theo `Text2MotionDatasetToken.__getitem__` của config SOKE. Với dưới 40 frame, lấy chỉ số nguyên `linspace(0, T-1, 40)`. Với trên 400 frame, lấy chỉ số tương tự cho 400 frame. Trong khoảng 40–400, cắt giữa về bội của 4, bắt đầu tại `(T - floor(T/4)*4)//2`. Repo có helper tương đương tên `madis_crop`. |
| Prediction | Multi-Mask sinh ở 20 fps. Chuyển rotation vật lý lên lưới 25 fps bằng SLERP đường ngắn trên SO(3) với mốc đầu và phần thời gian mà các frame gốc bao phủ. Đóng gói axis-angle 133D với jaw và expression bằng 0 trong không gian **chưa chuẩn hóa** rồi áp dụng cùng SOKE stats. Giữ thời lượng dự đoán sau chuyển cadence, không áp quy tắc crop reference lên prediction. |
| Kiểm tra | Mỗi ID có đúng một chuỗi hữu hạn `[T, 133]`, T dương, đúng thứ tự và đối chiếu được với reference. Lượt này chấm 642/642. |

Nguồn xác định cadence và crop. [RWTH PHOENIX-2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/) · [Config SOKE](../../../third_party/SOKE/configs/soke.yaml) · [Loader frame gốc](../../../third_party/SOKE/mGPT/data/humanml/load_data.py) · [Dataset token của SOKE](../../../third_party/SOKE/mGPT/data/humanml/dataset_t2m_token.py) · [Chuyển rotation và xuất format](../pose.py).

Schema release gồm **30 chiều body + 45 tay trái + 45 tay phải + 3 jaw + 10 expression**. Mỗi khớp manual có 3 chiều axis-angle khi export. Encoder Multi-Mask dùng 40 khớp với rot6d (240 chiều/frame). Phép nội suy thực hiện ở rotation vật lý, xử lý `hand_mean` cùng quy ước với SMPL-X. Đặt normalized jaw/expression bằng 0 sẽ cho giá trị *mean* của SOKE thay vì giá trị trung tính. [Pose adapter](../pose.py) · [Audit nguồn và FK](../RESEARCH.md).

Cadence là một phần của phép chấm vì DTW cộng lỗi qua các frame trên đường căn. `python -m methods.multimask_jepa_rae validate` chạy **519 clip dev, 20 fps, mặt trung tính ở cả hai phía**. Dùng bảng đó cho chẩn đoán dev theo cùng điều kiện. Khi đánh giá CSL-Daily hoặc How2Sign, đọc từng nhánh của loader upstream và kiểm lại tập ID hợp lệ. Đường PHOENIX 25 fps riêng này không áp dụng cho chúng. Chẳng hạn nhánh How2Sign của SOKE giảm clip có FPS > 24 về 24 fps theo sampling của release. [Lệnh validation](../__main__.py) · [Loader SOKE theo corpus](../../../third_party/SOKE/mGPT/data/humanml/load_data.py).

## 3. FK, căn khớp và DTW

1. Giải chuẩn hóa đặc trưng và chạy **SMPL-X neutral** với beta cố định của SOKE. Khôi phục root và lower-body pose bằng 0, giữ jaw/expression của từng đầu vào, đặt mắt về 0 theo đường upstream. Dùng danh sách **12 điểm thân trên** của SOKE và **21 điểm mỗi tay**, trong đó các điểm tay được lấy từ hand regressor trên mesh. 12 điểm chấm thân khác tập 10 khớp rotation thân mà Multi-Mask dự đoán. [SOKE `feats2joints`](../../../third_party/SOKE/mGPT/data/H2S.py) · [FK và joint map trong repo](../../../src/slp/evaluation/smplx_fk.py).
2. Với **DTW-JPE**, mỗi cặp frame được dịch sao cho joint gốc trùng nhau. Dùng pelvis cho body và wrist riêng cho từng bàn tay. Local cost là trung bình khoảng cách Euclid theo các điểm của vùng được chấm. Với **DTW-PA-JPE**, tính similarity transform (scale, rotation, translation) cho từng cặp frame trước khi tính local cost. Thân dùng fit trên toàn skeleton rồi tính lỗi ở 12 điểm thân trên. Tay fit riêng trên 21 điểm của mỗi bàn tay.
3. Tính đường DTW tối ưu cho từng vùng và lấy **tổng cost trên đường**, rồi lấy trung bình qua clip. Cột tay là trung bình điểm DTW của hai tay. Giá trị có đơn vị khoảng cách cộng dồn theo đường DTW, với tọa độ nguồn tính bằng mét. Khi báo thêm phép chia theo độ dài đường DTW, ghi rõ tên và đơn vị mỗi bước. Khi báo PA thân chỉ fit trên 12 điểm thân trên, dùng thêm nhãn `body_ua` cùng cột fit toàn skeleton. [DTW upstream](../../../third_party/SOKE/mGPT/metrics/dtw.py) · [Evaluator vector hóa và cách tổng hợp trong repo](../../../src/slp/evaluation/metrics.py).
4. Map khóa theo **phép căn thực tế**. Checkout SOKE ghi state `DTW_MPJPE_PA_*` nhưng mặc định gọi `align_idx=0`, nghĩa là JPE căn tịnh tiến. Công tắc `align_idx=None` chọn PA. Lượt này thực hiện cả hai phép căn qua evaluator vector hóa của repo. Giá trị khớp hàm upstream trong 12 trường hợp smoke với sai khác tuyệt đối tối đa khoảng `4.43e-7`, và trên một fixture cắt từ clip test thật với sai khác tối đa `6.24e-8` ở thân và hai tay. Kiểm này chứng minh nhất quán số học trên các fixture. Cột PA thân trong Bảng 1 vẫn cần xác nhận chi tiết đường đánh giá gốc để đối chiếu tuyệt đối, nên giữ cả cột body và body_ua trong JSON. [Tên biến và công tắc trong SOKE](../../../third_party/SOKE/mGPT/metrics/t2m.py#L146) · [Trao đổi về PA trên PHOENIX](https://github.com/2000ZRL/SOKE/issues/6).

## 4. Back-translation BLEU-4

SOKE báo BLEU-4 để đo khả năng bộ dịch ngược suy ra nội dung từ pose sinh. Trước khi điền cột **SOKE B-T**, xác minh checkpoint pose-to-text cho PHOENIX, định dạng input, normalization, độ dài, tokenizer, beam, casing, phương pháp tính BLEU và toàn bộ manifest với nguồn gốc scorer. Nếu dùng bộ dịch ngược nội bộ, ghi tên scorer và cấu hình cùng một hàng, chấm prediction và reference với cùng điều kiện. Lượt này chưa có SOKE B-T vì README/release kiểm được chỉ cung cấp tokenizer/generator và các asset khác, còn checkpoint back-translator đúng của bảng PHOENIX chưa được xác minh. Các số BLEU-4 nội bộ của method khác trong [báo cáo kết quả](PHOENIX_SEED17_RESULTS.md) giữ nguyên nhãn nội bộ. [Paper SOKE](https://arxiv.org/html/2411.17799v3#S4.SS1) · [Danh sách model trong release](https://github.com/2000ZRL/SOKE#models).

## 5. Đường chấm chuẩn trong repo

Từ root repo, dùng CLI dưới đây với thư mục output mới. Dùng `--split test` sau khi chốt checkpoint trên dev. `--limit` chỉ dùng cho smoke trên validation. Đường này hỗ trợ **PHOENIX-2014T**. Với corpus khác cần adapter nạp reference riêng tương thích loader của SOKE.

```bash
run=outputs/multimask_jepa_rae_phoenix_full_seed17
OMP_NUM_THREADS=4 python -m methods.multimask_jepa_rae evaluate-soke \
  --checkpoint "$run/model.pt" --split val --output outputs/soke_phoenix_seed17_val
```

`metrics.json` ghi split, ID, hash checkpoint/prediction/annotation, revision và hash file loader/config SOKE, cadence, crop rule, sampler và bốn DTW của bảng paper. `soke_dtw_pa_jpe_body_ua` lưu thêm phép căn chỉ trên thân trên. `predictions_25fps.npz` lưu mỗi chuỗi 133D đã chuẩn hóa SOKE theo ID đã đổi `/` thành `__`, để scorer pose-to-text hoặc phép đối chiếu sau dùng lại cùng prediction. Khi chấm test, CLI kiểm ID test không giao với train/dev, đối chiếu thêm manifest của checkpoint khi có, và ghi audit cho toàn bộ 642 clip. Nếu dùng checkpoint flow thay thế, thêm `--flow-checkpoint` và giữ nguyên các phần khác của `model.pt`. CLI kiểm danh tính run và lưu SHA-256 cùng bước của flow override.

Để tính BLEU-4, chạy pose-to-text scorer đã xác minh trên archive rồi cung cấp JSON có trường `predictions_sha256`, `scorer`, `scorer_checkpoint_sha256`, `decode` và `hypotheses`. `hypotheses` là map từ đúng ID trong `metrics.json` đến chuỗi dự đoán, còn `decode` ghi tokenizer, beam và cấu hình tiền xử lý thực tế. CLI đối chiếu hash archive, annotation đã lưu, ID và revision, kiểm định dạng SHA-256 của scorer, rồi dùng `raw_corpus_bleu` từ release SOKE theo từ. Nguồn gốc scorer và cấu hình decode do người chạy xác minh. Cần đúng checkpoint và cấu hình SOKE paper để gắn nhãn điểm có thể đối chiếu trực tiếp với Bảng 1.

```bash
python -m methods.multimask_jepa_rae score-soke-bt \
  --evaluation outputs/soke_phoenix_seed17_val --hypotheses /path/to/hypotheses.json
```

[Code adapter PHOENIX và BLEU](../soke_eval.py) · [Joint và DTW](../scoring.py) · [BLEU trong SOKE release](../../../third_party/SOKE/mGPT/metrics/utils.py#L612).

## 6. Lệnh của lượt test seed 17 đã lưu

Lệnh dưới đây tái chạy đúng lượt PHOENIX seed 17 từ root repo trong môi trường Python có PyTorch, CUDA, SMPL-X và mBART đã lưu. Script gắn với artifact run cụ thể và sử dụng snapshot của run. Mỗi lần chạy ghi lại dự đoán, điểm và dòng audit của test, nên ưu tiên đọc artifact đã có khi tra cứu kết quả.

```bash
run=outputs/multimask_jepa_rae_phoenix_full_seed17
OMP_NUM_THREADS=4 PYTHONPATH="$PWD/$run/source/src:$PWD/$run/source" \
  python -u "$run/soke_phoenix_test/evaluate_test.py"
```

- [Script chấm đã chạy](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/evaluate_test.py) đọc loader PHOENIX gốc, kiểm ID, khớp stats checkpoint với stats SOKE, hậu xử lý prediction rồi gọi evaluator hình học.
- [Log](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/eval.log) ghi 642/642 prediction lúc khoảng 134,9 giây sau khi bắt đầu chương trình. Lượt chạy hoàn tất sau **391,8 giây**.
- [Metrics test](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/metrics_test.json) giữ đủ seed, hash, FPS, expression và length protocol. [Archive prediction](../../../outputs/multimask_jepa_rae_phoenix_full_seed17/soke_phoenix_test/predictions_test_25fps.npz) chứa đúng 642 pose hữu hạn đã chuẩn hóa theo SOKE. [Audit log của repo](../../../results/test_access_log.jsonl) ghi sự kiện bắt đầu và hoàn tất.
- Với run mới, lưu cùng bộ metadata, đối chiếu ID theo annotation chính thức, kiểm số frame và tính hữu hạn, rồi lưu điểm và predictions cùng output directory. Các cột còn thiếu ghi rõ `unavailable` cùng lý do. Các số dev, test, 20 fps, cadence gốc và nguồn độ dài phải có nhãn hiển thị trong mọi bảng so sánh.
