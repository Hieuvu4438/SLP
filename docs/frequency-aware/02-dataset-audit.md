# Pilot đo phổ trên PHOENIX-2014T, CSL-Daily và How2Sign

## Dữ liệu trên server

| Corpus | Pose train/dev/test có sẵn | Cadence dùng trong pilot | Đặc điểm cho phân tích |
| --- | --- | --- | --- |
| PHOENIX-2014T, DGS | 7.092 / 519 / 642 trong data/processed/madis/Phoenix_2014T | 25 Hz theo RWTH. Packed fits theo frame clip. | Miền dự báo thời tiết, độ phân giải thấp, có gloss cấp câu. Dùng để tái hiện nhanh và theo dõi sự khác biệt wrist/hand. [RWTH](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/) |
| CSL-Daily, CSL | 18.399 / 1.077 / 1.176 trong data/processed/madis/CSL-Daily | 30 Hz theo bài dataset. | Text/gloss, người ký và các câu lặp hỗ trợ kiểm variation/caption match. Dùng làm tập xác nhận hình ngón và nonmanual, với kiểm chất lượng mặt riêng. [Bài CVPR](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhou_Improving_Sign_Language_Translation_With_Monolingual_Data_by_Sign_Back-Translation_CVPR_2021_paper.pdf) |
| How2Sign, ASL | 30.965 / 1.724 / 2.318 trong data/processed/madis/How2Sign trước loại lỗi SOKE. Pilot áp blacklist SOKE. | FPS trong CSV per-clip: 23/24/30/50/60 ở mẫu train. Sau pack chưa có kiểm PTS từng frame. | Clip từ video dài, có transcript/realignment. Bắt buộc kiểm cadence thực trước kết luận mức Hz giữa các tập. Video ID là đơn vị bootstrap. [How2Sign](https://how2sign.github.io/) · [Neural Sign Actors](https://arxiv.org/abs/2312.02702) |

Số lượng là danh sách có pose, đối chiếu với [data README](../../data/README.md) và [loader](../../src/slp/data/sign_smplx.py). Các file packed là fitted SMPL-X, dùng hằng số hình học của rig để chiếu FK. Chưa xác minh đồng bộ với RGB, tính liên tục của chỉ số frame trong archive hay nguồn mocap độc lập. MaDiS crop và subsample How2Sign sửa số lượng/frame spacing, nên pilot đọc raw packed poses, giữ thứ tự trên đĩa. Test giữ kín.

## Hai phép đo đã chạy

**A. Phổ theo part.** Chọn tối đa 1.000 clip mỗi train/dev mỗi corpus bằng seed 20261130. Đọc axis-angle parent-local và thêm neutral hand mean giống SOKE trước khi chuyển sang rotation. Pose là hai cột ma trận. Vận tốc quay là $F_s\log(R_i^\top R_{i+1})$, expression dùng coefficient gốc và sai phân. Torso dùng spine1/2/3, head dùng neck/head, arm dùng clavicle/shoulder/elbow, wrist tách riêng. Welch Hann trên cửa sổ 2 s, mặc định overlap 50%, detrend hằng số, mean power trên tọa độ của part. Chuẩn hóa mỗi phổ theo tổng power trong 0,5–10 Hz hoặc 0,5–8 Hz. Bỏ bin DC. f90 là phân vị của power **trong dải này**, nội suy theo bin 0,5 Hz. PSD cửa sổ đo phần thay đổi. Cần đo static handshape bằng đại lượng riêng. Log RMS theo part để đọc absolute scale, expression RMS có đơn vị coefficient/s còn rotation RMS là rad/s theo component. Spike một frame bất thường chỉ là proxy.

**B. Cắt dải và đo FK.** Chọn 180 clip train mỗi corpus với seed 391, giữ đủ dài và nhất quán duration nếu có. Lần lượt lọc DCT-II (whole clip) hai cột quay tại 2/3/5/8 Hz, đổi riêng chuỗi arm phải, local wrist phải, finger phải hoặc cả ba. Ghép lại ma trận trực chuẩn, rồi chạy [SOKE FK](../../src/slp/fingertip_fk.py) với fixed shape tới wrist và năm tip phải. Cột p95 tính từ tất cả frame × 5 tip trong clip, bảng báo median qua clip. Cột local_tips trong CSV chỉ trừ wrist position, vẫn chứa thay đổi orientation. Muốn đo riêng handshape cần quay điểm về palm frame. Arm/wrist/fingers lọc độc lập là can thiệp lên pose fit, có thể gây lệch contact hoặc ringing. Chưa chấm sign identity cho các clip lọc.

## Coverage và giới hạn FPS

| Corpus | Train lấy / hợp lệ / strict | Dev lấy / hợp lệ / strict |
| --- | ---: | ---: |
| PHOENIX | 1.000 / 922 / 922 | 519 / 457 / 457 |
| CSL | 1.000 / 898 / 898 | 1.000 / 937 / 937 |
| How2Sign | 1.000 / 842 / 319 | 1.000 / 824 / 250 |
| Tổng | 3.000 / 2.662 / 2.139 | 2.519 / 2.218 / 1.644 |

Hợp lệ nghĩa là finite và đủ mẫu velocity để đặt một cửa sổ 2 s. Strict ở How2Sign yêu cầu số frame chia FPS rồi chia duration nằm trong khoảng 0,9–1,1. Train đọc DURATION nếu có. Dev dùng END_REALIGNED trừ START_REALIGNED vì CSV không có cột đó. Median duration ratio lần lượt 0,983 và 0,899. Cohort strict 24 Hz còn 271 train và 244 dev. Filter tính nhất quán giữa metadata và fit có thể ưu tiên kiểu clip nhất định. Chênh ratio cũng có thể do realignment/crop và cần kiểm video để xác định nguyên nhân. Bảng chính dùng strict, CSV có cả all và strict-24. [Coverage](figures/coverage.csv) · [FPS How2Sign](figures/how2sign_fps.csv)

## Kết quả A. Nhanh ở bộ phận nào?

Trung vị **f90 pose (Hz)**, train strict, dải 0,5–10 Hz.

| Part | PHOENIX | CSL | How2Sign |
| --- | ---: | ---: | ---: |
| Torso | 3,40 | 2,31 | 3,33 |
| Head | 1,71 | 1,88 | 1,75 |
| Arm trái / phải | 2,84 / 3,13 | 2,47 / 2,35 | 2,25 / 2,74 |
| Wrist trái / phải | 5,30 / 5,92 | 2,66 / 2,71 | 2,76 / 3,20 |
| Fingers trái / phải | 5,49 / 5,92 | 3,32 / 3,49 | 4,14 / 4,74 |
| Jaw | 3,28 | 3,00 | 2,56 |
| Expression | 3,47 | 4,04 | 3,02 |

![PSD pose và velocity theo part](figures/part_psd.png)

- **Ngón nhanh hơn arm trong fits.** Chênh trung bình trên từng clip của tỷ phần pose >3 Hz, fingers phải trừ arm phải, theo thứ tự PHOENIX/CSL/How2Sign là **+13,77 / +6,55 / +8,33 điểm phần trăm**. Khoảng bootstrap 95% tương ứng **[13,22–14,36] / [6,13–6,96] / [7,75–9,03]**. Dev cùng chiều. Bootstrap 1.000 lần, nhóm theo prefix broadcast ở PHOENIX, prefix ID theo cụm câu ở CSL và video ở How2Sign. Prefix là proxy, nên CI mô tả cohort hiện có.
- **Cổ tay cần độ phân giải riêng.** Fingers phải trừ wrist phải là **+0,82 / +4,07 / +6,11 điểm %** ở train strict. PHOENIX dev CI chứa 0 với cả cap 10 và 8 Hz. How2Sign strict-24 chênh **+6,23** train và **+6,65** dev, nên chênh fingers/wrist ở How2Sign vẫn có trong cohort 24 Hz. Wrist phải có RMS local lớn hơn fingers phải trong cả ba corpus.
- **Head pose khá chậm, nonmanual có phân hóa.** Median power >3 Hz của expression CSL là **15,5%**, fingers phải **12,1%** và head **4,7%**. Expression là latent coefficient của fitter. Cần xem RGB và coherence trước khi liên hệ dải này với brow/mouthing.
- **Velocity nhạy tail.** Khi hạ cap từ 10 xuống 8 Hz, f90 vận tốc của fingers phải PHOENIX đổi khoảng 9,23 → 7,42 Hz. Phổ velocity gần phẳng ở phần trên cho nhiều part và cũng nhạy sai phân/jitter. Pose PSD và hiệu ứng FK thích hợp hơn để chọn sweep ban đầu. Thêm neutral hand mean làm đổi f90 pose ngón phải dưới 0,01 Hz ở trung vị cả ba corpus so với lần đo dùng rotvec thô.

[Toàn bộ band summaries](figures/band_summary.csv) · [Paired deltas và bootstrap](figures/paired_band_differences.csv)

## Kết quả B. Bỏ dải nào làm FK lệch nhiều?

Median p95 **độ lệch đầu ngón theo cm** khi xóa trên 3 Hz. Coverage phép này là **163 PHOENIX, 166 CSL và 69 How2Sign**.

| Part bị lọc | PHOENIX | CSL | How2Sign |
| --- | ---: | ---: | ---: |
| Arm phải | 6,99 | 5,28 | 3,26 |
| Wrist phải | 7,13 | 4,16 | 3,50 |
| Ngón phải | 4,18 | 3,01 | 3,23 |
| Cả arm/wrist/ngón phải | 10,30 | 7,52 | 5,24 |

![Ảnh hưởng của cutoff lên đầu ngón theo FK](figures/band_deletion.png)

Ở 5 Hz, khi lọc riêng wrist phải, p95 vẫn là **5,83 / 2,68 / 2,65 cm** theo thứ tự trên. Wrist location giữ nguyên trong phép lọc local wrist. Tip có thể lệch do đổi orientation của cả bàn tay. Lọc arm trên 3 Hz làm vị trí wrist lệch **2,16 / 1,80 / 1,03 cm** (median qua clip của mean qua frame), tác động đồn tới tip qua cánh tay đòn. Ảnh hưởng FK và phần trăm công suất pose trả lời hai câu khác nhau. Dải nhanh có thể chứa noise. Kết quả đủ để yêu cầu mô hình có khả năng giữ hoặc sửa quanh event, và chọn các can thiệp ngữ nghĩa tiếp theo. [Bảng 2/3/5/8 Hz](figures/deletion_summary.csv)

**Cách xem STFT.** Các hình là một ví dụ train đủ dài mỗi corpus, cùng trục giây cho mọi part trong clip. Màu là dB tương đối theo đỉnh riêng của panel. Xem burst đồng thời và trường hợp có dải cao kéo dài, rồi chuyển sang RGB/FK và hand confidence để định nguồn. Hình đã có cho [PHOENIX](figures/phoenix_stft.png), [CSL](figures/csl_stft.png) và [How2Sign](figures/how2sign_stft.png). [Kế hoạch dashboard và đối chứng](04-experiment-plan.md)

## Tái tạo

Chạy từ thư mục repo. Cần numpy/scipy/matplotlib/pandas cho spectral audit và torch/smplx cùng neutral rig và stats SOKE cho FK. Nếu rig nằm chỗ khác, dùng --rig và SLP_SMPLX_DIR tương ứng. Các lệnh dưới chạy tuần tự và giới hạn BLAS/OMP, chương trình không spawn worker.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python docs/frequency-aware/spectral_audit.py --out outputs/frequency_aware/spectrum_rig --limit 1000
    python docs/frequency-aware/band_deletion.py --out outputs/frequency_aware/band_deletion.csv --limit 180
    python docs/frequency-aware/summarize_audits.py --spectrum outputs/frequency_aware/spectrum_rig --deletion outputs/frequency_aware/band_deletion.csv --out docs/frequency-aware/figures
    cp outputs/frequency_aware/spectrum_rig/*_stft.png docs/frequency-aware/figures/

CSV chi tiết theo clip ở outputs/frequency_aware. Các bảng gọn và plot nằm trong [figures](figures/). Các phép thử geometry, signal và sampling trên train/dev là pilot mô tả, dùng chọn study design. Chưa đánh giá sinh, back-translation hoặc nghiên cứu người ký cho model đề xuất.
