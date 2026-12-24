# Tổng quan tài liệu: sinh ngôn ngữ ký hiệu, biểu diễn chuyển động, flow matching và latent

Viết ngày 23/12/2026. Mục đích: chọn kiến trúc và cách huấn luyện cho kết quả tốt nhất ở bài toán text → chuyển động SMPL-X 133 chiều (PHOENIX-2014T, CSL-Daily, How2Sign).
Tài liệu này rút từ năm ghi chú chi tiết trong `sources/` (A: hệ thống sinh ký hiệu; B: chuyển động người; C: flow matching và tổng hợp tiếng nói; D: latent; E: lập kế hoạch nội dung). Muốn xem từng bài, từng bảng thì mở các file đó.

## 0. Kết luận chính

1. **Kế hoạch ký hiệu chỉ có ích khi được trải theo thời gian.** Cùng một chuỗi gloss: đưa vào bằng cross-attention cho WER 84,9; lặp lại theo thời lượng rồi trộn với khung lân cận cho 55,1 [SIGNER, Bảng 1, CSL-Daily].
2. **Khi điều kiện đã khớp thời gian, bộ sinh chuyển động gần như không quyết định nội dung.** Trong tiếng nói, hồi quy và flow có WER 2,0 và 2,1; flow chỉ làm giọng giống thật hơn [Voicebox, Bảng B2].
3. **Với dữ liệu nhỏ, nên hồi quy trước rồi mới dùng flow, và cho flow xuất phát từ kết quả hồi quy** [DiffSinger; Shallow Flow Matching; Grad-TTS; PriorGrad]. Một nghiên cứu cho kết quả hoà [CoMoSpeech].
   **Flow đó nên *vận chuyển* kết quả hồi quy sang chuyển động thật, không nên *lấy mẫu* theo câu:** mẫu có sai số gấp đôi [PMRF; Freirich] (mục 6.2).
4. **DTW gần như không thấy nội dung.** Cắt bỏ nửa sau mỗi clip làm DTW *tốt lên*, trong khi độ chính xác truy hồi rơi từ 70 xuống 16 [SRVQ, Bảng 6]. Một tư thế trung bình đứng yên có DTW ngang nhiều hệ thống đã công bố [LaCRoS, Bảng 1].
5. **Token rời rạc làm mất đúng thứ ta đang sai**: hình bàn tay và hướng lòng bàn tay trong token chỉ đoán được ở mức ngẫu nhiên [Gesture-token probe, Bảng 1, 4]. Đã có kế hoạch rõ ràng thì lợi thế của token (mô hình ngôn ngữ viết được) không còn.
6. **JEPA, VAE, FSQ không giúp nội dung tốt hơn** một autoencoder thường, cả trong tài liệu lẫn thí nghiệm nội bộ (mục 5).
7. **Không bài nào đo riêng hình bàn tay, hướng lòng bàn tay, vị trí đặt tay hay quan hệ hai tay của ký hiệu sinh ra ở mức câu.** Đây là phần chẩn đoán ta phải tự làm (`01_chan_doan_tung_bo_phan.md`).

## 1. Phạm vi và cách đọc

- Đọc khoảng 300 bài; mỗi ghi chú trong `sources/` ghi rõ bài nào đọc cả bài, bài nào chỉ đọc bảng, bài nào chỉ đọc tóm tắt.
- **SOKE protocol**: DTW-JPE Body/Hand là tổng khoảng cách khớp dọc đường DTW, không chia cho độ dài. Clip ngắn hơn thì điểm thấp hơn. Thấp là tốt.
- **WER** (tỉ lệ lỗi gloss) và **BLEU-4** khi dịch ngược (B4) chỉ so được trong cùng một bảng, vì mỗi bài dùng một bộ chấm riêng.
- "Tự tính" là phép tính của tôi trên số đã in.
- Phần lớn bài cuối 2026 là bản arXiv, chưa qua phản biện; nhiều bảng chỉ chạy một lần. Một baseline chạy lại năm lần kém bản công bố 5 điểm WER, dao động ±2,4 [PIDiffSign]. Vì vậy chênh lệch dưới 3 điểm WER không phải bằng chứng.

## 2. Các hệ thống sinh ngôn ngữ ký hiệu

### 2.1 Điểm nào so được với nhau

Chỉ gồm hệ thống chỉ nhận text, tự đoán độ dài, dùng cùng dữ liệu SMPL-X của SOKE. Tập test, Body/Hand:

| Hệ thống | PHOENIX | CSL-Daily | How2Sign | Kiến trúc |
|---|---|---|---|---|
| **SEEL** | 4,45/6,19 | 5,48/7,36 | 5,62/8,88 | 3 luồng VQ huấn luyện chung với Qwen3-0.6B dạng masked |
| MaDiS | 4,97/6,59 | 5,99/7,96 | 6,59/9,45 | tokenizer SOKE cố định + Qwen3-0.6B dạng masked |
| SOKE | 6,04/7,72 | 7,38/9,68 | 7,75/10,08 | 3 luồng VQ + mBART tự hồi quy + từ điển |
| SRVQ | 5,33/6,92 | 6,79/8,54 | – | RVQ 6 tầng, tầng đầu gắn với gloss |
| SeRV | – | – | 6,44/9,16 | RVQ toàn thân, GPT phân tầng |

Không xếp chung được:
- **SignNMFlow** in 4,37/5,57; 5,73/7,43; 6,76/9,72 nhưng không nói lấy độ dài ở đâu.
- **HybridSign** (ACL 2026) sinh từng khung 2D bằng flow từ nhiễu trong mô hình tự hồi quy, chấm bằng thước đo khác trên tư thế 2D; không phải tinh chỉnh một bản vẽ có sẵn như ở đây.
- **SignSparK** chỉ-text dùng độ dài của clip test (đọc từ mã nguồn). Chế độ truy hồi 3,51/4,82 và 4,89/6,56 dùng danh tính người ký của clip test.
- **MV-Sign, M3T, BLANC, LaCRoS** chấm trên bộ tư thế khác. Riêng việc đổi tư thế đích đã làm cùng một mô hình tốt lên 36–42% [MV-Sign, Bảng 1].

### 2.2 Kỹ thuật nào giúp nhiều nhất

Chỉ so trong cùng một bài.

| Giảm DTW | Mức | Nguồn |
|---|---|---|
| Tách tokenizer theo bộ phận thay vì cả người | tay −34…−57%, thân −28…−41% (PA) | SOKE, Bảng 4 |
| Lấy tư thế thật của dấu đã đoán làm khung mốc | tay −32…−38%, thân −20…−22% | SignSparK, Bảng 3 (có thể nhờ biết người ký) |
| Huấn luyện tokenizer chung với bộ sinh | −18…−21% ở cả ba bộ | SEEL, Bảng 2, S2, S3 |
| Đoán tư thế sạch thay vì vận tốc | thân −11%, tay −9% | SignNMFlow, Bảng 5 |

| Tăng khả năng nhận ra dấu | Mức | Nguồn |
|---|---|---|
| Trải gloss theo thời gian + trộn cục bộ | WER 84,9 → 55,1 | SIGNER, Bảng 1 |
| Chọn 1 trong 10 mẫu bằng recogniser | +14,1 / +2,4 điểm nhận dạng | SignEcho, Bảng 12 (dấu rời) |
| Token gắn với từ, rồi tăng cỡ mô hình và dữ liệu | B4 CSL 2,84 → 7,00 → 13,5 | LaCRoS, Bảng 4, 5 |
| Guidance cho flow | B4 4,59 → 12,58 | SignFML, Bảng 3 (bộ chấm gần bão hoà) |
| Attention giữa thân, tay, mặt | WER 61,3 → 55,1 | SIGNER, Bảng 2 |

Hai danh sách gần như không trùng nhau: LaCRoS và SIGNTOK tăng mạnh khả năng đọc mà DTW chỉ đổi khoảng 3%.

### 2.3 Kế hoạch ký hiệu theo thời gian

- SIGNER so với SOKE, cùng bộ chấm: WER 55,1 so với 85,7 (CSL) và 67,2 so với 87,7 (PHOENIX); chuyển động thật 37,9 và 39,3 [SIGNER, Bảng 4, S1].
- **Lưu ý:** bài không nói WER tính theo gloss thật hay gloss đã đưa vào. Phép mô phỏng của chúng tôi cho thấy số 55,1 khớp với trường hợp chấm theo gloss đã đưa vào. So sánh trong cùng một hàng gloss (84,9 → 55,1) vẫn dùng được.
- Thời lượng chỉ cần gần đúng để giữ nội dung: lệch ngẫu nhiên tới 4 đơn vị làm WER 55,1 → 60,7. Thời lượng thật không làm WER tốt hơn nhưng giảm DTW tay 62% [SIGNER, Bảng 3b].
- **Rủi ro:** NAT-EA trải kế hoạch theo thời gian, có WER đứng thứ hai nhưng DTW thân gấp đôi SOKE [SIGNER, Bảng 4]. Kế hoạch khớp thời gian không tự bảo đảm DTW tốt.
- Hiện chưa bài nào ghép kế hoạch theo thời gian với một bộ sinh ngang mức SEEL.

### 2.4 Ghép dấu thật

- Ghép dấu thật giữ gần đủ từ đơn (B1 ngang chuyển động thật) nhưng DTW xấu gấp 2–5 lần [Sign Stitching, Bảng 2–4].
- Người Điếc chấm (0–100): chuyển động thật 76,6; ghép từ điển 22–30; hồi quy đầu-cuối 5 [Pose evaluation study, Bảng 5]. Ghép dấu hơn hồi quy chỉ-text, nhưng còn rất xa người thật.
- Dùng dấu thật làm gợi ý trong bộ sinh thì tốt hơn là xuất thẳng ra [SignRR, Bảng 5, 6; SignSparK, Bảng 3].

### 2.5 DTW đo gì và không đo gì

| Quan sát | Số liệu | Nguồn |
|---|---|---|
| Tư thế trung bình đứng yên | PA thân/tay 5,57/1,26 (PHOENIX), ngang hệ thống tốt nhất trong bảng; dịch ngược 0,00 | LaCRoS, Bảng 1 |
| Bỏ nửa sau mỗi clip | DTW 5,33 → 4,85; truy hồi 70,3 → 16,4 | SRVQ, Bảng 6 |
| Hai người ký cùng một câu | sai khớp tay 47,6 mm; hai câu khác nhau 69,0 mm; mô hình 57–58 mm | SIGNTOK, Bảng III |
| Bỏ hẳn tầng token mang nghĩa | DTW 5,80/1,72 → 5,99/1,76 | Uni-SLTP, Bảng 5 |
| Tương quan với người chấm trên hệ thống tổng hợp | DTW −0,14; B4 −0,38; độ giống theo recogniser 0,85 | BackTranslation2.0, Bảng 3 (ít hệ thống) |

Hệ quả cho dự án: DTW là mục tiêu phải đạt để so với SEEL, nhưng **không được dùng một mình để chọn mô hình**. Luôn báo kèm tỉ lệ dấu đọc được, biên độ, tốc độ và ảnh render.

## 3. Lập kế hoạch nội dung

- **Text → gloss tốt nhất hiện nay:** WER test 58,9 (PHOENIX) và 49,5 (CSL) với mBART đã công bố [SignSparK-Retrieval]. Mô hình ngôn ngữ lớn không hơn: WER 60,9 với 700 ví dụ [PGG-SLT, Bảng 6a].
- **PHOENIX có lẽ đã chạm trần:** hai bản ghi gloss của người cho cùng một câu lệch nhau WER 55% (47 câu, khoảng tin cậy 44–68, tự kiểm). **CSL-Daily thì chưa:** gloss gắn cố định với câu (99,8%), một phần ba số dấu bị thiếu có sẵn trong câu; thêm các từ đó nâng tỉ lệ đúng từ 70 lên 78% (tự kiểm).
- **Kế hoạch sai được bù ra sao:** huấn luyện bộ sinh trên kế hoạch *dự đoán* giảm lỗi 8–9% [End-to-End token TTS, Bảng 1]. Báo cho mô hình biết từ nào đáng ngờ gỡ khoảng 70% thiệt hại do 36% từ sai (WER 15,9 → 8,4, sạch 5,2) [Transcription-quality TTS, Bảng 4]. Truyền phân bố thay vì một chuỗi cứng: +0,4 đến +1,8 BLEU, bằng 0 khi chỉ có 47 nghìn câu [Tight cascade, Bảng 3–6]. Chưa bài sinh ký hiệu nào thử ba cách này.
- **How2Sign không có gloss.** Gán nghĩa theo từ trong câu tăng B4 từ 1,36 lên 2,93 (thật 11,8) [SIGNTOK, Bảng I]; thêm 1,55 triệu clip: 2,86 → 4,71 (thật 12,5) [LaCRoS, Bảng 5]. Gloss giả do LLM viết chỉ đổi DTW 1–2% [MV-Sign, Bảng 5]. Tự kiểm bộ gloss giả công khai: 87% là từ chép từ câu, chỉ 4,3% cặp từ đổi thứ tự. Tức là **kế hoạch thực tế cho How2Sign chính là các từ nội dung theo thứ tự tiếng Anh**.
- **Recogniser làm phần thưởng:** chọn mẫu theo recogniser có lợi thật, một recogniser độc lập xác nhận [SignEcho, Bảng 12]. Tối ưu gradient thẳng vào recogniser thì bị "lách": thử nội bộ, điểm của chính nó 31 → 99% nhưng bộ chấm độc lập chỉ 28,1 → 32,9%.

## 4. Biểu diễn chuyển động

### 4.1 Toạ độ

| Lựa chọn | Bằng chứng | Kết luận |
|---|---|---|
| Kiểu góc quay | FID: 6D 17,5; ma trận 17,8; axis-angle 18,3; Euler 19,2 [DirectMotion, Bảng 5]. Cùng chiều ở [Motion Representation Matters, Bảng 1] | dùng 6D thay cho axis-angle 133 chiều |
| Góc quay cục bộ hay toàn cục | FID bằng nhau; độ đa dạng 78% → 109% của thật; nhịp .58 → .69 (thật .70) [GlobalDiff, Bảng 2] | cho chuỗi vai → khuỷu → cổ tay, đoán góc theo hệ toàn cục để lỗi không cộng dồn |
| Thêm vị trí, vận tốc vào đầu ra | FID 19,5 → 23,9 [DirectMotion, Bảng 3] | chỉ sinh góc; dùng vị trí trong loss |
| Lòng bàn tay là một góc riêng | nhận dạng +6,6 / +0,7 điểm [SignEcho, Bảng 4, 11] | đáng thử cho lòng bàn tay |

### 4.2 Pose thô, latent liên tục hay token

- Cử chỉ có điều kiện khớp thời gian: latent liên tục FGD .317, tốt hơn mọi biến thể token (.457 trở lên) [GestureFAR, Bảng 2b]. Bàn tay: pose thô .276, VQ .872 [ContextHands, Bảng 1].
- Pose thô và latent liên tục gần hoà nếu dùng đúng mục tiêu: FID tốt nhất .087 và .082, khớp text như nhau [Less Noise, Bảng 7, 20]. Với pose thô, **đoán tư thế sạch** cho độ giật 83, đoán vận tốc 120 (thật 49) [Less Noise, Bảng 2]. Hai bài ký hiệu từng kết luận pose thô kém đều dùng mục tiêu vận tốc.

### 4.3 Luồng theo bộ phận và phối hợp

- Một luồng chung → ba luồng có trao đổi: FGD 13,2 → 5,24 [TalkFlow, Bảng 2]. Bỏ attention giữa các vùng: 4,09 → 8,23 [GestureLSM, Bảng 2a].
- Tách hẳn từng phần thì mất phối hợp [VAE design study]. Thay riêng ngón tay thật vào chuyển động sinh ra chỉ bù 2,2 trên 14,5 điểm WER [PIDiffSign, mục 4.6]. Thí nghiệm nội bộ cùng kết luận: các phần phải đúng *cùng lúc*.

### 4.4 Loss hình học

- Loss trên khớp sau forward kinematics có lợi ở mức vừa: FID .133 (không có), .106 (hệ số .25), .118 (hệ số 1) [Image-diffusion motion, Bảng S7].
- Khớp vị trí mà không khớp góc: sai hướng cổ tay 48° [MOTIF, Bảng 7]. Vì vậy cần loss góc 6D song song với loss khớp.

### 4.5 Co về trung bình

- Hồi quy có điều kiện khớp thời gian **vẫn** co: độ đa dạng còn 64% của thật [EMAGE, Bảng 6].
- Cách giảm co đã đo được: bộ giải mã sinh (thay cho hồi quy), góc quay toàn cục, luồng riêng có trao đổi, thêm điều kiện mức khung. Trong tiếng nói, thêm điều kiện mức khung giúp nhiều hơn mọi loss tốt hơn: +0,19 MOS so với +0,08…+0,14 [Over-smoothness in TTS, Bảng 2, 4].
- Cách làm co *thêm*: thêm loss hồi quy (đa dạng ngón tay 19,5 → 7,8) [Generative Hand Modeling, Bảng 9], mọi phương pháp reward [MotionRFT], chọn checkpoint theo lỗi khớp.
- Tiền lệ cho việc bù lại *sau* hồi quy, trong tiếng nói: đưa phương sai của cả câu trở lại mức người thật [Global variance], rồi bù theo từng dải tần số [Modulation spectrum]. Hai bài này chỉ đọc tóm tắt; bằng chứng cho ký hiệu là thí nghiệm của ta (`03_thi_nghiem.md`, mục 3.12).

## 5. Kiến trúc latent: AE, VAE, VQ, RVQ, FSQ, JEPA, MAE

| Loại | Cách làm | Giữ được gì | Tác dụng khi sinh |
|---|---|---|---|
| VQ theo bộ phận (SOKE) | 3 luồng, stride 4 | tái tạo rồi dịch ngược còn 3,6 trên 22,7 (CSL) | B4 2,48 [LaCRoS, Bảng 1, 3] |
| FSQ theo bộ phận (M3T) | lượng tử vô hướng, dùng gần hết bảng mã | ngón tay tốt hơn VQ (5,6 → 4,9 mm) | không hơn VQ: 2,41 [LaCRoS, Bảng 1] |
| RVQ nhiều tầng | tầng thô + tầng chi tiết | nhiều tầng tái tạo tốt hơn | nhiều tầng sinh **kém hơn**: 7,00 (2 tầng) → 5,53 (8 tầng) [LaCRoS, Bảng 4] |
| Tầng đầu gắn với từ / gloss | loss đối chiếu với embedding của từ | – | +0,6…+1,0 B4 [LaCRoS]; truy hồi +9…+17 điểm [SRVQ, Bảng 2] |
| AE liên tục theo bộ phận (V23) | 4 luồng × 32 chiều, stride 4 | bộ đọc gloss: 72,1 so với 72,2% | nội bộ: tốt nhất hoặc hoà nhất trong 5 loại |
| VAE (KL) | như AE + KL | gần như AE | nội bộ: kém nhất (tay 7,19 so với 6,84) |
| Masked AE + đầu từ (SIGNTOK) | che khung, đối chiếu từng từ | khớp như pose thô | B4 4,73 → 8,14 (CSL), 1,36 → 2,93 (How2Sign) [SIGNTOK, Bảng I] |
| JEPA | đoán đặc trưng của phần bị che | mất chi tiết riêng từng khớp: .690 so với .556 [MoRAE, Bảng 1] | cơ thể: FID tốt hơn, khớp text không đổi [MoRAE, Bảng 3]; ký hiệu, nội bộ: bằng AE |

- **Tái tạo tốt không có nghĩa là sinh tốt**, thấy ở cả ảnh, tiếng nói và chuyển động [RAE, Bảng 15a; Codec latents TTS, Bảng 4; MotionStreamer, Bảng 3].
- **Đặc tính latent chủ yếu đổi độ tự nhiên, ít đổi nội dung.** Ngoại lệ là gắn latent với từng từ.
- Thí nghiệm nội bộ (cùng bộ sinh, chỉ đổi latent, một seed): sai tay PHOENIX của JEPA 6,87; AE 6,84; VAE 7,19; VAE căn theo JEPA 6,95; VAE căn theo **mạng ngẫu nhiên** 6,93. Căn theo mạng ngẫu nhiên cũng giúp như căn theo JEPA, nên phần "ngữ nghĩa" của JEPA không đóng góp đo được. Năm latent này chưa được chấm bằng bộ đọc gloss.
- V23 đã dùng một latent tốt mà vẫn chỉ đúng khoảng 25% số dấu. Đổi latent không phải lối ra.

## 6. Flow matching

| Lựa chọn | Bằng chứng | Kết luận cho bài này |
|---|---|---|
| Đường đi | rectified flow với lấy mẫu logit-normal đứng đầu 61 công thức [SD3, Bảng 1]; trên SO(3) FID 19,5 → 17,5 [DirectMotion, Bảng 4] | đường thẳng; SO(3) để sau |
| Mục tiêu | token lớn: chỉ đoán mẫu sạch chạy được (10,1 so với 97–395); token nhỏ: đầu ra nào cũng được, **trọng số loss mới quan trọng** (5,76 → 3,55) [JiT, Bảng 2] | đoán tư thế sạch, loss theo trọng số vận tốc |
| Điểm xuất phát | MOS hồi quy 3,68; từ nhiễu 3,69; từ kết quả hồi quy 3,92 (24 giờ tiếng nói) [DiffSinger, Bảng 3]; người nghe chọn bản xuất phát nông [Shallow Flow Matching, Bảng 4]; hoà ở [CoMoSpeech, Bảng 2] | xuất phát từ kết quả hồi quy + nhiễu *nhỏ*, không cho flow biết câu (mục 6.2) |
| Ghép cặp nhiễu–dữ liệu | OT theo lô làm sinh có điều kiện kém đi: 10,0 → 15,6 [C2OT, Bảng 2] | ghép độc lập |
| Mức nhiễu khi train | cử chỉ: thiên về ít nhiễu, 5,22 → 4,45 [PASPA, Bảng 4]; ảnh và text-to-motion làm ngược lại [JiT; RawMo] | **chưa ngã ngũ**; khi xuất phát từ hồi quy thì vấn đề nhỏ đi |
| Guidance | điều kiện khớp từng khung: không đổi WER [Voicebox, mục 5.6]; mốc thưa: 6,85 → 1,82 [MegaTTS 3, Bảng 7] | bỏ điều kiện 10% khi train; hệ số 1–2, không áp ở bước đầu |
| Số bước | WER 2,4 / 2,2 / 2,1 ở 4 / 8 / 32 bước [Voicebox, Bảng 9]; ít bước cho lỗi thấp nhưng kém thật [PMRF, Bảng 2] | 4–10 bước; **luôn so DTW ở cùng số bước** |
| Học qua cả chuỗi lấy mẫu | loss nhận dạng: WER 5,67 → 1,79 khi vẫn giữ loss phân bố [DMOSpeech, Bảng 4]; dùng một mình thì bị lách [FewStepRL] | bước cuối cùng, không quá 5 bước, chấm bằng bộ đọc khác |
| Cỡ mạng | mô hình 9,2 triệu tham số thắng mô hình latent 596 triệu [DirectMotion]; bàn tay: 39 triệu tốt nhất, 261 triệu kém đi [HandX, Bảng 2] | 10–60 triệu tham số |
| Text đọc ngược chuyển động nhiễu | độ đúng trái/phải rơi còn 52% (ngẫu nhiên); chặn chiều này: 79% [RoKiFlow] | text chỉ được đọc, không cập nhật theo chuyển động |

### 6.1 Kỹ thuật mới có thể lắp vào (đọc thêm ngày 24/12/2026)

Câu hỏi: flow làm chuyển động sống động hơn nhưng kéo nội dung lệch đi. Kỹ thuật nào giữ được nội dung, hoặc cho cùng độ sống động với giá DTW rẻ hơn? Số thử nội bộ nằm trong [thí nghiệm](03_thi_nghiem.md), mục 3.10–3.14.

| Kỹ thuật | Bằng chứng trong bài | Nghĩa với ta | Thử nội bộ |
|---|---|---|---|
| **Vận chuyển từ kết quả trung bình** thay vì lấy mẫu | phục hồi ảnh mặt: tốt nhất cùng lúc ở FID và PSNR [PMRF, Bảng 1]; cùng kiến trúc thì thắng bản lấy mẫu ở mọi bài thử [PMRF, mục 5.2] | bản vẽ của ta là kết quả trung bình; thứ thiếu là biên độ và nét, không phải nội dung | **thắng rõ nhất**, dùng (mục 6.2) |
| **Autoguidance**: đẩy kết quả ra xa một bản *học dở* của chính mạng, cùng điều kiện | FID 2,56 → **1,34**; guidance thường (CFG) chỉ 2,23 [Autoguidance, Bảng 1] | không cần bỏ điều kiện lúc train; bản học dở có sẵn trong lúc huấn luyện | chỉ ngang một phép khuếch đại đơn giản, không dùng (`03`, 3.13) |
| **Chọn hệ số guidance theo phương sai**: kết quả phải có phương sai bằng dữ liệu | SD3.5: hệ số 4,14, còn hệ số tối ưu FID là 1,6 [VMG, mục 1] | cùng nguyên lý với phép vận chuyển: khớp lượng chuyển động của người thật, không chọn hệ số theo điểm | có sẵn (`03`, 3.10) |
| **Guidance theo điều kiện (CFG)** cho bộ vẽ: đẩy ra xa bản vẽ của một kế hoạch bất kỳ | – | mạng một bước cũng áp được, vì công thức tuyến tính theo đầu ra | không đáng: +0,8 điểm dấu, Body +0,13 (`03`, 3.13) |
| **Điểm xuất phát theo điều kiện**, N(μ(c), σ²(c)) | FID 2,93 → 2,45; bỏ phần ghìm phương sai thì hỏng hẳn [CSFM, Bảng 1]. Video: FVD 180 → 44,8; chỉ học μ được 83,8 [CNP-Flow, Bảng 1, 4*] | ta đã làm phần chính: μ(c) là bản vẽ, học riêng nên không sụp; σ đo theo kênh | có sẵn |
| **Tự giám sát trong flow** (Self-Flow, Semantic Self-Flow) | mục 6.3 | mục 6.3 | mục 6.3 |
| **Nhiễu có tương quan thời gian** (quá trình Gauss) | CRPS ,303 → ,288 (KDDCup), không đổi (Traffic) [TSFlow, Bảng 3*] | phần dư của ta tương quan mạnh theo thời gian | chưa chạy: điểm đầu của phép vận chuyển gần như không có nhiễu |
| **Contrastive Flow Matching**: đẩy dòng ra xa dòng của mẫu khác | FID 20,0 → 16,3 khi không có CFG [ΔFM, Bảng 1] | nghiệm của loss là $(E[v\mid c]-\lambda E[v])/(1-\lambda)$. Phần dư của ta có trung bình gần 0, nên nó chỉ nhân phần dư lên 5% | không cần thử |
| **Căn latent với text theo từng khung** | R@1 ,533 → ,544, nhưng FID ,051 → ,066 [MoLingo, Bảng 2] | kế hoạch dấu đã cho căn chỉnh rõ ràng theo khung; lợi ích nhỏ và cần nhãn khung | không |
| **Reward lúc lấy mẫu** | R@1 ,481 → ,567, FID ,473 → ,195 trên MLD [ReAlign, Bảng 1] | mạng chấm cùng họ và cùng dữ liệu với bộ đo; nội bộ từng thấy loss kiểu này bị lách | không, theo nguyên tắc |
| **Tối ưu theo sở thích** với điểm TMR++ | R@1 ,530 → ,536 [MotionFlux, Bảng 1] | lợi quá nhỏ | không |
| **Đoán thẳng chuyển động sạch trên pose thô**, không latent, không loss căn chỉnh | độ giật 577 → 40 so với đoán vận tốc [FlowMotion, Bảng 1; hai bản khác nhau cả cỡ lô] | đúng cách ta đang làm | có sẵn |

\* Lấy từ bản tóm tắt tự động của trang hoặc của kết quả tìm kiếm, chưa đối chiếu bản gốc.

- Kế hoạch đã khớp thời gian và bản vẽ đã mang nội dung. Vì vậy các kỹ thuật *căn chỉnh text–motion* nhắm vào chỗ ta không thiếu.
- Không bài nào đo nội dung theo thời gian cùng lúc với độ đa dạng. Thí nghiệm của ta lấp một phần khoảng trống này.

### 6.2 Lấy mẫu hay vận chuyển

Đây là điểm lý thuyết quyết định bộ tinh chỉnh.

- **Lấy mẫu đắt gấp đôi.** Rút một mẫu từ phân phối có điều kiện có sai số bình phương gấp hai lần sai số nhỏ nhất [PMRF, mục 2]. Flow, diffusion có điều kiện, mô hình token lấy mẫu đều ở đây.
- **Cách rẻ nhất để giống thật** là lấy kết quả trung bình rồi *vận chuyển tối ưu* phân phối của nó sang phân phối dữ liệu [PMRF, mục 3; Freirich, Định lý 1].
- **Mọi điểm giữa cũng tối ưu.** Với phép vận chuyển tối ưu, điểm nằm trên đoạn thẳng nối kết quả trung bình với bản đã vận chuyển là bản tốt nhất ở độ giống thật tương ứng [Freirich, Định lý 3]. Nhờ vậy chỉ cần một mạng và một con số để đi từ "gần tham chiếu nhất" đến "giống thật nhất".
- **Trường hợp Gauss có lời giải đóng:** nhân phần thiếu với một ma trận [Deep Optimal Transport]. Ảnh phóng to 4 lần: FID 2,54 → 1,39, PSNR 28,10 → 25,48. Phép khuếch đại 1–3 Hz mà ta từng dùng là bản một hệ số của nó.
- **Không phải tần số nào cũng đáng vận chuyển.** Trong phóng to ảnh, thay phần tần số thấp của bản "đẹp" bằng phần của bản tối ưu sai số thì PSNR tăng 24,58 → 25,68 dB, còn điểm tự nhiên gần như giữ nguyên (8,80 → 8,78) [Wavelet style transfer, Bảng 1]. Các bài sinh chuyển động có tách tần số thì tách bên trong mạng, để học tốt hơn, chứ không để chọn phần nào lấy từ hồi quy, phần nào lấy từ bộ sinh [Free-T2M*; FTMoMamba*; Frequency-aware T2M]. Ta áp ý của ngành ảnh cho phép vận chuyển: thử ở [thí nghiệm](03_thi_nghiem.md), 3.15.
- *Vì sao tách tần số lại hơn đoạn thẳng của Định lý 3:* định lý đo độ giống thật bằng khoảng cách Wasserstein-2, nơi mọi tần số nặng như nhau. Nếu tính phần còn thiếu theo *tốc độ* thì lời giải tối ưu không còn là một hằng số mà là một bộ lọc bỏ phần chậm, với một mốc tần số cố định (chứng minh ngắn và số đo: `03`, 3.15). Lập luận này do tôi tự suy ra, chưa thấy trong các bài đã đọc.
- **Trong chuyển động người, bài gần nhất vẫn lấy mẫu.** Một bộ dự đoán cho bản thô, rồi flow *sinh phần sai còn lại từ nhiễu*, có đọc bản thô và chuyển động đã quan sát [PrediFlow, mục III.B–D]. Trong phạm vi tìm được (tới 24/12/2026) chưa thấy bài chuyển động nào cho flow xuất phát từ chính bản thô và giấu điều kiện với nó.
- Các định lý nói về sai số bình phương và khoảng cách Wasserstein-2. DTW và FGD không phải hai đại lượng đó, nên kết luận phải được thử, không suy ra được.

### 6.3 Self-Flow và Semantic Self-Flow

Hai bài cùng nhìn ra một lỗi: khi cả mẫu có chung một mức nhiễu, mạng giải được bài toán bằng cách nhìn các vùng lân cận, nên học nghĩa kém và bỏ qua một phần điều kiện.

**Self-Flow** [Chefer và cộng sự, ICML 2026].
- *Cách làm.* Một phần token (ảnh 25%, tiếng 50%, video 10%) nhận mức nhiễu thứ hai. Tầng nông của mạng (30% chiều sâu) phải đoán tầng sâu (70%) của bản trung bình trọng số; bản này nhìn mọi token ở mức nhiễu thấp hơn.
- *Kết quả, không guidance.* ImageNet FID 8,3 → 5,70, ngang REPA dùng DINOv2 (5,89) [Bảng 1]. Text-to-image 4,08 → 3,61 [Bảng 2]. Video FVD 50,95 → 47,81, trong khi mượn mạng ngoài lại hại (V-JEPA2 53,55) [Bảng 3].
- *Cắt bỏ.* Bỏ loss đặc trưng kém hơn 4 điểm FID, bỏ mặt nạ kém hơn 1 điểm [Hình 11a].

**Semantic Self-Flow** [bản nộp ICLR 2027 số 38191, chưa phản biện].
- *Cách làm.* Mức nhiễu mạnh đặt đúng vào vùng mà chỉ điều kiện mới giúp được (vật thể được nhắc tới và vài vật gây nhiễu), vùng tham chiếu để sạch. Chỉ áp cho 8–25% số ảnh.
- *Kết quả.* Đúng cả hai quan hệ không gian: 3 → 37% (SiT-B/2) và 2 → 32% (XL/2), FID gần như không đổi [Bảng 1]. Text-to-image: 10,2 → 16,3% [Bảng 3].
- *Chỗ đặt nhiễu tự nó có tác dụng.* Trên MDT, không có phần tự giám sát, cùng cách đặt vẫn đưa 1,6 lên 27,2% [Bảng 14].
- *Giới hạn.* Áp cho mọi ảnh thì hỏng (,191 so với ,387) [Bảng 15]. Lợi thế ở bài đếm mất đi khi học lâu [Bảng 16]. Người chấm thấy ảnh của Self-Flow đẹp hơn, 46 so với 26%. Chỉ một seed.

**Các bài liên quan, có chỗ mâu thuẫn:**
- Chặn attention giữa các token khác mức nhiễu mà lợi ích vẫn còn (FID 25,19 so với 25,06). Tác giả kết luận Self-Flow chủ yếu là *tăng cường dữ liệu theo mức nhiễu*, không phải tự giám sát [From SRA to Self-Flow]. Bài này chỉ thử trên ImageNet, không chạy bản bỏ loss đặc trưng.
- Tự căn tầng nông với tầng sâu, không cần hai mức nhiễu, đã giúp chuyển động người: R@1 ,720 → ,745, FID ,521 → ,480 [LayerSync, Bảng 4; một lần chạy].
- Cho mỗi khung một mức nhiễu ngẫu nhiên làm *hỏng* sinh chuyển động nối tiếp: FID 3,88 so với ,057 của lịch tam giác [FloodDiffusion, Bảng 3*].
- Một mức nhiễu riêng cho thân, tay, vật có ích ở mức nhỏ: FID ,155 → ,148 [LIGHT*]. Đặt nhiễu theo vùng cần sửa giúp chỉnh sửa chuyển động: R@1 74,7 → 78,8 [TAME*].
- Không tìm thấy bài nào áp Self-Flow cho ngôn ngữ ký hiệu hay text-to-motion.

**Có hợp với ngôn ngữ ký hiệu không?** Lỗi mà hai bài mô tả chính là lỗi ta đo được: mô hình sinh thẳng từ text chỉ làm ra 18–26% số dấu, người thật 69%. Nhưng cách chữa phải đổi, vì chuyển động mượt hơn ảnh. Bảng dưới là phần chuyển động khôi phục được **chỉ nhờ làm mượt, không biết đang ký dấu gì** (`audit/noise_hides.py`; càng thấp thì mạng càng buộc phải nhìn kế hoạch):

| Cách đặt nhiễu | PHOENIX tay | PHOENIX ngón | CSL tay | CSL ngón |
|---|---:|---:|---:|---:|
| Cả clip cùng mức 0,4 | 84% | 79% | 87% | 84% |
| Self-Flow: một phần tư số khung ở 0,95, còn lại 0,2 | 75% | 56% | 84% | 73% |
| Một dấu ở 0,95, còn lại 0,2 | 67% | 48% | 70% | 60% |
| Bốn dấu liền nhau ở 0,95, còn lại 0,2 | 36% | 23% | 35% | 31% |
| Cả clip ở mức 0,8 | 31% | 22% | 35% | 31% |
| **Cả clip ở mức 0,95** | **3%** | **2%** | **3%** | **2%** |

![Phần chuyển động khôi phục được chỉ nhờ nội suy, theo cách đặt nhiễu](figures/nhieu_va_noi_suy.png)

- **Mặt nạ ngẫu nhiên gần như vô dụng**: khung bị che được đoán từ khung bên cạnh. Che nguyên một dấu vẫn để lộ một nửa tới hai phần ba, vì tay phải đi từ dấu trước sang dấu sau.
- **Che cả clip mạnh nhất.** Bộ vẽ hồi quy của ta là trường hợp giới hạn: nhiễu 100% ở mọi khung, mọi thứ phải lấy từ kế hoạch. Đó là lý do nó giữ được 43–44% số dấu trên PHOENIX, còn các bộ sinh lấy mẫu chỉ được 18–33%.
- Vì vậy với ta, chỗ còn có thể dùng của hai bài là *chất lượng chuyển động*, tức là phép vận chuyển. Hai chỗ khác được thử như phép kiểm chứng: flow sinh từ nhiễu và bộ lập kế hoạch.

**Kiểm chứng trên dữ liệu của ta** ([thí nghiệm](03_thi_nghiem.md), 3.14):

1. *Phép vận chuyển.* Cho một phần tư số khung một mức nhiễu thứ hai: Body 5,13 → 5,03, Hand 6,80 → 6,73, cùng biên độ, cùng nhịp. Thêm loss đặc trưng của Self-Flow: không đổi (5,03 / 6,72). Đặt nhiễu theo từng dấu như Semantic Self-Flow: chỉ còn 5,10 / 6,77. Kết quả này ủng hộ cách hiểu "tăng cường dữ liệu theo mức nhiễu".
2. *Flow sinh từ nhiễu, biết kế hoạch theo từng khung.* Self-Flow đủ và Semantic Self-Flow cho 17,0% và 18,9% số dấu; một mức nhiễu cho 19,6%. Không cách nào làm mạng nghe kế hoạch hơn, đúng như phép đo nội suy ở trên dự đoán. Cùng kế hoạch đó, bộ vẽ hồi quy cho 43%.
3. *Bộ lập kế hoạch của CSL*, viết từng dấu và luôn thấy các dấu đứng trước: che 30% số dấu đã viết khi học không đổi F1 của kế hoạch (67,3 và 67,3).

**Kết luận:** giữ mức nhiễu thứ hai trong phép vận chuyển, bỏ phần còn lại. Hai bài đúng trong bài toán của chúng (ảnh, video, câu lệnh dài, hàng triệu bước học). Ở đây chuyển động trơn làm mặt nạ lộ đáp án, và nút thắt là việc lấy mẫu, thứ mà cả hai bài không đụng tới. Loss đặc trưng còn cần một mạng thầy khi học, tốn thêm mà không đổi kết quả.

## 7. Bài học từ tổng hợp tiếng nói

Tiếng nói đã giải xong bài toán giống hệt về hình dạng: chuỗi đơn vị + thời lượng → tín hiệu liên tục, ít dữ liệu.

- Trải đều text lên trục thời gian, dù thô: WER 1,69; để attention tự tìm: 20,19 [ZipVoice, Bảng IV]. V23 đang ở trường hợp thứ hai: text thô, không khớp thời gian.
- Có căn chỉnh, 60 giờ dữ liệu cho WER 2,30, 60.000 giờ cho 2,05 [Voicebox, Bảng B3]. Không có căn chỉnh, 24 giờ dữ liệu bị học thuộc sau 200 nghìn bước [F5-TTS, Bảng 9].
- Nội dung do tầng token/kế hoạch quyết định: đổi tokenizer làm lỗi đi từ 1,68 đến 18,68, cùng bộ giải mã [CosyVoice 3, Bảng 12].
- Đưa thêm trạng thái ẩn của mô hình ngôn ngữ cho bộ giải mã: 1,261 → 1,008 [IndexTTS 2, Bảng 1]. Với chuyển động: chỉ kế hoạch R@1 .309, chỉ text .492, cả hai .528 [DC-Motion, Bảng V]. Vì vậy **bộ sinh nên nhận cả câu lẫn kế hoạch**.
- Giới hạn của phép so: tiếng nói theo đúng thứ tự của text, ký hiệu thì không; âm vị có khoảng 60 loại, gloss có hàng nghìn và phần lớn hiếm.

## 8. Từ tài liệu đến quyết định thiết kế

| Quyết định | Dựa trên | Mức tin cậy | Đã thử nội bộ? |
|---|---|---|---|
| Text → kế hoạch dấu có thời lượng → chuyển động | SIGNER, ZipVoice, Voicebox | cao | có, xem `03_thi_nghiem.md` |
| Bộ sinh nhận cả kế hoạch và câu | DC-Motion, IndexTTS 2 | trung bình | có |
| Kế hoạch ở dạng phân bố, huấn luyện trên kế hoạch dự đoán chéo | Tight cascade, End-to-End token TTS, Transcription-quality TTS | trung bình | có |
| Hồi quy trước, flow *vận chuyển* sau, không cho biết câu | PMRF, Freirich, Deep Optimal Transport, DiffSinger, Shallow Flow Matching | cao | có: cùng mạng và cùng dữ liệu, lấy mẫu mất nửa số dấu |
| Phần chậm hơn 1 Hz lấy từ bản vẽ, phần nhanh hơn lấy từ phép vận chuyển | Wavelet style transfer (ảnh) | trung bình | có: Body −0,16, Hand −0,13 ở cùng nhịp tay |
| Hai mức nhiễu trong một clip khi học flow (một nửa của Self-Flow) | Self-Flow, From SRA to Self-Flow | thấp trước khi thử | có: Body −0,10, Hand −0,06 ở cùng độ sống động; loss đặc trưng không thêm gì nên bỏ |
| Không dùng token, JEPA, KL | LaCRoS, Gesture-token probe, MoRAE, nội bộ | cao | có |
| 6D, góc toàn cục cho tay | GlobalDiff, DirectMotion | trung bình | chưa |
| Luồng riêng cho tay, có trao đổi | TalkFlow, GestureLSM, PIDiffSign | cao | một phần |
| Recogniser chỉ dùng để chọn mẫu, không dùng làm loss chính | SignEcho, nội bộ | cao | một phần |

## 9. Mâu thuẫn và giới hạn

- **Hệ thống không cần kế hoạch cũng tiến gần chuyển động thật:** LaCRoS-3B đạt 71% (PHOENIX) và 52% (CSL) của B4 thật, SIGNER 55% và 70%, nhưng khác bộ chấm và khác dữ liệu. Tài liệu chưa chứng minh là *bắt buộc* phải có kế hoạch.
- **Text từng ngang gloss** trong các mô hình yếu cũ [Progressive Transformers, Bảng 3; Mixed SIGNals, Bảng 3–5].
- **Token hay liên tục cho ký hiệu:** hệ thống được người ký chấm cao nhất (SEEL 7,2 trên 10, chuyển động thật 8,5) dùng token rời rạc. Chưa bài nào so hai loại trong cùng bộ sinh ở mức câu.
- **Lợi ích của xuất phát từ hồi quy** có một kết quả hoà (CoMoSpeech).
- Bằng chứng mạnh nhất về kế hoạch theo thời gian chỉ từ một bài (SIGNER), chưa có mã nguồn.
- Bằng chứng từ tiếng nói và cử chỉ có thể không chuyển sang ký hiệu; vì vậy mọi quyết định chính đều được thử lại trên dữ liệu của ta.
- Không bài nào ở đây chứng minh người Điếc hiểu câu ký hiệu sinh ra tốt hơn nhờ các kỹ thuật trên.

## 10. Tìm kiếm và chọn bài

- Nguồn: arXiv, ACL Anthology, CVF, ECVA, GitHub, Hugging Face, tìm trên web; lần cuối 24/12/2026. Từ khoá và kết quả từng lượt ghi ở cuối mỗi file trong `sources/`.
- Tiêu chí nhận: có bảng số đo được, có so sánh chỉ đổi một yếu tố, hoặc là hệ thống dùng đúng ba bộ dữ liệu của ta. Bài chỉ đọc tóm tắt không dùng để kết luận.
- Không truy cập được: PDF trên OpenReview và ACM (không cố vượt), phụ lục của SignSparK, mã nguồn của SEEL (404), SIGNER và SignNMFlow (chưa công bố).
- Tên bài trong danh mục được lấy trực tiếp từ bản đã tải về (`audit/refs.py`).

**Sử dụng AI:** việc tìm, đọc và tóm tắt do Claude Code (Claude Opus 5.6) thực hiện, gồm năm lượt đọc song song; chưa có người kiểm lại từng con số. Trước khi trích vào bài báo cần mở lại bảng gốc.

## 11. Danh mục tài liệu

<!-- refs:begin -->
- **BackTranslation2.0** — Linguistically Motivated Metric to Assess Sign Language Production. [arXiv 2606.28673](https://arxiv.org/abs/2606.28673)
- **BLANC** — Adaptive Temporal Scheduling for Sign Language Production. [arXiv 2610.24109](https://arxiv.org/abs/2610.24109)
- **C2OT** — The Curse of Conditions: Analyzing and Improving Optimal Transport for Conditional Flow-Based Generation. [arXiv 2503.10636](https://arxiv.org/abs/2503.10636)
- **Codec latents TTS** — Beyond Mel-Spectrograms: Continuous Codec Latents as Acoustic Targets for Alignment-Free Flow-Matching TTS. [arXiv 2612.12071](https://arxiv.org/abs/2612.12071)
- **CoMoSpeech** — One-Step Speech and Singing Voice Synthesis via Consistency Model. [arXiv 2305.06908](https://arxiv.org/abs/2305.06908)
- **ContextHands** — Completing Hand Motion with Learned Context and Joint-Specific Body Kinematics. [arXiv 2611.34027](https://arxiv.org/abs/2611.34027)
- **CosyVoice 3** — Towards In-the-wild Speech Generation via Scaling-up and Post-training. [arXiv 2505.17589](https://arxiv.org/abs/2505.17589)
- **DC-Motion** — Decoupling Structure and Details via Discrete-Continuous Tokens for Human Motion Generation. [arXiv 2606.14721](https://arxiv.org/abs/2606.14721)
- **DiffSinger** — Singing Voice Synthesis via Shallow Diffusion Mechanism. [arXiv 2105.02446](https://arxiv.org/abs/2105.02446)
- **DirectMotion** — DirectMotion, bản nộp ICLR 2027 (chưa phản biện; bản tải về trong `outputs/literature/B/local_38995_DirectMotion`).
- **DMOSpeech** — Direct Metric Optimization via Distilled Diffusion Model in Zero-Shot Speech Synthesis. [arXiv 2410.11097](https://arxiv.org/abs/2410.11097)
- **EMAGE** — Towards Unified Holistic Co-Speech Gesture Generation via Expressive Masked Audio Gesture Modeling. [arXiv 2401.00374](https://arxiv.org/abs/2401.00374)
- **End-to-End token TTS** — End-to-End Training for Discrete Token LLM based TTS System. [arXiv 2606.09234](https://arxiv.org/abs/2606.09234)
- **F5-TTS** — A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching. [arXiv 2410.06885](https://arxiv.org/abs/2410.06885)
- **FewStepRL** — Fine-tuning Few-step Diffusion Models with Reinforcement Learning. [arXiv 2611.08240](https://arxiv.org/abs/2611.08240)
- **Generative Hand Modeling** — Generative Hand Modeling, bản nộp ICLR (chưa phản biện; bản tải về trong `outputs/literature/B/local_31106_GHM`).
- **Gesture-token probe** — Do Motion Tokenizers for Co-Speech Gesture Generation Encode Gesture Semantics?. [arXiv 2610.03765](https://arxiv.org/abs/2610.03765)
- **GestureFAR** — Streaming Co-Speech Gesture Generation with Flow Autoregression. [arXiv 2609.21576](https://arxiv.org/abs/2609.21576)
- **GestureLSM** — Latent Shortcut based Co-Speech Gesture Generation with Spatial-Temporal Modeling. [arXiv 2501.18898](https://arxiv.org/abs/2501.18898)
- **GlobalDiff** — Mitigating Error Accumulation in Co-Speech Motion Generation via Global Rotation Diffusion and Multi-Level Constraints. [arXiv 2511.10076](https://arxiv.org/abs/2511.10076)
- **Grad-TTS** — A Diffusion Probabilistic Model for Text-to-Speech. [arXiv 2105.06337](https://arxiv.org/abs/2105.06337)
- **HandX** — Scaling Bimanual Motion and Interaction Generation. [arXiv 2603.28766](https://arxiv.org/abs/2603.28766)
- **Image-diffusion motion** — Image Diffusion Models Are Good 3D Human Motion Generators. [arXiv 2610.14254](https://arxiv.org/abs/2610.14254)
- **IndexTTS 2** — IndexTTS2: A Breakthrough in Emotionally Expressive and Duration-Controlled Auto-Regressive Zero-Shot Text-to-Speech. [arXiv 2506.21619](https://arxiv.org/abs/2506.21619)
- **JiT** — Back to Basics: Let Denoising Generative Models Denoise. [arXiv 2511.13720](https://arxiv.org/abs/2511.13720)
- **LaCRoS** — What's in a Sign Token? Designing Motion Tokens for Multilingual Sign Language Generation. [arXiv 2612.15280](https://arxiv.org/abs/2612.15280)
- **Less Noise** — Less Noise, More Motion: Revisiting Human Motion Diffusion. [arXiv 2611.38246](https://arxiv.org/abs/2611.38246)
- **M3T** — Discrete Multi-Modal Motion Tokens for Sign Language Production. [arXiv 2603.23617](https://arxiv.org/abs/2603.23617)
- **MaDiS** — Taming Masked Diffusion Language Models for Sign Language Generation. [arXiv 2601.19577](https://arxiv.org/abs/2601.19577)
- **MegaTTS 3** — Sparse Alignment Enhanced Latent Diffusion Transformer for Zero-Shot Speech Synthesis. [arXiv 2502.18924](https://arxiv.org/abs/2502.18924)
- **Mixed SIGNals** — Sign Language Production via a Mixture of Motion Primitives. [arXiv 2107.11317](https://arxiv.org/abs/2107.11317)
- **MoRAE** — Flow-Friendly Self-Supervised Latents for Text-to-Motion Generation. [arXiv 2607.29180](https://arxiv.org/abs/2607.29180)
- **MOTIF** — A Language-Annotated Motion Capture Dataset with Integrated Fingers. [arXiv 2612.28923](https://arxiv.org/abs/2612.28923)
- **Motion Representation Matters** — Back to Basics: Motion Representation Matters for Human Motion Generation Using Diffusion Model. [arXiv 2512.04499](https://arxiv.org/abs/2512.04499)
- **MotionRFT** — Unified Reinforcement Fine-Tuning for Text-to-Motion Generation. [arXiv 2603.27185](https://arxiv.org/abs/2603.27185)
- **MotionStreamer** — Streaming Motion Generation via Diffusion-based Autoregressive Model in Causal Latent Space. [arXiv 2503.15451](https://arxiv.org/abs/2503.15451)
- **MV-Sign** — Multi-View 3D Motion Integration and Enhanced Text-to-Motion Conditioning for Sign Language Production. [arXiv 2611.07811](https://arxiv.org/abs/2611.07811)
- **Over-smoothness in TTS** — Revisiting Over-Smoothness in Text to Speech. [arXiv 2202.13066](https://arxiv.org/abs/2202.13066)
- **PASPA** — Past as State, Present as Attention: Persistent-State Blockwise Flow Matching for Long-Horizon Co-Speech Motion Generation. [arXiv 2610.32373](https://arxiv.org/abs/2610.32373)
- **PGG-SLT** — Bridging Sign and Spoken Languages: Pseudo Gloss Generation for Sign Language Translation. [arXiv 2505.15438](https://arxiv.org/abs/2505.15438)
- **PIDiffSign** — Diffusion-Based Kinematics and Dynamics Model for 3D Sign Language Production. [arXiv 2607.14836](https://arxiv.org/abs/2607.14836)
- **PMRF** — Posterior-Mean Rectified Flow: Towards Minimum MSE Photo-Realistic Image Restoration. [arXiv 2410.00418](https://arxiv.org/abs/2410.00418)
- **Pose evaluation study** — Meaningful Pose-Based Sign Language Evaluation. [arXiv 2510.07453](https://arxiv.org/abs/2510.07453)
- **PrediFlow** — A Flow-Based Prediction-Refinement Framework for Real-Time Human Motion Prediction in Human-Robot Collaboration. [arXiv 2512.13903](https://arxiv.org/abs/2512.13903)
- **PriorGrad** — Improving Conditional Denoising Diffusion Models with Data-Dependent Adaptive Prior. [arXiv 2106.06406](https://arxiv.org/abs/2106.06406)
- **Progressive Transformers** — Progressive Transformers for End-to-End Sign Language Production. [arXiv 2004.14874](https://arxiv.org/abs/2004.14874)
- **RAE** — Diffusion Transformers with Representation Autoencoders. [arXiv 2510.11690](https://arxiv.org/abs/2510.11690)
- **RawMo** — Back to Raw Motion: Latent-Free Diffusion Transformers for Text-to-Motion and Exact Conditional Generation. [arXiv 2611.32793](https://arxiv.org/abs/2611.32793)
- **Rectified Flow** — Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. [arXiv 2209.03003](https://arxiv.org/abs/2209.03003)
- **RoKiFlow** — What Rectified Flow Transformers Miss in Text-to-Motion. [arXiv 2609.30761](https://arxiv.org/abs/2609.30761)
- **SD3** — Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. [arXiv 2403.03206](https://arxiv.org/abs/2403.03206)
- **SEEL** — Towards End-to-End 3D Sign Generation with Language Models. [arXiv 2611.33588](https://arxiv.org/abs/2611.33588)
- **SeRV** — Semantic-Aligned Residual Vector Quantization for American Sign Language Generation. [arXiv 2609.05742](https://arxiv.org/abs/2609.05742)
- **Shallow Flow Matching** — Shallow Flow Matching for Coarse-to-Fine Text-to-Speech Synthesis. [arXiv 2505.12226](https://arxiv.org/abs/2505.12226)
- **Sign Stitching** — A Novel Approach to Sign Language Production. [arXiv 2405.07663](https://arxiv.org/abs/2405.07663)
- **SignEcho** — Asymmetric Unification and Self-Verification for Isolated Sign Language Recognition and Generation. [arXiv 2612.20616](https://arxiv.org/abs/2612.20616)
- **SIGNER** — Temporally Grounded Sign Language Generation via Time-Resolved Conditioning. [arXiv 2506.07460](https://arxiv.org/abs/2506.07460)
- **SignFML** — Gloss-Free Sign Language Production via Multi-Scale Latent Flow Matching. [arXiv 2612.11238](https://arxiv.org/abs/2612.11238)
- **SignNMFlow** — Naturalness-guided Manifold Flow Matching for Sign Language Production. [arXiv 2609.33339](https://arxiv.org/abs/2609.33339)
- **SignRR** — Retrieve and Refine Real Motion for Sign Language Production. [arXiv 2608.28568](https://arxiv.org/abs/2608.28568)
- **SignSparK** — Efficient Multilingual Sign Language Production via Sparse Keyframe Learning. [arXiv 2603.10446](https://arxiv.org/abs/2603.10446)
- **SignSparK-Retrieval** — Kho mã nguồn và mô hình text → gloss đã công bố. [liên kết](https://github.com/JianHe0628/SignSparK_Retrieval)
- **SIGNTOK** — A Text-Aligned Continuous Pose Tokenizer for Sign Language Generation. [arXiv 2611.23944](https://arxiv.org/abs/2611.23944)
- **SOKE** — Signs as Tokens: A Retrieval-Enhanced Multilingual Sign Language Generator. [arXiv 2411.17799](https://arxiv.org/abs/2411.17799)
- **SRVQ** — Semantic Residual Vector Quantization for Sign Language Generation. [arXiv 2611.06781](https://arxiv.org/abs/2611.06781)
- **TalkFlow** — Structured Latent Flow Matching for Speech Driven Holistic Motion Generation. [arXiv 2610.40972](https://arxiv.org/abs/2610.40972)
- **Tight cascade** — Tight Integrated End-to-End Training for Cascaded Speech Translation. [arXiv 2011.12167](https://arxiv.org/abs/2011.12167)
- **Transcription-quality TTS** — Feng, Yasuda, Toda. CTC-score-based transcription quality annotation, APSIPA Transactions 15(1):532–555, 2026. [liên kết](https://www.emerald.com/atsip/article/15/1/532/1394972/)
- **Uni-SLTP** — Bridging the Gap Between Semantics and Reconstruction:Unifying Sign Language Translation and Production. [arXiv 2608.09045](https://arxiv.org/abs/2608.09045)
- **VAE design study** — The Impact of VAE Design on Latent Pose Representations for Diffusion-based Sign Language Production. [arXiv 2606.22959](https://arxiv.org/abs/2606.22959)
- **Voicebox** — Text-Guided Multilingual Universal Speech Generation at Scale. [arXiv 2306.15687](https://arxiv.org/abs/2306.15687)
- **ZipVoice** — Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching. [arXiv 2506.13053](https://arxiv.org/abs/2506.13053)
<!-- refs:end -->

**Đọc thêm ngày 24/12/2026** (flow matching, guidance, căn chỉnh; đọc bản HTML trên arXiv, phần cuối vài bài chỉ đọc qua tóm tắt tự động):

- **Autoguidance** — Guiding a Diffusion Model with a Bad Version of Itself. [arXiv 2406.02507](https://arxiv.org/abs/2406.02507)
- **CNP-Flow** — Learning Conditional Source Distribution via Flow Reversal for Temporal Flow Matching. [arXiv 2610.05349](https://arxiv.org/abs/2610.05349)
- **CSFM** — Better Source, Better Flow: Learning Condition-Dependent Source Distribution for Flow Matching. [arXiv 2602.05951](https://arxiv.org/abs/2602.05951)
- **Deep Optimal Transport** — A Practical Algorithm for Photo-realistic Image Restoration. [arXiv 2306.02342](https://arxiv.org/abs/2306.02342)
- **FloodDiffusion** — Tailored Diffusion Forcing for Streaming Motion Generation. [arXiv 2512.03520](https://arxiv.org/abs/2512.03520)
- **FlowMotion** — Target-Predictive Flow Matching for Realistic Text-Driven Human Motion Generation. [arXiv 2504.01338](https://arxiv.org/abs/2504.01338)
- **Freirich** — Freirich, Michaeli, Meir. A Theory of the Distortion-Perception Tradeoff in Wasserstein Space. [arXiv 2107.02555](https://arxiv.org/abs/2107.02555)
- **From SRA to Self-Flow** — Data Augmentation or Self-Supervision? [arXiv 2607.02508](https://arxiv.org/abs/2607.02508)
- **LayerSync** — Self-aligning Intermediate Layers. [arXiv 2510.12581](https://arxiv.org/abs/2510.12581)
- **LIGHT** — Unleashing Guidance Without Classifiers for Human-Object Interaction Animation. [arXiv 2603.25734](https://arxiv.org/abs/2603.25734)
- **MoLingo** — Motion–Language Alignment for Text-to-Human Motion Generation. [arXiv 2512.13840](https://arxiv.org/abs/2512.13840)
- **MotionFlux** — Efficient Text-Guided Motion Generation through Rectified Flow Matching and Preference Alignment. [arXiv 2508.19527](https://arxiv.org/abs/2508.19527)
- **ReAlign** — Text-to-Motion Generation via Step-Aware Reward-Guided Alignment. [arXiv 2511.19217](https://arxiv.org/abs/2511.19217)
- **Self-Flow** — Chefer và cộng sự. Self-Supervised Flow Matching for Scalable Multi-Modal Synthesis, ICML 2026 (PMLR 306). [arXiv 2603.06507](https://arxiv.org/abs/2603.06507), bản PDF trong `sources/`
- **Semantic Self-Flow** — Semantic Self-Flow, bản nộp ICLR 2027 số 38191 (ẩn danh, chưa phản biện), bản PDF trong `sources/`
- **TAME** — Topology-Aware Text-Driven Motion Editing across Heterogeneous Humanoid Skeletons. [arXiv 2610.04529](https://arxiv.org/abs/2610.04529)
- **TSFlow** — Flow Matching with Gaussian Process Priors for Probabilistic Time Series Forecasting. [arXiv 2410.03024](https://arxiv.org/abs/2410.03024)
- **Frequency-aware T2M** — Frequency-Aware Text-to-Motion Generation. [arXiv 2611.35805](https://arxiv.org/abs/2611.35805)
- **Wavelet style transfer** — Deng, Yang, Xu, Dragotti. Wavelet Domain Style Transfer for an Effective Perception-distortion Tradeoff in Single Image Super-Resolution, ICCV 2019. [arXiv 1910.04074](https://arxiv.org/abs/1910.04074)
- **VMG** — Guidance as Variance Matching. [arXiv 2611.34801](https://arxiv.org/abs/2611.34801)
- **ΔFM** — Contrastive Flow Matching. [arXiv 2506.05350](https://arxiv.org/abs/2506.05350)
- Cũng đã đọc, không dẫn tới quyết định nào: PMC-CFG ([2609.24287](https://arxiv.org/abs/2609.24287)), CFG-MP ([2601.21892](https://arxiv.org/abs/2601.21892)), MolGuidance ([2512.12198](https://arxiv.org/abs/2512.12198)), RECON ([2610.20608](https://arxiv.org/abs/2610.20608)), MotionSpaceFlow ([2609.34190](https://arxiv.org/abs/2609.34190)), FlowCoMotion ([2604.11083](https://arxiv.org/abs/2604.11083)), Perceptual Flow Matching ([2607.03524](https://arxiv.org/abs/2607.03524)), UA-Flow ([2602.10326](https://arxiv.org/abs/2602.10326)).

Chỉ đọc tóm tắt, nêu như tiền lệ:

- **Free-T2M** — Frequency Enhanced Text-to-Motion Diffusion Model. [arXiv 2501.18232](https://arxiv.org/abs/2501.18232)
- **FTMoMamba** — Motion Generation with Frequency and Text State Space Models. [arXiv 2411.17532](https://arxiv.org/abs/2411.17532)
- **Global variance** — Toda, Tokuda. A Speech Parameter Generation Algorithm Considering Global Variance for HMM-Based Speech Synthesis, IEICE Transactions on Information and Systems E90-D(5):816–824, 2007. [liên kết](https://globals.ieice.org/en_transactions/information/10.1093/ietisy/e90-d.5.816/_p)
- **Modulation spectrum** — Takamichi, Toda, Neubig, Sakti, Nakamura. A Postfilter to Modify the Modulation Spectrum in HMM-Based Speech Synthesis, ICASSP 2014, 290–294. [liên kết](https://researchr.org/publication/TakamichiTNSN14)
