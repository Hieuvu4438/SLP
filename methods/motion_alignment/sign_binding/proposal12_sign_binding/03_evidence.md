# 3. Có tín hiệu nào lặp lại giữa hai bản ký, và gradient nào giữ được nó?

**Câu hỏi.** Cùng câu, khác bản ghi. Khi vị trí và hướng tay thay đổi, hình ngón đi cùng có lặp lại một cách đặc thù cho câu đó hay chỉ là một tập hình tay thường gặp? Nếu có, một bước học từ bản A có cải thiện khớp với bản B giữ kín trong bước đó không?

## Phép đo dùng được với hai câu dài khác nhau

Lấy 48 chỉ số đều, làm tròn riêng trên từng clip. Ở frame t, A gồm vị trí hai wrist tương đối cổ chia 0,14 m và hai pháp tuyến bàn tay chia 0,85, ghép rồi chia √2. B gồm 30 khoảng cách nội tại hai bàn tay chia 0,025 m × √30 ở mẫu số. Hand points có thứ tự wrist, thumb, index, middle, ring, little theo [regressor](../../../../src/slp/evaluation/smplx_fk.py). Đặt φ, ψ là ánh xạ của hai kernel Gaussian băng thông 1 trên các vector đã scale.

$$
C_X=\frac1n\sum_t(\phi(A_t)-\bar\phi_X)\otimes(\psi(B_t)-\bar\psi_X).
$$

So bản X và Y bằng tích vô hướng Hilbert–Schmidt của hai toán tử. Với $K_{ij}=\exp(-\|A_i^X-A_j^Y\|^2/2)$ và L tương tự trên B, $H_n=I-11^T/n$,

$$
S(X,Y)=1000\langle C_X,C_Y\rangle
=\frac{1000}{nm}\langle H_nKH_m,H_nLH_m\rangle_F .
$$

Dạng ma trận tính trực tiếp, không cần ước lượng mật độ. Tích tensor đã tâm hóa là chênh giữa kỳ vọng cặp cùng frame và kỳ vọng khi hai thành phần chọn độc lập trong cùng clip. Nếu tráo ngẫu nhiên B, giữ A cố định, kỳ vọng C sau tráo bằng 0 trong khi hai tập giá trị riêng lẻ giữ nguyên. **S có thể âm, phụ thuộc biên độ, không phải % và không có trần bằng 1**. S(X,X) là dạng HSIC thực nghiệm có hệ số scale. Phép đo không xác định thứ tự. Đảo toàn bộ frame cùng lúc vẫn cho cùng C. Kế thừa [HSIC](https://papers.nips.cc/paper_files/paper/2007/hash/d5cfead94f5350c12c322b5b664544c1-Abstract.html) và [kernel mean embeddings](https://www.jmlr.org/papers/v13/gretton12a.html). Không dùng kiểm định độc lập i.i.d. trên frame.

## Mẫu đối chứng

- CSL-Daily dùng [make_pairs và matches](../../../../configs/experiments/morae_slp/probe_shared_clock.py). Cùng text chuẩn hóa và gloss, khác mã người ký, khóa câu không có trong train. 280 câu, 560 cặp có hướng. Ghép âm bằng câu khác của chính người cho mẫu, gần độ dài clip và gloss. Gloss chỉ dùng dựng cohort chẩn đoán.
- How2Sign dùng [held_out_recordings](../../../../configs/experiments/morae_slp/probe_how2sign_clock.py). Cùng ID đoạn và transcript chuẩn hóa ≥5 từ, khác bản ghi frontal, đoạn 0–30 s, loại nguồn train. 382 cặp, 16 video nguồn. Âm chọn trong cùng recording, khác khóa, gần số frame đã crop rồi gần số từ. Không kết luận danh tính signer hay cùng lựa chọn từ vựng ASL. PHOENIX không đủ cặp tương đương để ngoại suy.
- So GT_i với GT_j hoặc với prediction của j. Đổi j thành donor âm để lấy chênh S. Cùng text có thể sinh các draw khác do seed gắn ID clip. Các nhãn / nguồn chỉ dùng nhóm, không cung cấp motion cho generator. Bootstrap 4.000 lần theo câu CSL hoặc video nguồn How2Sign, hai hướng nằm cùng cụm, trung bình theo cặp. Còn phụ thuộc do dùng lại signer và decoy, CI mang tính thăm dò. Mọi so sánh được thiết kế trong vòng nghiên cứu này, không phải thử nghiệm xác nhận đăng ký trước.

| Cặp | CSL S dương | Δ dương − âm [CI 95%] | How2Sign S dương | Δ dương − âm [CI 95%] |
|---|---:|---:|---:|---:|
| Tham chiếu với tham chiếu | 14,096 | **12,144 [11,325, 13,041]** | 2,050 | **0,961 [0,666, 1,281]** |
| A4 | 8,455 | 6,193 [5,490, 6,934] | 0,955 | −0,051 [−0,263, 0,147] |
| Planner 5 | 5,640 | 4,131 [3,572, 4,712] | 0,616 | −0,003 [−0,117, 0,119] |
| BiDiFlow | 9,222 | 6,062 [5,333, 6,804] | −0,111 | **0,016 [−0,017, 0,050]** |
| BiDiFlow giữ ngón | 0,039 | 0,011 [−0,002, 0,023] | 0,001 | 0,0004 [−0,0013, 0,0019] |
| GT trễ ngón phải | 10,525 | 8,876 [8,164, 9,633] | 1,500 | 0,792 [0,540, 1,073] |

Vậy ở How2Sign, ngay cả khi điểm official khá cao, chưa thấy bằng chứng mô hình phân biệt đúng câu **ở quan hệ đang đo**. Không suy ra model bỏ qua toàn bộ text. Trong CSL, Planner cải thiện DTW nhưng giảm tương đồng liên kết so với A4. Cần theo dõi cả hai.

### Phản biện 1 — Phép đo chỉ bắt vector mặc định hoặc mức hoạt động?

[stress.py](stress.py) và [kết quả](stress.json) kiểm tra real–real. Khi chỉ dùng tay phải, Δ là 11,491 và 1,289. Bỏ mọi frame mà một tay có raw pose bằng 0, giữ ba clip mỗi phép so sánh nếu từng clip còn ≥16 frame, Δ là 10,963 [10,120, 11,859] với 506 cặp CSL và 0,945 [0,636, 1,272] với 378 cặp ASL. Đổi đồng thời bandwidth thành 0,7 và 1,4, Δ CSL là 9,793 và 8,699, ASL là 0,760 và 0,686. Dấu hiệu không phụ thuộc duy nhất vào fallback.

Tỉ lệ S dương > âm là 98,75% CSL và 63,87% ASL. Dùng riêng mean K được 86,6 / 55,8%, mean L 85,9 / 56,5%, mean K·L chưa tâm hóa 96,4 / 57,1%. Xoay B của donor đi 16/48 vị trí, giữ nguyên multiset từng nhóm, làm S dương giảm 18,24 và 2,49. Đây là so sánh điểm, chưa chứng minh vượt classifier tốt nhất từ marginals. Phải thử negative khớp cả activity, tốc độ, vị trí và các marginal kernel, tránh chỉ phân biệt hai chủ đề xa nhau.

### Phản biện 2 — Một phép đo tốt có tạo hướng học tốt?

**Thí nghiệm oracle, không phải inference.** Đóng băng dự đoán BiDiFlow ở 48 mẫu. Gradient nhìn một bản fitted i, chấm với bản j của cùng câu. Qua FK khả vi, chỉ đổi kênh 30–119, một bước RMS 0,06 đơn vị chuẩn hóa trên 90 kênh ngón. D là tổng DTW của hai bàn tay lấy trung bình, tính trên 48 mẫu, đường đi riêng, backward cố định đường tối ưu. D không cùng thang với bảng full length. S là điểm ở trên. Dựa trên [transfer.py](transfer.py) và [transfer.json](transfer.json).

| Gradient từ i, CSL | D trên j ↓ | S trên j ↑ |
|---|---:|---:|
| Không sửa | 2,96306 | 9,222 |
| DTW tay | **2,93679** | 9,261 |
| MMD K + L | 2,96866 | 9,434 |
| MMD K·L | 2,96965 | 9,526 |
| Khoảng cách bình phương giữa C | 2,96334 | **8,799** |
| Như trên với donor xoay ngón | 2,96628 | 7,274 |

**Bác bỏ phương án đầu.** Tối thiểu hóa $\|C_X-C_i\|^2$ làm S với j giảm 0,423 [0,276, 0,571]. Nó chứa hạng co $\|C_X\|^2$. Không thể khẳng định riêng hạng đó là nguyên nhân nếu chưa có đối chứng. Bước tiếp thay bằng tích vô hướng và chặn độ lớn gradient.

### Phản biện 3 — Lấy thêm tín hiệu liên kết có buộc hy sinh hình học?

Phiên bản sau xem kết quả trên, do đó có tính hậu nghiệm. Đặt d = gradient D với donor i và b = gradient −S với i trong tọa độ ngón. Bỏ thành phần b song song d. Cộng phần vuông góc đã chuẩn hóa với hệ số 0,5 vào d đã chuẩn hóa rồi chuẩn hóa lại cùng RMS cho mọi phương án. [Code](transfer2.py) · [CSL](v2_csl.json) · [How2Sign](v2_how2sign.json).

| Hướng cập nhật | CSL D ↓ | CSL S ↑ | ASL D ↓ | ASL S ↑ |
|---|---:|---:|---:|---:|
| Không sửa | 2,96306 | 9,222 | 3,10796 | −0,113 |
| Chỉ DTW | **2,93679** | 9,261 | **3,10118** | −0,109 |
| Chỉ −S | 2,96360 | 11,236 | 3,10992 | 0,025 |
| DTW + MMD joint vuông góc | 2,94132 | 9,436 | 3,10663 | −0,109 |
| DTW + hướng từ donor lệch pha | 2,94007 | 8,810 | 3,10244 | −0,128 |
| **DTW + −S vuông góc** | **2,93904** | **10,255** | **3,10222** | **−0,048** |

So với **không sửa**, dòng cuối giảm D 0,0240 [0,0222, 0,0261] và 0,00575 [0,00433, 0,00749]. So với **chỉ DTW**, D xấu hơn 0,00226 [0,00193, 0,00258] và 0,00104 [0,00077, 0,00131]. Đổi lại S tăng 0,995 [0,925, 1,066] và 0,0616 [0,0321, 0,0912]. ASL vẫn thấp hơn mốc 0. So với donor xoay ngón có cùng marginals, S tăng 1,446 và 0,080. Chọn phiên bản này cho nghiên cứu vì có đối chứng về hướng gradient, chưa có bằng chứng vượt DTW trên D.

**Giới hạn.** Cùng họ kernel xuất hiện ở training probe và scoring. Cặp khác bản ghi giảm việc copy literal, chưa chứng minh hiểu ký hiệu. Tác động xảy ra trong pose space. Qua decoder và optimizer, update trọng số có thể khác dấu. Các thử nghiệm chưa đánh giá cải thiện thân, tốc độ hội tụ, thứ tự dấu hay người ký hiểu câu. Không dùng phép sửa oracle khi generate.

### Phản biện 4 — Dùng đại lượng không xuất hiện trực tiếp trong S

Bổ sung hậu nghiệm, giữ nguyên các hướng và bước. Đo góc giữa đoạn MCP→PIP và PIP→DIP của bốn ngón trừ ngón cái ở cả hai tay. Đối với mỗi mốc của bản chấm j, chọn frame của **dự đoán trước cập nhật** gần nhất theo A trong ±6/48 mốc. Khóa chỉ số đó cho mọi arm. Đo MAE góc gập PIP theo độ trên j. Điểm không dùng tip distance của H trong công thức nhưng vẫn dựa cùng FK, cùng căn chỉnh W/O, chưa độc lập hoàn toàn.

| Corpus | Gốc | DTW | DTW + donor xoay | DTW + −S vuông góc | Δ so với gốc [CI] |
|---|---:|---:|---:|---:|---:|
| CSL | 18,157° | 18,211° | 18,275° | 18,138° | −0,019 [−0,057, 0,017] |
| How2Sign | 27,174° | 27,303° | 27,328° | 27,246° | +0,071 [0,0003, 0,140] |

So với DTW, chênh là −0,073° và −0,058°. So với gốc, chưa có bằng chứng lợi ích ở CSL và ước lượng xấu đi nhẹ ở ASL. Căn tuyến tính theo tiến độ cũng không làm ứng viên tốt hơn gốc. Hiệu ứng rất nhỏ, CI thăm dò chưa hiệu chỉnh đa kiểm định. **Rút phát biểu “đã cải thiện giải phẫu ngón”.** Chỉ giữ giả thuyết hướng này giúp chống mất liên kết khi học hình học. Nếu không tái hiện trên tiêu chí ngoài kernel sau train, nên giữ kết quả âm thay vì tăng λ để đẩy S.
