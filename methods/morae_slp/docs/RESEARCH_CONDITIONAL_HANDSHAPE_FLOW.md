# Điều kiện văn bản cho hình ngón và hướng bàn tay

Mục tiêu là sinh ký hiệu từ văn bản có thể so với SignNMFlow trên PHOENIX-2014T, CSL-Daily và How2Sign. MoRAE SLP là baseline. Sau khi các cách sửa timing không làm tốt hơn output sinh, câu hỏi tiếp theo là **phần nào của lỗi tay đến từ hướng toàn cục của bàn tay, phần nào đến từ hình ngón, và văn bản có giúp dự đoán phần lỗi mà cánh tay chưa xác định được không?** [Nghiên cứu timing](RESEARCH_REPEAT_TIMING_FLOW.md) · [SignNMFlow](https://arxiv.org/html/2609.33339v1).

## Câu hỏi và tiêu chí ra quyết định

1. **Có thể phân biệt hình ngón khi kiểm soát người ký và cánh tay không?** Dựng nhóm hai người, hai dấu, mỗi người thực hiện cả hai dấu. Dùng readout độc lập trên vị trí, vận tốc, hướng các khớp cánh tay và độ dài để kiểm tra liệu dữ liệu còn cho phép đoán đúng chỉ bằng tay trên hay không.
2. **Văn bản hữu ích ở đâu trong flow?** Cùng một trạng thái nhiễu từ pose dev, so caption đúng, caption tráo và caption rỗng, với mức tiến độ riêng cho thân và ngón. So lại trên cả chuỗi sinh, giữ Gaussian, thời lượng, số bước và kiến trúc.
3. **Phần sửa hướng và phần sửa ngón có hỗ trợ nhau không?** Giữ proximal motion và số frame. Can thiệp riêng hướng bàn tay và hình ngón theo pose thật, sau đó ghép cả hai. So một đối chứng thay ngón đúng bằng ngón thật của câu khác cùng người ký.

Ngưỡng pilot mở rộng được dùng để quyết định ngân sách. Candidate cần giảm ít nhất 3% JPE hoặc PA tay ở 5 NFE, các chỉ số tay còn lại và JPE thân suy giảm tối đa 2%, rồi kiểm tra chiều cải thiện trên ít nhất ba seed. Cần đối chiếu tốc độ tay, số frame và matched-compute. Claim ngữ nghĩa có phép tráo caption, scorer độc lập và cohort có xác nhận của người ký.

## ASL Citizen và kiểm soát tín hiệu cánh tay

Nối 3.153 cặp ứng viên ASL-LEX bằng mã Code với ASL Citizen. Dùng hai người, hai dấu và mỗi người thực hiện cả hai dấu để cân bằng signer ở cả hai phép ghép. Căn thời gian bằng các khớp cánh tay, so tổng sai số ghép đúng và ghép chéo. Caliper chính 0,08 giới hạn chênh chuẩn hóa của arm distance. Giữ tối đa một bộ bốn mỗi cạnh và tập cuối không lặp mục từ. [ASL-LEX](https://asl-lex.org/download.html) · [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-description/) · [Phonological Perception of Sign Language Models](https://arxiv.org/abs/2606.28667).

| Nguồn | Số cặp từ disjoint | Arm dùng ghép | Arm audit độc lập | Hình ngón |
|---|---:|---:|---:|---:|
| Keypoint 2D, official dev | 4 | 3/4 | Train gallery arm 4/4 | 4/4 |
| SMPL-X, shard val-00000 của ASLCitizen-3D | 5 | 2/5 | Local arm rotations 5/5 | 5/5 |

Độ rộng/cao của video được đọc từ header để đưa cache 2D về cùng đơn vị trước khi chuẩn hóa. Rule visibility và hoạt động tay giữ 362 trong 1.626 clip dev có mã khớp. Shard 3D được kiểm tra SHA-256, và kiểm tiếp digest từng payload. 716 trong 1.625 clip khớp manifest nằm trên shard tải xong. Tải shard tiếp theo chậm và bị giới hạn thời gian, nên kết quả 3D chỉ áp dụng cho shard đầu tiên. Hướng khớp cánh tay còn cho phép ghép đúng toàn bộ năm cặp 3D dù metric dùng để ghép chỉ đúng 2/5. Các cặp cũng chia sẻ người ký. Cohort hiện tại chưa phân lập được cue hình ngón. Phép thử causal tiếp theo giữ **đúng cùng trạng thái cánh tay** khi đổi caption. [Kết quả 2D](../../../outputs/morae_slp/handshape_condition/asl_2d/summary.json) · [Kết quả 3D](../../../outputs/morae_slp/handshape_condition/asl_3d_shard0/summary.json) · [ASLCitizen-3D](https://huggingface.co/datasets/mage0001/ASLCitizen-3D).

## Flow với lịch thân và ngón khác nhau

Ký hiệu $U$ gồm thân, cổ tay và các kênh mặt. $H$ gồm 90 chiều rotvec ngón. Một DiT chung dự đoán đích 133D. Với mỗi nhóm $g$:

$$
s_U(t)=t+\delta t(1-t),\quad s_H(t)=t-\delta t(1-t),\qquad
Z_g(t)=s_g(t)X_g+(1-s_g(t))\epsilon_g .
$$

Với $|\delta|<1$, hai hàm tăng và giữ đúng nguồn Gaussian cùng đích thật. Nếu $\hat{X}_g=\mathbb{E}[X_g\mid Z_U,Z_H,t,c]$, trường marginal nhóm $g$ là $s'_g(t)(\hat{X}_g-Z_g)/(1-s_g(t))$. Bước cập nhật chính xác với endpoint đóng băng dùng hệ số $(s_g(t')-s_g(t))/(1-s_g(t))$. Khi $\delta=0$, công thức về Euler endpoint thông thường. Kiểm thử bao gồm hai đầu mút, đạo hàm sai phân và bước tích phân đúng khi biết endpoint. [Mã flow](../articulator_clock.py) · [Kiểm thử](../../../tests/morae_slp/test_articulator_clock.py) · [Flow Matching](https://arxiv.org/abs/2210.02747).

- **Cùng trạng thái nhiễu.** Một DiT học với hai hệ số độc lập. Trên 144 clip CSL dev khi $s_H=.2$, MSE ngón của caption tráo cao hơn caption đúng lần lượt **0,0073**, **0,0088**, **0,0107** tại $s_U=.2,.6,.8$. CI cuối là [0,0081, 0,0136]. Hiệu số bỏ văn bản ở ba ô lần lượt **0,0029**, **0,0020**, **0,0038**. Khi ngón gần pose thật, tín hiệu tráo nhỏ đi. Các trạng thái khảo sát được nhiễu hóa từ GT và có thể chứa thông tin tham chiếu đầy đủ hơn rollout. [Ma trận 16 ô](../../../outputs/morae_slp/handshape_condition/csl_crossed_noise/summary.json).
- **Train riêng ba lịch.** Dùng 96 clip CSL dev, seed 0, 3.600 update, cùng length dự đoán và Gaussian. Tại 5 NFE, JPE tay của lịch đồng nhất, thân đi trước và ngón đi trước là **8,534 / 8,556 / 8,574**. PA tay là **1,636 / 1,641 / 1,653**. Tại 20 NFE, ngón đi trước giảm JPE tay nhưng PA tay tăng. Chênh ngón giữa caption đúng và tráo trong rollout không tăng có hệ thống khi thân đi trước. [Đồng nhất](../../../outputs/morae_slp/handshape_condition/csl_clock0_sync/summary.json) · [Thân đi trước](../../../outputs/morae_slp/handshape_condition/csl_clock0_body_first/summary.json) · [Ngón đi trước](../../../outputs/morae_slp/handshape_condition/csl_clock0_hand_first/summary.json).
- **Cùng trọng số DiT.** Fit hỗn hợp ba lịch rồi chỉ đổi lịch lúc lấy mẫu. Tại 5 NFE, JPE tay tương ứng **8,453 / 8,458 / 8,451**. Thân đi trước giảm tốc độ tay tương đối từ **0,770 xuống 0,691** và giảm chênh MSE ngón giữa caption đúng và sai từ **0,1088 xuống 0,0887**. Hai thí nghiệm rollout chưa qua ngưỡng chọn lịch riêng. [DiT chung ba lịch](../../../outputs/morae_slp/handshape_condition/csl_shared_field/summary.json).

Self-Flow chia các token theo hai mức nhiễu rồi dùng EMA teacher nhìn đầu vào sạch hơn. MotionHiFlow thay độ phân giải theo pha, MotionSpaceFlow điều chỉnh SNR từ scale nguồn và biểu diễn. BOTH2Hands điều kiện hóa sinh ngón từ thân và văn bản. HandMDM dùng mô tả hình tay và động học. Kết quả hiện tại chưa tạo lý do tăng ngân sách cho lịch bất đối xứng, và chỉ tách ngón khỏi thân cũng gần các tiền lệ. Claim cần kiểm định là phần thông tin điều kiện nào còn thiếu và liệu can thiệp đúng đặc trưng đó có giúp hình học đồng thời nâng khả năng phân biệt dấu. [Self-Flow, §3.3–3.4](https://arxiv.org/html/2603.06507v1) · [MotionHiFlow](https://arxiv.org/abs/2604.23264) · [MotionSpaceFlow](https://arxiv.org/abs/2609.34190) · [BOTH2Hands](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_BOTH2Hands_Inferring_3D_Hands_from_Both_Text_Prompts_and_Body_CVPR_2024_paper.pdf) · [HandMDM](https://openaccess.thecvf.com/content/CVPR2026/html/Bensabath_Text-Driven_3D_Hand_Motion_Generation_from_Sign_Language_Data_CVPR_2026_paper.html).

## Can thiệp factorial vào hướng bàn tay và hình ngón

Dùng 64 clip từ generator lịch đồng nhất. Căn vai–khuỷu của output vào GT rồi dùng cùng ánh xạ khi thay hai nhóm. Ở cổ tay, nhân hướng bàn tay toàn cục mong muốn bằng nghịch đảo của hệ cha dự đoán để thu rotvec local. Đối chứng sai câu dùng signer của clip GT và thời lượng gần nhất. Các phép đọc tham số thật và có thể tạo tổ hợp ngoài phân phối.

| Can thiệp | JPE tay ↓ | PA tay ↓ |
|---|---:|---:|
| Output gốc | 8,374 | 1,602 |
| Hướng đúng | 2,989 | 1,604 |
| Ngón đúng | 8,028 | 0,248 |
| Hướng và ngón đều đúng | 0,949 | 0,239 |
| Hướng đúng, ngón thật của câu khác | 3,434 | 1,784 |

JPE tay nhạy với hướng toàn cục. Khi đã sửa hướng, hiệu ứng riêng của hình ngón là **−2,064** [−2,252, −1,881]. Chênh tương tác factorial là **−1,713** [−1,869, −1,559], bootstrap theo transcript. PA tay nhạy với hình ngón ngay từ đầu. Kết quả oracle giúp định vị nút thắt của output hiện tại, chưa cho biết năng lực học từ text hay mức gain có thể đạt khi sinh. [Kết quả factorial](../../../outputs/morae_slp/handshape_condition/csl_wrist_hand_factorial.json).

## Ứng viên và điều kiện mở rộng

Đặt $P$ là thân, vai, khuỷu và mặt, $W$ là hướng bàn tay, $F$ là góc ngón cục bộ. Phân rã cần kiểm chứng là $p(P,W,F\mid c)=p(P\mid c)p(W,F\mid P,c)$. Huấn luyện flow cấp hai sinh cả $W,F$ khi giữ $P$ từng frame. Đánh giá $P$ sinh ra và $P$ thật, so đúng/sai/ẩn caption với cùng Gaussian. Khi đổi caption, phép căn dùng vai/khuỷu đã cố định.

Completion huấn luyện trên $P$ thật, khi nhận $P$ do generator sinh, giảm JPE tay từ **8,534 xuống 8,355** và tăng PA tay từ **1,636 lên 1,714**. Δ ghép cặp của PA là +0,0799 [0,0349, 0,1232]. Tốc độ tay trung bình giảm từ 0,764 xuống 0,697. Khi giữ $P$ thật và độ dài thật, oracle completion đạt **3,898 JPE tay và 1,344 PA tay**. Chênh MSE ngón khi tráo caption là **+0,1083** với $P$ thật và **+0,0441** với $P$ sinh. Hai điều kiện có chất lượng proximal và độ dài khác nhau. Cơ chế dùng caption được kiểm tra trong từng điều kiện giữa các chuỗi giữ đúng cùng $P$. [Completion ban đầu](../../../outputs/morae_slp/handshape_condition/csl_hand_completion/summary.json).

Để kiểm tra sai lệch train–inference, hai nhánh dùng cùng nhiễu quay ở xương đòn, vai và khuỷu. Một nhánh giữ hướng bàn tay toàn cục khi đổi $P\to P'$ bằng mục tiêu local $A(P')^\top W$. Nhánh kia giữ rotvec cổ tay local. $A$ là hướng hệ cha. Dùng cùng Gaussian, text, backbone và số update. Phép chuyển giữ hướng trong rig, còn vị trí cổ tay có thể thay đổi. Cần kiểm contact và khoảng cách tay–thân nếu tăng biên độ. Trên $P$ sinh, nhánh giữ local đạt **8,307 JPE và 1,656 PA**, nhánh giữ hướng chung đạt **8,333 và 1,679**. Cả hai cho PA cao hơn mức 1,636 của generator gốc và hand speed thấp hơn. Trên $P$ thật, cả hai kém hơn completion huấn luyện chỉ với $P$ thật. Việc làm nhiễu không gian cánh tay có ích một phần với JPE của pilot, còn cơ chế bảo toàn hướng chưa có lợi riêng. [Hàm chuyển hệ](../proximal_transport.py) · [Kiểm thử bảo toàn hướng](../../../tests/morae_slp/test_proximal_transport.py) · [Giữ local](../../../outputs/morae_slp/handshape_condition/csl_completion_noise_local/summary.json) · [Giữ hướng chung](../../../outputs/morae_slp/handshape_condition/csl_completion_noise_global/summary.json).

Đối chứng cùng câu khác người ký tạo $P'$ từ bản ký thật trong train, căn thời gian bằng vai và khuỷu rồi dùng cùng hai quy ước đích cổ tay. Thí nghiệm proximal ngoài fold tạo $P'$ từ output của một generator chưa fit transcript và chuỗi gloss của mẫu. Tất cả các clip có liên kết qua transcript hoặc gloss nằm chung một fold. Hai generator nhỏ tổng hợp **9.200 + 9.199** mẫu từ official train với 5 NFE, dùng 2.400 update mỗi fold. Chỉ ghi 37 chiều proximal đã căn bằng vai/khuỷu. Đây là phép nhắm gần phân phối đầu vào của completion hơn nhiễu Gaussian. Dữ liệu sinh ngoài fold vẫn có thể sai ngữ nghĩa và có khác biệt vì generator train chỉ thấy nửa dữ liệu. Bản kiểm tra completion dùng cả proximal thật cùng độ dài với proximal sinh để tách ảnh hưởng của thời lượng. [Cross-fitting và MSE](../../../outputs/morae_slp/handshape_condition/csl_oof_proximal.json) · [Mã cross-fitting](../../../configs/experiments/morae_slp/build_proximal_oof.py).

Nhánh ngoài fold giữ local là nhánh đầu tiên hạ cả hai lỗi trong các phép completion này, còn mức cải thiện nhỏ. JPE tay giảm **8,534 → 8,350**, Δ bootstrap theo transcript **−0,177** [−0,277, −0,076]. PA tay giảm **1,636 → 1,607**, Δ **−0,033** [−0,074, +0,007]. Tốc độ tay 0,745 so với 0,764 ở generator gốc, gần hơn các nhánh nhiễu quay. Khi dùng $P$ thật nhưng giữ chính chiều dài dự đoán, JPE tay đạt **5,517** và PA tay **1,520**. Lợi thế proximal thật vẫn rõ sau khi giữ duration. Đây là một seed và completion thêm 5 NFE trên 5 NFE của first stage. Hai chênh trung bình dưới ngưỡng mở rộng 3% và chưa có đối chiếu bằng đúng checkpoint BT của SignNMFlow. [Cross-fitting giữ local](../../../outputs/morae_slp/handshape_condition/csl_completion_oof_local/summary.json).

Hai loại dữ liệu thay thế cung cấp kết quả khác nhau. Các bản ký cùng câu từ người ký khác giữ được thêm hoạt động tay nhưng PA tay vẫn kém. Hai nhánh ngoài fold hạ cả hai điểm trung bình. Giữ hướng toàn cục có tốc độ tay gần generator gốc nhất, còn mức hạ JPE và PA nhỏ hơn nhánh local.

| Dữ liệu completion, 96 clip cùng output thân | JPE tay ↓ | PA tay ↓ | Tốc độ tay / tham chiếu |
|---|---:|---:|---:|
| Generator gốc | 8,534 | 1,636 | 0,764 |
| Phiên bản cùng câu, giữ local | 8,432 | 1,679 | 0,725 |
| Phiên bản cùng câu, giữ hướng toàn cục | 8,528 | 1,683 | 0,744 |
| Ngoài fold, giữ local | 8,350 | 1,607 | 0,745 |
| Ngoài fold, giữ hướng toàn cục | 8,427 | 1,617 | 0,762 |

[Cùng câu giữ local](../../../outputs/morae_slp/handshape_condition/csl_completion_sibling_local/summary.json) · [Cùng câu giữ hướng](../../../outputs/morae_slp/handshape_condition/csl_completion_sibling_global/summary.json) · [Ngoài fold giữ hướng](../../../outputs/morae_slp/handshape_condition/csl_completion_oof_global/summary.json).

Bộ dịch ngược mBART nội bộ đo trên chính 96 clip cho BLEU-4 **2,859** với pose thật, **0,251** với pose zero cố định và **1,018** với generator gốc. Completion ngoài fold giữ local đạt **0,433**, chrF giảm từ 2,879 xuống 2,576, trong khi log-likelihood theo transcript đúng tăng từ −5,995 lên −5,843. Thứ tự theo log-likelihood và theo text thực sự được decode khác nhau. Dùng kết quả này như dấu hiệu đánh đổi cần kiểm tra trong nghiên cứu. Điểm trên pose thật rất thấp, và corpus BLEU ở 96 clip chưa có khoảng tin cậy. Mức 15,14 của SignNMFlow dùng một bộ chấm khác. [BT nội bộ với cùng ID](../../../outputs/morae_slp/handshape_condition/csl_completion_bt.json).

Đo thêm sai số góc SO(3) với phép căn chỉ chọn một lần từ vai và khuỷu của generator gốc. Nhánh ngoài fold giữ local đổi sai số hướng cổ tay trái/phải lần lượt **−0,26° / −1,02°**, còn sai số góc ngón local tăng **+0,30°**. Đối chứng replay thay đúng một phần đầu ra của completion, xác nhận các kênh proximal và chiều dài giống hệt theo từng ID. [Sai số góc](../../../outputs/morae_slp/handshape_condition/csl_completion_geometry.json).

| Replay cùng generator và completion ngoài fold giữ local | JPE tay ↓ | PA tay ↓ | BLEU-4 nội bộ ↑ |
|---|---:|---:|---:|
| Giữ toàn bộ tay gốc | 8,534 | 1,636 | 1,018 |
| Chỉ thay cổ tay | 8,447 | 1,636 | 0,740 |
| Chỉ thay ngón | 8,479 | 1,606 | 0,592 |
| Thay cả cổ tay và ngón | 8,350 | 1,607 | 0,433 |

Cả hai phần thay thế có tác động riêng lên hình học và đều giảm BLEU-4 ở bộ chấm nội bộ. Chỉ thay ngón giữ tốc độ tay sát baseline hơn (0,759 so với 0,764) và đạt PA tương tự khi thay cả tay. So sánh ở một seed và các điểm BLEU rất thấp. Bằng chứng hiện có ưu tiên kiểm định phần thông tin bị mất khi thay tay, thay vì mở rộng ngân sách để tái sinh toàn bộ tay. [Chấm geometry](../../../outputs/morae_slp/handshape_condition/csl_oof_component_replay/summary.json) · [BT của các nhánh replay](../../../outputs/morae_slp/handshape_condition/csl_completion_components_bt.json).

JEPA là giả thuyết upstream sau khi có bằng chứng học được cơ chế. Teacher EMA nhìn đủ đoạn ngón và hướng, student nhìn context bị che cùng $P$ và caption. Đo giá trị gia tăng của caption với trạng thái $P$ cố định. Giữ cùng rate codec, supervision và số tham số giữa không-JEPA, Motion-JEPA và student có mục tiêu hình tay. Biểu diễn tốt cần cải thiện cả bài kiểm tra phân biệt dấu và motion sinh. [MoRAE](https://arxiv.org/abs/2607.29180) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [SignTok](https://arxiv.org/html/2611.23944v2).

### Phản biện kiến trúc

| Cách giải thích khác | Phép thử phân xử |
|---|---|
| Điểm cải thiện nhờ tay ít chuyển động hơn | Báo hand speed và gia tốc cùng cả hai error, sau đó dùng sampler đồng ngân sách và so frontier ở mức speed tương đương. |
| Completion thay toàn bộ tay nên mất thông tin đã sinh ổn | Giữ tay ban đầu làm điều kiện và nguồn cho residual flow. So trực tiếp với completion từ Gaussian, hồi quy residual một bước và để nguyên tay. Dùng các mẫu train ngoài fold với cả cơ thể và tay được sinh, lúc đó các sai số của hai phần đến từ cùng lần rollout. |
| Caption tráo sai nhiều từ nên một mô hình đọc ngữ cảnh rộng vẫn thắng | Tạo span đã xác nhận lexical substitution, giữ gloss xung quanh, proximal, nguồn và độ dài. Kiểm tra vị trí tác động và lấy những đoạn không sửa làm kiểm soát. |
| Chuyển hệ giữ hướng nhưng có thể làm mất tiếp xúc | Giữ chuyển động proximal và đọc sai số hướng/ngón theo cùng phép căn từ vai–khuỷu. Báo thêm khoảng cách tiếp xúc tay–tay và tay–thân, kèm audit trên một nhóm do người ký xác nhận. |

Residual flow là đối chứng tiếp nếu thay cả tay làm suy giảm PA. Với nguồn tay sinh $\widetilde D$ đã biết, đưa $D_0=\widetilde D+\sigma\epsilon$ đến tay mục tiêu $D_1$ trong không gian hướng toàn cục của bàn tay và ngón cục bộ. Điều kiện hóa bằng proximal, text và $\widetilde D$. Một nhánh giới hạn mask vào các đoạn sai nhờ train outside-fold, so với cùng mask bị tráo. Không nên coi đường đi residual là novelty riêng vì image restoration đã có residual bridge và cách lấy nguồn gần đích. Giá trị của thí nghiệm đến từ khả năng xác định và giữ phần đã đúng trong một chuỗi ký, so ở cùng ngân sách và theo đối chứng ngữ nghĩa. [ResShift](https://arxiv.org/abs/2307.12348) · [Residual Diffusion Bridge Model](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Residual_Diffusion_Bridge_Model_for_Image_Restoration_CVPR_2026_paper.pdf).

### Pilot residual với cùng ngân sách 5 NFE

So joint 5 NFE với 3 NFE cho joint rồi 2 NFE để sửa tay. Cùng baseline joint tại 3 và 4 NFE cho phép biết chi phí khi chuyển bước sang hệ sửa. Hồi quy residual trực tiếp dùng 3+1 NFE để giữ đầu vào như residual flow, và 4+1 như đối chứng cùng ngân sách. Gaussian completion dùng 3+2 NFE, được thấy cùng proximal nhưng che toàn bộ tay gốc. Tất cả chạy trên cùng 96 ID CSL-Daily dev. Cùng seed Gaussian, length dự đoán và kích thước DiT. Offline V3 lấy đúng recipe đã chọn trong báo cáo V3, chấm lại trên các ID này với sampler 5 NFE và thời lượng do V3 dự đoán.

Ở pilot đầu tiên, không gian đích là rotvec local đã chuẩn hóa của hai cổ tay và ngón. Cả ba nhánh cùng học 3.400 update từ một cache chính xác **18.399** output train ngoài fold. Cache giữ output ở lưới 61 frame nguyên bản với 3 NFE, gồm toàn bộ tay. Khi ghép mục tiêu để train, warp tham chiếu vào lưới của output bằng vai/khuỷu. Khi sinh, proximal và thời lượng được giữ nguyên theo từng ID. Đường residual bắt đầu tại tay gốc cộng nhiễu Gaussian với $\sigma=0{,}15$ trong đơn vị feature chuẩn hóa. Dùng dự báo đích, lấy hai bước Euler theo progress, tại $t=0,0{,}5$. Cùng thời gian dùng trong gaussian arm. Hồi quy trực tiếp có kiến trúc tương tự nhưng chỉ fit tại $t=0$. [Mã pilot](../../../configs/experiments/morae_slp/pilot_hand_repair.py) · [Cache và provenance](../../../outputs/morae_slp/handshape_condition/csl_oof_native_3nfe.json).

Các số kiểm định trước gồm DTW-JPE thân/tay, PA tay, tốc độ tay, độ đổi hình học trên 25% các frame-joint vốn gần hoặc xa tham chiếu nhất, và BT độc lập. So 3+2 với joint-5 và direct 4+1 trước khi tăng ngân sách hoặc thêm JEPA. Chọn một ngưỡng mở rộng thực dụng 3% cho JPE hoặc PA tay, giữ chỉ số kia và JPE thân trong 2% so với joint-5. Đọc kèm tốc độ và tín hiệu ngữ nghĩa. Ngoài BT corpus BLEU và chrF, tính phép ghép đối xứng trên hai caption và hai pose ở các cặp có độ dài tương tự và gloss khác. Biên là trung bình của $\log p(c_i\mid x_i)-\log p(c_j\mid x_i)$ và $\log p(c_j\mid x_j)-\log p(c_i\mid x_j)$. Một hạng chỉ phụ thuộc caption bị triệt tiêu. Đây là kiểm tra tương đối của bộ dịch ngược, chưa phải ngưỡng hiểu của người ký.

Phản biện về novelty gồm ILRSLP dùng iterative pose refinement, MoRe-Sign có neural ODE motion refinement, còn HandMDM học từ mô tả hình tay và động học. Một nhánh refinement thắng JPE trên một seed chưa đủ cho claim. Cần chứng minh nguồn ngoài fold cho phép sửa lỗi dự đoán thật, giữ các đoạn đã đúng trong cùng đầu ra, và cải thiện cue ngôn ngữ ở cùng ngân sách online, sau đó tách riêng vai trò của representation. [ILRSLP](https://openaccess.thecvf.com/content/ICCV2025W/MSLR/papers/Kiziltepe_Iterative_Latent_Refinement_for_Robust_Non-Autoregressive_Sign_Language_Production_ICCVW_2025_paper.pdf) · [MoRe-Sign](https://www.sciencedirect.com/science/article/pii/S0141938226002969) · [HandMDM](https://openaccess.thecvf.com/content/CVPR2026/papers/Bensabath_Text-Driven_3D_Hand_Motion_Generation_from_Sign_Language_Data_CVPR_2026_paper.pdf).

| Kết quả pilot 96 clip | NFE | JPE tay ↓ | PA tay ↓ | JPE thân ↓ | Tốc độ tay / GT | BLEU-4 nội bộ ↑ | Caption đúng |
|---|---:|---:|---:|---:|---:|---:|---:|
| SignRAE V3, recipe trong báo cáo | 5 | 7,815 | 1,381 | 5,766 | 0,622 | 3,487 | 45/47 |
| Joint nhỏ | 3 | 8,315 | 1,621 | 5,922 | 0,641 | 0,590 | 29/47 |
| Joint nhỏ | 4 | 8,426 | 1,627 | 6,106 | 0,718 | 0,659 | 32/47 |
| Joint nhỏ | 5 | 8,534 | 1,636 | 6,268 | 0,764 | 1,018 | 32/47 |
| Residual trực tiếp | 3+1 | 8,318 | 1,578 | 5,921 | 0,506 | 0,753 | 41/47 |
| Residual trực tiếp | 4+1 | 8,313 | 1,581 | 6,105 | 0,551 | 0,491 | 39/47 |
| Gaussian completion | 3+2 | 8,231 | 1,579 | 5,921 | 0,544 | 0,665 | 39/47 |
| Residual flow | 3+2 | 8,230 | 1,629 | 5,921 | 0,476 | 0,853 | 39/47 |

Residual flow giảm JPE tay **0,298** [0,162, 0,429] so với joint-5 theo paired bootstrap. Tuy nhiên, tay chỉ còn **0,476** tốc độ GT, dưới guardrail 0,5 của recipe V3. So với cùng joint-3, tay chỉ giảm JPE khoảng 0,085 và PA tăng khoảng 0,008. Hai nhánh Gaussian/residual gần như bằng nhau về JPE và số cặp caption đúng. Hồi quy một bước mạnh hơn ở PA và detector caption trên cấu hình 3+1. V3 mạnh hơn cả nhóm trên cohort này, với quy mô mô hình và recipe train khác. [Số liệu hình học](../../../outputs/morae_slp/handshape_condition/csl_repair5_seed0/summary.json) · [BT và cặp ID](../../../outputs/morae_slp/handshape_condition/csl_repair5_seed0/backtranslation.json).

Residual flow giảm MSE **0,731** ở tứ phân vị các frame-khớp sai nhất nhưng làm tăng **0,177** ở tứ phân vị gần nhất, trong đơn vị rotvec đã chuẩn hóa và phép căn tay trên. Chấm BT riêng cho completion từng fit proximal ngoài fold cũng cho kết quả phân kỳ. Điểm ghép caption tăng từ **32/47 lên 37/47** và BLEU-4 giảm từ **1,018 xuống 0,433**. Với bộ chấm này pose thật có 46/47 và pose tĩnh 19/47, cho thấy bài ghép caption có khả năng phân biệt pose mang thông tin. Cặp caption chọn bởi độ dài và gloss vẫn có thể phân biệt nhờ ngữ cảnh ngoài bàn tay. [Định lượng can thiệp](../../../outputs/morae_slp/handshape_condition/csl_repair5_seed0/summary.json) · [Hiệu chuẩn độc lập](../../../outputs/morae_slp/handshape_condition/csl_completion_caption_assignment.json).

### Chọn điểm sửa trong output

Ba mask chọn cùng **15/61 frame trên mỗi khớp** và dùng đúng cùng một correction của residual flow. CNN dự báo log-error từ output thô, học bằng cặp train ngoài fold. Đối chứng magnitude xếp hạng theo norm của chính correction, và đối chứng ngẫu nhiên chọn cùng số frame. Cả ba chấm theo phép căn chỉ đọc vai/khuỷu. Mask được nội suy trở lại độ dài dự đoán. Tỷ phần lỗi quan sát dùng lưới 61 frame trước nội suy. CNN tốn thêm một forward nhỏ, còn magnitude và random không thêm forward so với 3+2 NFE.

| Chọn chỗ sửa | Tỷ phần MSE gốc nằm trong mask | JPE tay ↓ | PA tay ↓ | Tốc độ tay / GT | BLEU-4 nội bộ ↑ | Caption đúng |
|---|---:|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 24,5% | 8,241 | 1,640 | 0,614 | 0,357 | 33/47 |
| CNN ước lượng lỗi | 28,8% | 8,240 | 1,625 | 0,602 | 0,262 | 35/47 |
| Magnitude của correction | 30,7% | 8,193 | 1,624 | 0,588 | 0,213 | 35/47 |

Mask magnitude giữ nhiều chuyển động hơn khi sửa toàn bộ tay và hạ thêm JPE. PA vẫn kém hơn joint-3 (1,621) và V3 (1,381), BLEU nội bộ thấp hơn joint-3. CNN ước lượng vị trí lỗi gốc hơn ngẫu nhiên nhưng thua mức sửa về tỷ phần lỗi và JPE. Kết quả ưu tiên câu hỏi khác cho phiên bản chọn can thiệp. **Có thể dự báo tác động của chính đề xuất sửa lên đoạn hiện có hay không?** Nhãn cần có dấu là lỗi trước trừ lỗi sau, với correction sinh ngoài fold. Sai số ban đầu lớn chưa quyết định đúng hướng sửa. Đối chứng magnitude và random phải giữ cùng số frame-khớp, còn V3 cần được chạy ở cả hai mức ngân sách để kiểm tra tính chuyển giao. [Kết quả mask](../../../outputs/morae_slp/handshape_condition/csl_repair_gate/summary.json) · [BT mask](../../../outputs/morae_slp/handshape_condition/csl_repair_gate/backtranslation.json) · [Mã mask](../../../configs/experiments/morae_slp/pilot_hand_repair_gate.py).

## Kiểm tra khả năng sửa qua decoder V3

**Câu hỏi.** Từ latent mà checkpoint V3 đã sinh, một bước dịch chuyển nhỏ có đưa được bàn tay đến gần pose mục tiêu trong khi vẫn giữ thông tin còn lại hay không? Câu hỏi đo khả năng điều hướng decoder. Nó phân biệt giới hạn biểu diễn cục bộ với sai số của mô hình sinh hoặc mô hình dự báo cách sửa. Đối chiếu này dựa trên cách nhìn decoder qua Jacobian của geometric autoencoder và các bài toán điều khiển chuyển động bằng điều kiện khớp. [Geometric Autoencoders](https://proceedings.mlr.press/v202/nazari23a.html) · [Programmable Motion Generation](https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_Programmable_Motion_Generation_for_Open-Set_Motion_Control_Tasks_CVPR_2024_paper.pdf) · [MoRAE](https://arxiv.org/abs/2607.29180).

Replay generator V3 đúng Euler, 5 NFE, CFG 1 và temperature đã chọn theo tập. Lấy 40 clip dev theo cùng quy tắc lấy mẫu cố định cho mỗi tập. Giữ latent đã chuẩn hóa $z$ và độ dài dự đoán. Căn mục tiêu bằng vai/khuỷu, rồi đổi hướng cổ tay mục tiêu về hệ cha của pose sinh ban đầu. Giữ nguyên decoder $D$. Tối ưu oracle $z+\delta$ với bán kính RMS ghi trong bảng. Loss xét sai số cổ tay/ngón cộng $4\|D_B(z+\delta)-D_B(z)\|^2$ và phạt nhẹ thay đổi latent. Nhánh tay-only bỏ phạt $D_B$. Tất cả output chấm cuối ghép chỉ phần tay mới vào đúng phần thân/mặt đã sinh. Đo riêng drift của decoder **trước khi ghép**, vì phép ghép cưỡng chế khóa thân ở đầu ra cuối. [Mã probe](../../../configs/experiments/morae_slp/probe_v3_latent_headroom.py).

| Tập dev, 40 clip | Cấu hình | JPE tay ↓ | PA tay ↓ | Tốc độ tay / GT | MSE drift thân trước khi ghép |
|---|---|---:|---:|---:|---:|
| CSL-Daily | V3 replay | 8,009 | 1,532 | 0,633 | — |
| CSL-Daily | Oracle latent RMS 0,10, phạt thân | 7,393 | 1,481 | 0,615 | 0,0026 |
| CSL-Daily | Oracle latent RMS 0,30, phạt thân | 6,117 | 1,340 | 0,672 | 0,0100 |
| CSL-Daily | Oracle latent RMS 0,30, tay-only | 5,647 | 1,349 | 0,689 | 0,1340 |
| Phoenix | V3 replay | 7,192 | 1,408 | 0,785 | — |
| Phoenix | Oracle latent RMS 0,10, phạt thân | 6,449 | 1,351 | 0,740 | 0,0032 |
| Phoenix | Oracle latent RMS 0,30, phạt thân | 5,036 | 1,196 | 0,769 | 0,0104 |
| Phoenix | Oracle latent RMS 0,30, tay-only | 4,624 | 1,202 | 0,778 | 0,1616 |
| How2Sign | V3 replay | 11,148 | 2,504 | 0,957 | — |
| How2Sign | Oracle latent RMS 0,10, phạt thân | 10,225 | 2,430 | 0,874 | 0,0042 |
| How2Sign | Oracle latent RMS 0,30, phạt thân | 8,440 | 2,206 | 0,818 | 0,0131 |
| How2Sign | Oracle latent RMS 0,30, tay-only | 7,632 | 2,232 | 0,822 | 0,1794 |

Với radius 0,30, phạt thân làm drift giảm **13–16 lần** ở cả ba tập, vẫn cho lợi thế lớn về hình học khi đọc pose mục tiêu. Tốc độ tay trên CSL tăng, Phoenix gần V3 gốc và How2Sign giảm khoảng 15%. Các oracle thay pose trực tiếp cho JPE tay 0,982, 1,160 và 1,202, nên chỉnh latent cục bộ còn bỏ lại phần lớn headroom của phép thay pose. Replay nhỏ CSL khớp độ dài archive ở 38/40 ID. Hai ID lệch một frame và MSE giữa 38 đôi cùng độ dài là 0,000215, vì thế mọi khoanh vùng dùng replay nội bộ cho cả đối chứng và can thiệp. [CSL](../../../outputs/morae_slp/handshape_condition/v3_latent_headroom_csl/summary.json) · [Phoenix](../../../outputs/morae_slp/handshape_condition/v3_latent_headroom_phoenix/summary.json) · [How2Sign](../../../outputs/morae_slp/handshape_condition/v3_latent_headroom_how2sign/summary.json).

**Phép thử học được.** Giữ V3 đóng băng. Một mạng temporal CNN nhận latent V3, pose và embedding văn bản. Chạy bốn bước Euler rồi dự báo một cập nhật. Thử trực tiếp ở pose và trong latent với cùng CNN, giới hạn RMS của sửa tay đã decode ở 0,40. Nhánh latent thêm bán kính 0,30 và phạt drift thân. So với cả V3 bốn và năm bước trên cùng 72 clip CSL dev. Mỗi lần sửa latent phải chạy decoder thứ hai, phân biệt số forward của CNN/DiT với tổng chi phí thực tế. Mô hình sửa học từ 3.000 clip replay trong train riêng của V3, vì thế đây là phép thử khả thi trên một scaffold mạnh. Nếu đáng mở rộng, cần test lại với lỗi sinh ngoài fold của V3 hoặc một generator tương đương, nhiều seed và bộ chấm ngữ nghĩa độc lập. [Mã pilot](../../../configs/experiments/morae_slp/pilot_v3_latent_readout.py).

| CSL dev, 72 clip | JPE tay ↓ | PA tay ↓ | JPE thân ↓ | Tốc độ tay / GT | BLEU-4 nội bộ ↑ | Biên ghép caption ↑ |
|---|---:|---:|---:|---:|---:|---:|
| V3 4 bước | 8,249 | 1,467 | 6,153 | 0,614 | 4,377 | 1,964 |
| V3 5 bước | 8,271 | 1,475 | 6,183 | 0,627 | 3,815 | 1,957 |
| 4 bước + sửa pose | 8,200 | 1,501 | 6,153 | 0,548 | 4,098 | 1,665 |
| 4 bước + sửa latent | 8,215 | 1,444 | 6,153 | 0,576 | 3,605 | 1,893 |

Sửa latent giảm 0,031 PA [0,017, 0,046] theo bootstrap theo câu so với V3 5 bước. Mức giảm trung bình khoảng 2,1%. JPE tay giảm 0,056 [0,002, 0,111]. Tốc độ và BLEU-4 cùng giảm. Cả bốn nhánh chọn đúng 35/35 cặp của scorer nên độ chính xác rời rạc không phân giải được chênh giữa chúng. Biên ghép hữu ích hơn trên tập này. Pilot một seed, dùng train replay, chưa đạt ngưỡng mở rộng và không so trực tiếp được với điểm test của SignNMFlow. [Hình học](../../../outputs/morae_slp/handshape_condition/v3_frozen_readout_csl/summary.json) · [Back-translation](../../../outputs/morae_slp/handshape_condition/v3_frozen_readout_csl/backtranslation.json).

### Hướng sửa nào có thể dùng chung cho nhiều người ký

Cùng một câu không xác định duy nhất một quỹ đạo bàn tay. Dùng các câu CSL-Daily không có cùng transcript và chuỗi gloss trong train, có bản ký của ít nhất hai người. Căn cả hai bản độc lập vào cùng output V3 bằng vai/khuỷu, và chuyển hướng cổ tay theo hệ cha của output. Với chỉnh sửa 40% hướng tới người A, giới hạn RMS 0,30, mức giảm sai số hand-normalized trung bình theo câu là **0,517** trên chính bản A và **0,225** trên bản B. Còn **67,6%** frame-khớp có cùng chiều cải thiện trên B. Đây là phép đo sai số hình học, không xác định hai bản ký có khác phong cách hoặc mức độ khớp câu. Cần đọc cùng chất lượng căn, độ dài, contact và scorer được đánh giá với người ký. [Audit nhiều bản ký](../../../outputs/morae_slp/handshape_condition/v3_reference_agreement_csl.json).

Với mỗi frame-khớp, gọi $d_A,d_B$ là hai hướng chỉnh sửa. Mục tiêu maximin bậc hai là

$$
\arg\max_u \left[\min(d_A^\top u,d_B^\top u)-\frac12\lVert u\rVert^2\right].
$$

Gọi $p$ là điểm gần gốc nhất trên đoạn $[d_A,d_B]$. Tính chất phép chiếu cho $d_i^\top p\ge\lVert p\rVert^2$. Với mọi $u$, $\min d_i^\top u\le p^\top u$. Suy ra $u=p$ đạt cực đại, và với $u=\alpha p$, $0\le\alpha\le1$, cả hai mức giảm bình phương đều không âm. Khi hai hướng đối nghịch, nó trả 0. Hình học phép chiếu này có trong MGDA. Ở đây hai vector là residual từ cùng pose sinh tới hai bản ký thật đã căn. Claim mới nếu có cần chứng minh tác động của cách thiết kế target trong SLP. Qua decoder và mô hình hữu hạn có thể đổi hướng, nên kết quả chỉ có giá trị khi chấm trên output thực. [MGDA, §3.1](https://proceedings.neurips.cc/paper/2018/file/432aca3a1e345e339f35a30c8f65edce-Paper.pdf) · [Hàm chiếu](../hand_consensus.py) · [Kiểm thử](../../../tests/morae_slp/test_hand_consensus.py).

Trên **280 câu có hai bản ký**, chuẩn hóa để hướng trung bình và hướng chung có cùng RMS với bước đơn bản. Mức giảm bình phương của bản tham chiếu hưởng lợi ít hơn tăng từ **0,282 lên 0,341** khi dùng hướng chung. Tỷ lệ frame-khớp làm tăng lỗi ở ít nhất một bản từ **22,1% xuống gần 0%**. Kết quả cùng dấu ở riêng cổ tay và ngón. Đây là oracle đọc cả hai bản. Việc chuẩn hóa theo clip có thể scale vượt 1 tại một clip, nên bảo đảm toán học chỉ áp dụng cho hệ số cập nhật không vượt 1. Mô hình learned dùng cùng bán kính và loss vận tốc với nhánh một bản, cùng 3.000 clip và có bản khác người ký ở 2.993 clip. [Kết quả oracle tại cùng RMS](../../../outputs/morae_slp/handshape_condition/v3_reference_common_oracle_csl.json).

| Học từ hai bản ký, CSL dev 72 clip | JPE tay ↓ | PA tay ↓ | Tốc độ tay / GT | BLEU-4 nội bộ ↑ | Biên ghép caption ↑ |
|---|---:|---:|---:|---:|---:|
| V3 4 bước | 8,249 | 1,467 | 0,614 | 4,377 | 1,964 |
| V3 5 bước | 8,271 | 1,475 | 0,627 | 3,815 | 1,957 |
| Một bản ký, sửa latent | 8,215 | 1,444 | 0,576 | 3,605 | 1,893 |
| Trung bình hai bản, sửa latent | 8,168 | 1,437 | 0,560 | 4,102 | 1,891 |
| Hướng chung, sửa latent | 8,177 | 1,441 | 0,578 | 3,617 | 1,939 |

Trên **38 câu dev** có hai bản và không trùng transcript/gloss theo cặp trong train, hướng chung học được sửa nhỏ hơn trung bình hai bản (RMS 0,114 so với 0,204). Tỷ lệ frame-khớp cải thiện trên cả hai bản tăng từ 46,0% lên 49,9%, còn mức giảm lỗi tệ nhất giảm từ 0,0455 xuống 0,0308. Sau giảm biên độ đối chứng trung bình theo từng clip để khớp hướng chung, độ phủ cả hai bản gần bằng nhau. Mức giảm lỗi tệ nhất vẫn nhỉnh hơn ở đối chứng trung bình, với chênh common − mean là **−0,00558** [−0,00845, −0,00277]. Kết quả bác bỏ việc dùng tỷ lệ frame-khớp cải thiện để kết luận về chất lượng hướng khi độ lớn cập nhật khác nhau. [Hình học](../../../outputs/morae_slp/handshape_condition/v3_repeat_readout_csl/summary.json) · [BT](../../../outputs/morae_slp/handshape_condition/v3_repeat_readout_csl/backtranslation.json) · [Hai bản ký](../../../outputs/morae_slp/handshape_condition/v3_repeat_readout_csl/two_reference_scores.json) · [Cùng biên độ sửa](../../../outputs/morae_slp/handshape_condition/v3_repeat_readout_csl/two_reference_rms_matched.json).

Phép lấy điểm gần gốc nhất là phi tuyến. Lấy kỳ vọng của target đã chiếu không nói chung bằng tối ưu kỳ vọng mức giảm lỗi tệ nhất dưới thông tin mô hình thấy. Nhánh mới fit trực tiếp $\max_i [\ell_i(D(z+\delta))-\ell_i(D(z))]$ qua decoder theo từng frame-khớp, và dùng loss sai khác vận tốc tới trung bình hai bản. Nhánh này chọn cập nhật rất nhỏ (RMS **0,051**) và đạt **8,214 JPE tay, 1,452 PA tay, 0,598 tốc độ tay và 3,925 BLEU-4 nội bộ**. Khi thu bước trung bình về cùng RMS, chênh mức giảm lỗi trên bản hưởng lợi ít hơn là **−0,00016** [−0,00157, +0,00139]. Trong setup này, mục tiêu maximin học trực tiếp gần như bằng đối chứng trung bình tại cùng biên độ. Cả hai cách học hướng chung chưa đủ bằng chứng để chọn làm đóng góp chính. [Hình học](../../../outputs/morae_slp/handshape_condition/v3_repeat_risk_csl/summary.json) · [BT](../../../outputs/morae_slp/handshape_condition/v3_repeat_risk_csl/backtranslation.json) · [Cùng biên độ](../../../outputs/morae_slp/handshape_condition/v3_repeat_risk_csl/two_reference_rms_matched.json).

**Quyết định nghiên cứu.** Giữ đo headroom trên ba tập và kiểm định nhiều bản ký như phép chẩn đoán. Trung bình hai bản là đối chứng learned mạnh nhất về JPE/PA trên 72 clip. Mức giảm PA 2,55% so với V3 năm bước chưa qua ngưỡng 3%, đi kèm giảm tốc độ tay khoảng 10,7%, và BLEU nội bộ thấp hơn V3 bốn bước. So sánh này có thêm forward decoder với số lần gọi mạng đang ghi theo DiT/CNN. Chưa đủ lý do train thêm các đầu sửa cuối tương tự. Câu hỏi có thể phân xử tiếp là **cue nào giúp dự đoán hướng tay trước khi flow chốt cấu hình bàn tay**, thay vì sửa sau khi decode. Dùng cùng trạng thái latent trong rollout ở các NFE sớm và so text đúng với text đối chứng được ghép lexical. Teacher JEPA có thể học handshape và pose cổ tay trên khoảng rộng từ các bản độc lập, rồi student dự báo các cue đó từ latent đang nhiễu và text. Để không kéo toàn bộ phân phối về một hình tay trung bình, dùng CFM đích thật trên mỗi mẫu, cùng loss phụ cho hướng có hỗ trợ nhiều bản. Chỉ mở rộng khi cue có utility độc lập trên rollout và tăng tốc độ hoặc độ phân biệt dấu ở cùng ngân sách. Đối chứng gồm thông tin text, teacher một bản và teacher cùng caption khác người ký. [Self-Flow](https://arxiv.org/html/2603.06507v1) · [Conditional Collapse](https://arxiv.org/abs/2606.01643) · [Meaningful Pose-Based Sign Language Evaluation](https://aclanthology.org/2025.wmt-1.4/).

## Thời điểm văn bản tác động lên bàn tay

**Can thiệp trên quỹ đạo thật.** Mỗi tập lấy 96 clip official dev, V3 giữ sampler năm Euler, CFG 1 và temperature theo báo cáo. Tại một bước, giữ đúng latent, thời lượng dự đoán và Gaussian của caption gốc. Chỉ thay caption tại bước đó. So cả dự báo pose đích $\hat z_1$ trên state cố định và rollout thực dùng lại caption đúng ở các bước tiếp theo. Cả hai dự đoán chấm với cùng phép căn vai/khuỷu từ rollout chuẩn. Caption thay được chọn có từ hoặc bigram chung nhiều nhất trong tối đa 24 câu có thời lượng dự đoán gần nhất. Các câu khác caption và, khi có nhãn, khác tập gloss. Mức giao token/bigram trung bình chỉ **0,028 / 0,211 / 0,160** theo thứ tự CSL/Phoenix/How2Sign. Đây là đối chứng gần nhất trong pool, chưa cô lập một thay đổi ngữ nghĩa. [Mã can thiệp](../../../configs/experiments/morae_slp/probe_v3_caption_time.py).

| Can thiệp một bước | CSL, Δ góc cổ tay | Phoenix, Δ góc cổ tay | How2Sign, Δ góc cổ tay |
|---|---:|---:|---:|
| $t=0$ | +12,014° [9,362; 14,536] | +3,804° [2,306; 5,377] | +1,146° [0,507; 1,821] |
| $t=0,2$ | +5,033° [3,435; 6,557] | +1,388° [0,403; 2,456] | +0,536° [0,075; 1,053] |
| $t=0,4$ | +0,026° | +0,030° | +0,037° |
| $t=0,6$ | −0,004° | −0,093° | −0,002° |
| $t=0,8$ | −0,006° | −0,045° | +0,002° |

Các giá trị là chênh độ lệch trung bình của hai hướng cổ tay toàn cục so với tham chiếu trên **output cuối**. Ở $t=0$, MSE ngón tăng **0,2495** trên CSL và **0,0793** trên Phoenix, cả hai CI dương theo bootstrap theo câu. How2Sign tăng **0,0170**, CI **[−0,0024; 0,0378]**. Không suy mức độ sử dụng text theo khác biệt số tuyệt đối nếu checkpoint, số từ, phân phối caption và pool đối chứng khác nhau. Từ $t=0,4$, hiệu ứng bước đơn nhìn chung thấp. Có thể có tương tác giữa hai bước, hoặc mô hình giữ thông tin caption từ bước trước trong latent. [CSL](../../../outputs/morae_slp/handshape_condition/v3_caption_time_csl/summary.json) · [Phoenix](../../../outputs/morae_slp/handshape_condition/v3_caption_time_phoenix/summary.json) · [How2Sign](../../../outputs/morae_slp/handshape_condition/v3_caption_time_how2sign/summary.json).

**Kiểm tra bằng dịch ngược.** Trên CSL, đổi caption tại $t=0$ làm BLEU-4 nội bộ giảm **4,163 → 1,334**, và biên ghép caption đối xứng giảm **1,952 → 0,919**. Tại $t=0,2$, các chỉ số còn **2,427 và 1,297**. Đổi caption ở bước cuối có biên **1,945**, gần nhánh gốc. BLEU-4 ở các bước cuối có thể tăng nhẹ dù nội dung thay đổi ít. Kết hợp ảnh hưởng hình học với biên ghép phù hợp hơn việc dùng một thước đo. Điểm văn bản không đo trực tiếp cue hình ngón. [BT cùng cohort](../../../outputs/morae_slp/handshape_condition/v3_caption_time_csl/backtranslation.json).

**Phản biện thiết kế.** Tác động khi bỏ hoặc thay text ở bước sớm chưa chứng minh tăng hệ số CFG ở bước đó đem lại gain. Limited interval guidance đã chứng minh cần đối chiếu theo noise interval trong sinh ảnh. Dùng nhánh CFG sớm, giữa và muộn, mỗi nhánh đúng bảy lần gọi DiT, so với V3 năm lần gọi và CFG mọi bước mười lần gọi. Đối chứng giữa thực nghiệm cần giữ length/nhiễu gốc. Về kiến trúc, thử một đầu dự báo cập nhật endpoint gắn vào đúng một bước. So cùng đầu ở bước đầu và bước muộn, giữ V3 đóng băng. Một nhánh phụ dùng chênh feature của teacher Sign-JEPA khi giữ hay che tay để đưa biểu diễn học được vào loss. Nhánh này phải tốt hơn đối chứng hình học ở cùng bước. [Limited Interval Guidance](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dd540e1c8d26687d56d296e64d35949f-Abstract-Conference.html) · [Self-Flow](https://arxiv.org/html/2603.06507v1) · [Mã CFG](../../../configs/experiments/morae_slp/pilot_v3_guidance_window.py) · [Mã endpoint adapter](../../../configs/experiments/morae_slp/pilot_v3_cue_bridge.py).

**Đối chứng một vị trí gloss.** Trên toàn bộ dev Phoenix có 13 cạnh khác đúng một vị trí trong chuỗi gloss cùng độ dài. Sau khi bỏ các ID lặp chỉ còn bảy cặp. Trong mỗi cặp tráo hai chiều, bootstrap theo cặp. Đổi caption ở $t=0$ làm góc cổ tay trên output cuối tăng **5,477°** [1,854; 8,927], nhưng chênh MSE hình ngón chứa 0. Dataset CSL không có cặp nào thỏa điều kiện này. Không nên coi một vị trí gloss là cặp tối thiểu về handshape khi chưa xác nhận hai dấu chỉ khác hình ngón. [Audit Phoenix](../../../outputs/morae_slp/handshape_condition/v3_caption_time_lexical_phoenix/summary.json).

| Cửa sổ CFG 1,5, 96 clip/tập | Lần gọi DiT | CSL JPE tay ↓ | CSL PA tay ↓ | CSL BLEU-4 nội bộ ↑ | Phoenix JPE tay ↓ | Phoenix PA tay ↓ |
|---|---:|---:|---:|---:|---:|---:|
| V3 | 5 | 7,835 | 1,436 | 4,163 | 6,985 | 1,360 |
| Sớm $t=0;0,2$ | 7 | 7,864 | 1,438 | 4,832 | 6,957 | 1,365 |
| Giữa $t=0,2;0,4$ | 7 | 7,806 | 1,429 | 4,927 | 6,946 | 1,360 |
| Muộn $t=0,6;0,8$ | 7 | 7,836 | 1,436 | 4,665 | 6,973 | 1,359 |
| Mọi bước | 10 | 7,863 | 1,437 | 5,644 | 6,938 | 1,364 |

Trên CSL, CFG sớm tăng biên ghép caption từ 1,952 lên 2,139, so 2,053 giữa và 1,953 muộn. Cửa sổ giữa thay đổi JPE khoảng **−0,029** và **−0,042** ở CSL/Phoenix. Hiệu số hình học dưới 1% và không chứng minh một cách đặt CFG tốt hơn về cả tay, thân và ngữ nghĩa. Báo tách số lần gọi DiT thay vì gọi các nhánh CFG là cùng chi phí V3. [CSL](../../../outputs/morae_slp/handshape_condition/v3_guidance_window_csl/summary.json) · [BT CSL](../../../outputs/morae_slp/handshape_condition/v3_guidance_window_csl/backtranslation.json) · [Phoenix](../../../outputs/morae_slp/handshape_condition/v3_guidance_window_phoenix/summary.json).

Phoenix có xu hướng biên caption tương tự tại seed 0. Biên gốc 0,896, sớm 1,036, giữa 0,992 và muộn 0,912. Tuy nhiên chrF ở sớm/giữa đều giảm so với gốc. Ở How2Sign, nhánh đổi caption tại $t=0$ làm biên giảm **0,0839 → 0,0179**, nhưng BLEU-4 nhích lên (0,787 → 0,843). Biên của pose thật là 0,398 và pose tĩnh 0,002. Số tuyệt đối và thứ hạng BLEU khác giữa các tập. Không dùng đối chiếu bộ chấm nội bộ để suy khoảng cách với điểm paper. [BT Phoenix](../../../outputs/morae_slp/handshape_condition/v3_guidance_window_phoenix/backtranslation.json) · [BT How2Sign](../../../outputs/morae_slp/handshape_condition/v3_caption_time_how2sign/backtranslation.json).

Giữ cùng checkpoint và 96 clip CSL, đổi seed Gaussian từ 0 sang 1. Biên ghép caption từ **1,912** ở V3 lên **2,088** khi CFG sớm, **1,988** ở giữa và **1,923** khi CFG muộn. JPE tay tại seed 1 là **7,810 / 7,804 / 7,782 / 7,807** theo cùng thứ tự gốc/sớm/giữa/muộn. Thứ hạng theo biên được lặp lại ở hai seed nhiễu, còn khác biệt hình học nhỏ. Đây là nhiều lần lấy mẫu trên một checkpoint, chưa kiểm tra độ ổn định khi huấn luyện lại hoặc trên tập mới. [Hình học CSL seed 1](../../../outputs/morae_slp/handshape_condition/v3_guidance_window_csl_seed1/summary.json) · [BT CSL seed 1](../../../outputs/morae_slp/handshape_condition/v3_guidance_window_csl_seed1/backtranslation.json).

### Thử đưa cue tay trực tiếp vào bước flow

Thử một adapter temporal CNN đọc $z_t$, endpoint chuẩn $\hat z_1$ và pooled text, dự báo $\delta$ trong bán kính RMS latent 0,30. Áp dụng tại một bước duy nhất bằng $v'_t=v_t+\delta/(1-t)$. Sau đó các bước kế tiếp dùng trường V3 với caption đúng. Train chỉ adapter bằng 1.800 rollout tái sinh từ train của checkpoint V3, căn target bằng vai/khuỷu của output cuối. Tối ưu hình học tại endpoint đã decode. Các nhánh sớm/muộn có cùng tham số và số lần gọi. Mức thay đổi state bị nhân bởi $\Delta t/(1-t)$, nên cùng giới hạn RMS endpoint chưa khớp độ lớn can thiệp vào state. So sớm hình học với sớm + teacher sẽ kiểm tra liệu tín hiệu biểu diễn thêm giá trị ở cùng vị trí can thiệp.

Teacher nhánh phụ là encoder Sign-JEPA của checkpoint AE, đóng băng toàn bộ. Gọi $\Phi_\text{tay}(x)=H(x)-H(M_\text{tay}x)$, với $M_\text{tay}$ đặt nhóm cổ tay và ngón về 0 trong tọa độ chuẩn hóa. Loss $\|\Phi_\text{tay}(\hat x_1)-\Phi_\text{tay}(x_1)\|^2$ dùng phần feature phụ thuộc khi nhìn/che tay. Dùng stop-gradient cho nhánh che tay của dự đoán để chỉ backprop qua view đầy đủ. Cả hai statistic có thể chứa phương sai động học và thay đổi ngoài tay qua attention. Đây là **đối chứng dùng đặc trưng teacher**, chưa phải bằng chứng teacher học được cue ngôn ngữ. Không thêm teacher lúc sinh. So rollout 5 DiT + một adapter với 5 DiT gốc, đồng thời báo chi phí riêng adapter. [Mã adapter và loss](../../../configs/experiments/morae_slp/pilot_v3_cue_bridge.py) · [Teacher Sign-JEPA](../jepa.py).

| Adapter, 72 clip CSL dev | JPE tay ↓ | PA tay ↓ | JPE thân ↓ | Tốc độ tay / GT | BLEU-4 nội bộ ↑ | Biên ghép caption ↑ |
|---|---:|---:|---:|---:|---:|---:|
| V3 5 bước | 8,272 | 1,475 | 6,183 | 0,627 | 3,567 | 1,933 |
| Hình học ở bước sớm | 8,249 | 1,463 | 6,119 | 0,614 | 4,477 | 1,950 |
| Hình học ở bước muộn | 8,205 | 1,442 | 6,078 | 0,581 | 3,912 | 1,902 |
| Hình học + teacher ở bước sớm | 8,250 | 1,467 | 6,108 | 0,618 | 3,439 | 1,945 |

Adapter muộn có cải thiện PA khoảng 2,2%, đồng thời tốc độ tay giảm 7,3%. So với gốc theo transcript, khoảng tin cậy của Δ JPE tay là [−0,132; −0,005] và của Δ PA tay là [−0,041; −0,024]. Hai nhánh sớm chỉ thay đổi JPE khoảng 0,02 và CI chứa 0. Thêm teacher sớm chưa tốt hơn loss hình học sớm ở PA hoặc dịch ngược. Ba CI ghép cặp của chênh biên caption đều chứa 0. Chênh BLEU là thống kê corpus trên mẫu nhỏ, chưa có CI. Kết quả không đủ để nâng adapter này thành phương pháp chính. [Hình học và CI](../../../outputs/morae_slp/handshape_condition/v3_cue_bridge_csl/summary.json) · [BT và CI biên](../../../outputs/morae_slp/handshape_condition/v3_cue_bridge_csl/backtranslation.json).

**Điểm mới khả thi để thử.** Dạy trường sớm nhận ra **hiệu của cue** giữa hai hiện thực hóa có contrast lexical thật, giữ CFM đích gốc trên từng pose có thật. Biến auxiliary target là $\Phi(x_A)-\Phi(x_B)$, với cùng nguồn nhiễu và cùng $t$ sớm cho hai vế student. Có đối chứng dùng feature không mask tay, dự đoán tuyệt đối ở cùng số tham số và tráo teacher giữa cặp. Để chấm được hướng đổi, chỉ chọn các cặp đã xác nhận có thay đổi lexical phù hợp và đọc cue trên chính đoạn ký thay đổi. Cặp khác một gloss thuần túy là bước sàng lọc: train có **292 cặp disjoint** Phoenix (264 loại thay khác nhau) và **114** CSL (43 loại), nhưng dev chỉ có **7 và 0**. How2Sign tại chỗ thiếu gloss. Do đó có thể dùng Phoenix cho kiểm tra prototype đã kiểm soát, song không đủ cơ sở để biến phép thế gloss tự động thành benchmark nhiều ngôn ngữ. Cần mở rộng tập contrast bằng dữ liệu và người ký xác nhận trước khi train lớn. Phép thử này nhắm vào chênh điều kiện trong trường V3, khác câu hỏi liệu một biểu diễn tay tốt giúp fit endpoint nói chung. [Feasibility theo split](../../../outputs/morae_slp/handshape_condition/v3_lexical_pair_feasibility.json) · [SignTok](https://arxiv.org/html/2611.23944v2) · [HandMDM](https://openaccess.thecvf.com/content/CVPR2026/papers/Bensabath_Text-Driven_3D_Hand_Motion_Generation_from_Sign_Language_Data_CVPR_2026_paper.pdf).

## Tín hiệu lexical theo thời gian

**Câu hỏi.** Khi hai video có cùng chuỗi gloss ngoại trừ một vị trí, liệu phần ngón tay quanh vị trí đó có phân biệt được hai gloss sau khi lấy vị trí từ chuyển động thân và cổ tay? Tách riêng câu hỏi này khỏi độ chính xác biên của dấu và khỏi chất lượng mô hình sinh.

Chia official train thành hai fold sao cho các clip nối với nhau bởi transcript hoặc chuỗi gloss vào cùng fold. Huấn luyện các CNN-CTC trên fold đối diện, dùng 2.500 update mỗi fold và resample poses về 61 frame. Mỗi mô hình nhìn một trong ba view là tất cả, thân/cổ tay/mặt không có ngón, hoặc chỉ 90 chiều rotvec ngón. Chỉ xét cặp có cả hai gloss bị thay xuất hiện ít nhất ba lần trong các fold dùng để fit bộ đọc. Tính posterior của **lần xuất hiện theo chỉ số** trong chuỗi bằng forward–backward CTC. Với từng clip, cộng posterior của hai phiên bản transcript tại vị trí thay rồi chuẩn hóa theo frame. Cách này dùng hai giả thuyết cho cùng một cửa sổ. Khi chấm, lấy trung bình biên logit giữa ghép đúng và ghép chéo theo hai chiều. CTC làm weak forced alignment được dùng từ Sign Language Transformers và CVT-SLR. Phép đọc chéo theo view này kiểm tra vị trí tìm bằng một nhóm kênh có còn hữu ích khi nhóm kênh còn lại mới được thấy. [Sign Language Transformers](https://arxiv.org/abs/2003.13830) · [CVT-SLR](https://openaccess.thecvf.com/content/CVPR2023/papers/Zheng_CVT-SLR_Contrastive_Visual-Textual_Transformation_for_Sign_Language_Recognition_With_Variational_CVPR_2023_paper.pdf) · [Mã thí nghiệm](../../../configs/experiments/morae_slp/probe_lexical_alignment.py) · [Kiểm thử CTC](../../../tests/morae_slp/test_gloss_posterior.py).

| Căn thân và cổ tay, đọc ngón | Cặp | Biên CTC theo đoạn | Chia đều clip theo vị trí gloss | Cửa sổ dịch 1/3 clip | Δ so chia đều, CI 95% |
|---|---:|---:|---:|---:|---:|
| Phoenix train ngoài fold | 254 | 8,52 | 7,45 | 1,50 | +1,06 [0,45, 1,66] |
| CSL train ngoài fold | 114 | 8,92 | 7,54 | 1,87 | +1,38 [0,74, 2,03] |
| Phoenix dev, model 0 | 7 | 4,35 | 3,74 | 1,28 | +0,61 [−2,31, 4,73] |
| Phoenix dev, model 1 | 6 | 3,76 | 5,08 | −0,68 | −1,32 [−5,47, 3,66] |

Đổi chiều sang lấy vị trí từ ngón và chấm thân/cổ tay tăng biên trên train Phoenix và CSL lần lượt **0,82** [0,23, 1,42] và **1,17** [0,44, 1,98] so với chia đều. Bộ CTC nhìn tất cả kênh có WER dev **57,3–57,9%** Phoenix và **54,7–54,9%** CSL. Với mô hình dùng cùng view để căn và chấm, posterior tăng biên nhiều hơn, một phần có thể do chọn nơi bộ đọc đó đã tự tin. Hai nhánh dev trên Phoenix dùng lại phần lớn các cặp và không phải hai lần lặp độc lập. Cặp khác một gloss vẫn có thể khác signer, thời lượng, những dấu xung quanh hoặc biểu cảm khuôn mặt. Ngay cả view ngón cũng có thể phản ánh coarticulation và các đặc trưng signer. Kết quả hỗ trợ một weak label train. Dữ liệu dev hiện chưa xác nhận rằng nó tìm đúng biên của dấu hoặc cô lập được handshape. [Phoenix cross-view](../../../outputs/morae_slp/lexical_bridge/phoenix/cross_view.json) · [CSL cross-view](../../../outputs/morae_slp/lexical_bridge/csl/cross_view.json) · [Phoenix WER](../../../outputs/morae_slp/lexical_bridge/phoenix/summary.json) · [CSL WER](../../../outputs/morae_slp/lexical_bridge/csl/summary.json) · [Read and Attend](https://openaccess.thecvf.com/content/CVPR2021/papers/Varol_Read_and_Attend_Temporal_Localisation_in_Sign_Language_Videos_CVPR_2021_paper.pdf).

**Audit bằng video.** RWTH phát hành nhãn theo frame từ CNN-LSTM-HMM đa luồng. Đối chiếu ID ảnh bằng file pose gốc cho cả 508 clip ứng viên, áp lại quy tắc crop MaDiS và giữ 294 clip có đúng chuỗi gloss sau khi bỏ trạng thái chuyển tiếp. Posterior pose đặt **74,52%** mass trong vùng RGB-HMM. Đối chứng chia đều đạt **74,48%**, còn cửa sổ dịch đạt **13,38%**. Δ pose so chia đều **+0,04 điểm phần trăm** [−3,76, +3,94], bootstrap theo cặp. Tâm cửa sổ pose lệch **4,12 frame gốc** so với **3,30** của cửa sổ chia đều, Δ **+0,81** [0,33, 1,29]. Bộ căn pose tìm bằng chứng hữu ích cho bộ đọc ngón trên train, nhưng ưu thế đó chưa chuyển thành độ chính xác thời gian tốt hơn theo phép đối chiếu này. Nhãn RGB-HMM tự động, và phân tích chỉ giữ các clip có thể nối chắc với transcript. [Kết quả nối theo frame](../../../outputs/morae_slp/lexical_bridge/phoenix/rwth_indexed_audit.json) · [Mã audit](../../../configs/experiments/morae_slp/audit_rwth_gloss_alignment.py) · [Kho chính thức RWTH](https://www-i6.informatik.rwth-aachen.de/ftp/pub/rwth-phoenix/2016/) · [Koller et al., TPAMI](https://publications.rwth-aachen.de/record/761009/).

**Nguồn cặp tiếp theo.** Đối chiếu archive RWTH với trường `pami0` trong metadata SOKE cho kết quả khớp toàn bộ 7.092 clip train và 516/519 clip dev có mặt trong archive. Lọc theo chuỗi gloss trùng khớp và tối thiểu ba frame có pose trên từng lần xuất hiện. Ghép hai đoạn cùng signer có dấu liền trước và liền sau giống nhau, trung tâm khác nhau, mỗi clip chỉ dùng một lần. Thu được **556 cặp train, 14 cặp dev**. Khi yêu cầu hai dấu giống nhau mỗi phía còn **67 train, 1 dev**. Nếu dùng quy tắc bán kính một và cho phép khác signer thì có **827 train, 30 dev**. Đây là cận dưới theo phép ghép tham lam, và phần xa hơn của hai câu có thể khác. Có đủ anchor để so biến thiên của một dấu qua các ngữ cảnh trên train Phoenix. Đánh giá xác nhận vẫn cần nhiều cặp dev/test có kiểm soát hơn. [Số lượng và quy tắc](../../../outputs/morae_slp/lexical_bridge/phoenix/rwth_cohort_feasibility.json) · [Mã tạo cohort](../../../configs/experiments/morae_slp/audit_rwth_lexical_cohorts.py).

### Khả năng đọc gloss trên pose thật và pose sinh

Để tăng số quan sát dev, xét mọi lần xuất hiện có hai dấu lân cận, giữ các gloss thay thế từng xuất hiện trong cùng ngữ cảnh train. Dùng 5–24 prototype train cân bằng theo lớp, loại **cùng signer và cùng cặp dấu lân cận** của mẫu dev khỏi gallery. Với mỗi mục từ tính trung bình chuỗi trên lưới 12 frame theo RGB-HMM. Dùng khoảng cách MSE tới prototype và đo top-1 trên **402 vùng từ 140 clip**, với xác suất đoán đều trung bình 32,8%. Các phép đọc trên cùng vùng dùng cùng tập lựa chọn. Cửa sổ chia theo vị trí gloss và cửa sổ sai đều giữ cùng số frame với span RGB-HMM. Cửa sổ sai không chồng lên span. [Kết quả](../../../outputs/morae_slp/lexical_bridge/phoenix/rwth_window_generation.json) · [Mã đọc prototype](../../../configs/experiments/morae_slp/probe_rwth_window_readout.py).

| Kênh đọc | Pose thật, RGB-HMM | Pose thật, chia đều | Pose thật, cửa sổ sai | V3, cùng tiến độ | V3, căn vai/khuỷu |
|---|---:|---:|---:|---:|---:|
| Thân, cổ tay và mặt | 71,1% | 50,7% | 30,8% | 50,5% | 56,2% |
| Chỉ ngón | 74,1% | 57,5% | 30,1% | 50,2% | 56,0% |
| Tất cả | 80,1% | 60,9% | 26,9% | 55,7% | 61,9% |

Đọc tất cả các kênh theo span RGB-HMM tăng **19,2 điểm phần trăm** [14,3, 24,1] so với lấy giữa slot đều. Khi chấm archive V3 PHOENIX đã lưu, phép warp đơn điệu dựa trên vai/khuỷu tăng điểm **6,2** [1,6, 11,0] so với dùng cùng tiến độ chuẩn hóa, còn cách pose thật **18,2** điểm [11,8, 24,2]. CI bootstrap theo clip. Chênh của chỉ ngón so với thân trên pose thật có CI chứa 0. Warp dùng pose thật tại thời điểm đánh giá nên đây là phép phân tích lỗi. Phần chênh còn lại có thể do chi tiết động tác, lỗi căn chưa giải quyết hoặc độ lệch miền giữa pose sinh và prototype. Kết quả cho một đại lượng dev liên hệ được với chất lượng dấu cục bộ, với nhãn forced alignment và hard candidates theo train. Tổng quát hóa sang ngôn ngữ khác và tính đúng theo người ký cần kiểm chứng riêng.

### Dự đoán chênh lệch cục bộ ở bước đầu

Hai nhánh của mỗi cặp dùng **cùng tensor Gaussian, cùng số frame dự đoán và $t=0$**. Với V3 đóng băng, CNN adapter can thiệp một lần vào endpoint $\hat z_1$ theo giới hạn RMS như thí nghiệm trước. Căn mỗi pose thật và endpoint đã giải mã về tiến độ chuẩn hóa $s$ trên lưới 61 frame. Đặt $M_w(x)=\sum_s w_s x_{s,24:120}$, giữ cả cổ tay và ngón. Huấn luyện bằng loss hình học từng endpoint và một loss phụ trên cặp.

$$
\mathcal L_{\mathrm{pair}} =
\big\| [M_{w_A}(\hat x_A) - M_{w_B}(\hat x_B)] -
       [M_{w_A}(x_A) - M_{w_B}(x_B)] \big\|_2^2.
$$

Các arm học cùng 800 update với 8 cặp mỗi batch, seed và kiến trúc chung. So loss hình học với loss thêm chênh lệch cục bộ ở cửa sổ căn đúng hoặc cửa sổ dịch vòng một phần ba clip. Khi sinh từ caption đơn, adapter không nhìn gloss, cửa sổ hay phiên bản caption thứ hai. Báo số lần gọi DiT là 5 cho mỗi arm, với một CNN nhỏ bổ sung cho các arm được huấn luyện. Train chỉ dùng đúng 254 và 114 cặp đã lọc. Cohort hình học giữ 96 ID ngẫu nhiên/corpus. Cohort lexical Phoenix dùng cùng Gaussian và duration trong cặp, dùng pose thật xác định cửa sổ và bộ CTC ngón riêng để chấm output. Với bảy cặp, chỉ dùng cohort lexical cho kiểm tra cơ chế; các giá trị không phải Direct Assessment. [Mã pilot](../../../configs/experiments/morae_slp/pilot_paired_endpoint.py).

Sai số bình phương của hiệu có thể được viết là $\|e_A-e_B\|^2=\|e_A\|^2+\|e_B\|^2-2\langle e_A,e_B\rangle$, với $e$ là lỗi đã đọc trong cửa sổ. Do đó, gain của loss này có thể đến từ reweighting lỗi của từng pose hoặc từ hạng tương quan. Arm dịch cửa sổ kiểm tra xem vị trí có ích. Để tách đúng hạng tương quan cần thêm arm **cùng cửa sổ, hai loss tuyệt đối độc lập**. Với một pose ở mỗi vế, cặp chỉ cho một mẫu của chênh lệch điều kiện. Gaussian dùng chung là phép kiểm soát trong sinh, chưa xác định cách hai hiện thực hóa thật sẽ thay đổi nếu cùng một người chỉ đổi một dấu. Làm nhỏ MSE của hiệu cũng có thể làm mất biến thiên hợp lệ.

| Pilot 96 clip dev mỗi tập | Phoenix JPE / PA tay ↓ | Phoenix BLEU-4 nội bộ ↑ | CSL JPE / PA tay ↓ | CSL BLEU-4 nội bộ ↑ |
|---|---:|---:|---:|---:|
| V3 | 7,235 / 1,387 | 11,784 | 8,286 / 1,477 | 6,083 |
| Endpoint độc lập | 7,205 / 1,384 | 11,945 | 8,255 / 1,480 | 6,086 |
| Hiệu cặp, cửa sổ dịch | 7,185 / 1,380 | 11,953 | 8,272 / 1,480 | 5,799 |
| Hiệu cặp, cửa sổ căn | 7,180 / 1,384 | 11,428 | 8,290 / 1,468 | 6,049 |

Hiệu cặp ở cửa sổ căn hạ JPE tay Phoenix **0,76%**, Δ bootstrap theo transcript [−0,116, −0,001]. Arm dịch cách khoảng 0,005 JPE và đạt PA thấp hơn. Arm căn cũng hạ tốc độ tay từ **0,752 xuống 0,740** Phoenix và **0,626 xuống 0,615** CSL. Trên bảy/sáu cặp lexical Phoenix, biên CTC ngón của nhánh căn đổi **−0,60/−0,04** với cả hai CI chứa 0. Sai số hình học của chênh lệch tay tăng **+0,086/+0,076**, và cosine giảm **−0,031/−0,046** trên cohort thăm dò. Với scorer dịch ngược độc lập, Δ biên ghép caption là **−0,026** [−0,072, 0,016] Phoenix và **−0,013** [−0,079, 0,052] CSL. Cả hai bộ chấm nội bộ cho pose V3 BLEU-4 nhỉnh hơn pose thật ở 96 clip. Vì vậy, dùng BT như phép kiểm tra phụ giữa các arm trên cùng cohort. Kết quả dừng mở rộng CNN adapter và loss hiệu trung bình tay ở riêng $t=0$. [Phoenix hình học và lexical](../../../outputs/morae_slp/lexical_bridge/paired_phoenix/summary.json) · [CSL hình học](../../../outputs/morae_slp/lexical_bridge/paired_csl/summary.json) · [BT Phoenix](../../../outputs/morae_slp/lexical_bridge/paired_phoenix/backtranslation.json) · [BT CSL](../../../outputs/morae_slp/lexical_bridge/paired_csl/backtranslation.json).

### Tiêu chí cho phương pháp chính

**Câu hỏi paper có thể kiểm định.** Có thể học thay đổi tối thiểu đủ để người ký nhận ra mục từ thay thế trong câu, đồng thời bảo toàn các dấu chung, tốc độ và những tiếp xúc quan trọng? Đo thay đổi **trên output sau tích phân** và trên video nguồn đã được kiểm chứng. Tách nhóm giữ nguyên signer/ngữ cảnh và nhóm giữ ngoài signer hoặc kiểu thay dấu để kiểm tra tổng quát hóa. Dùng cửa sổ chỉnh tay rộng đến vùng chuyển tiếp hợp lý thay vì bắt support cứng ở một biên duy nhất. [Phonological Organization of Sign Languages](https://pmc.ncbi.nlm.nih.gov/articles/PMC3608481/) · [MotionFix](https://arxiv.org/abs/2408.00712).

**Kiến trúc ứng viên.** Trước tiên kiểm tra liệu biểu diễn cửa sổ có tổng quát hóa qua signer/ngữ cảnh, bằng cách dùng lần thực hiện cùng gloss làm cặp dương và gloss khác trong cùng signer/ngữ cảnh làm cặp khó. So trực tiếp hướng bàn tay trong cùng hệ tọa độ, ngón cục bộ, tiếp xúc tay–thân/tay–tay, đặc trưng CTC và predictor kiểu JEPA. Teacher kiểu JEPA nhìn đoạn ký đã căn. Student nhìn đoạn bị che và văn bản. Kiểm tra cả phiên bản giữ caption, tráo caption và chỉ nhìn hai dấu lân cận. Đọc điểm phân biệt, độ phân tán trong cùng mục từ và khả năng khôi phục động học trước khi đưa teacher vào flow.

Nếu gia tăng về thông tin duy trì ở ngoài signer và ngoài ngữ cảnh, thử cùng CFM gốc với một DiT điều kiện hóa theo token và dự báo endpoint theo frame. Trên hai caption đối chứng đã xác nhận, giữ Gaussian và duration chung. Huấn luyện qua rollout vài bước bằng loss xếp hạng gloss ở vùng đã căn và loss tái tạo động học ngoài vùng chuyển tiếp. Dùng cùng kiến trúc từ đầu đến cuối để đo tác động lên mẫu sinh nói chung, và so trực tiếp với hai loss tuyệt đối độc lập ở cùng vị trí. Chạy arm teacher chỉ lúc huấn luyện. Cặp chỉ cùng hai dấu lân cận cho kiểm tra readout, vì khác biệt xa hơn trong câu có thể làm sai loss bảo toàn toàn chuỗi. Dùng cặp cả câu được xác nhận cho ràng buộc này. [Flow Matching](https://arxiv.org/abs/2210.02747) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [Self-Flow](https://proceedings.mlr.press/v306/chefer26a.html).

**Mức đóng góp cần chứng minh.** SignTok đã căn token văn bản với cửa sổ latent và đo hiệu quả lên sinh ký hiệu. Contrastive Flow Matching đã dùng tương phản trong trường vận tốc. MotionFix đã thu thập cặp chỉnh sửa motion. Điểm riêng cần chứng minh là độ chính xác của **thay từ có kiểm soát trong chuỗi ký liên tục** và khả năng bảo toàn ngữ cảnh dưới cùng nguồn flow. So SignTok hoặc một baseline word-window tương đương, cùng window loss độc lập, pair loss dịch và CFG cùng chi phí. Dùng bộ đọc ngoài miền huấn luyện auxiliary và một mẫu đánh giá mù của người ký cho tính đúng của dấu, độ tự nhiên và đoạn lân cận. Một candidate bài báo còn cần vượt ngưỡng hình học 3% ở dev trên ít nhất hai corpus rồi đối chiếu toàn bộ official test theo cùng protocol SignNMFlow. [SignTok](https://arxiv.org/html/2611.23944v2) · [Contrastive Flow Matching](https://openaccess.thecvf.com/content/ICCV2025/papers/Stoica_Contrastive_Flow_Matching_ICCV_2025_paper.pdf) · [MotionFix](https://arxiv.org/abs/2408.00712).

## Tách chọn dấu khỏi hiện thực hóa chuyển động

### Dự đoán đoạn bị che

Từ RGB-HMM, lấy **11.098** lần xuất hiện train và **794** dev có đủ ít nhất ba frame pose cho dấu trung tâm và hai dấu kề. Che toàn bộ dấu trung tâm. Mỗi phía chỉ giữ nửa xa trung tâm nhất của dấu kề và nội suy về tám frame. Các nhánh dùng cùng mBART đóng băng, cùng vị trí tương đối của dấu trong câu và cùng mạng dự đoán 12 frame pose. Huấn luyện với ngữ cảnh chuyển động và caption, mỗi nguồn bị bỏ độc lập với xác suất 0,18. So hồi quy pose và sai phân theo frame với hai nhánh có thêm loss dự đoán 96 chiều. Hai đích phụ lấy từ PCA trên pose hoặc PCA trên đặc trưng Sign-JEPA đóng băng. Với teacher, chia cửa sổ đích thành bốn khoảng để giữ thứ tự thời gian trước khi chiếu. Fit phép chiếu và chuẩn hóa chỉ từ train của fold.

Chia người ký dev thành hai nhóm và fit hai lần, mỗi lần bỏ cả nhóm người ký tương ứng khỏi train của predictor. Cũng bỏ cả clip train nếu nó trùng caption, trùng chuỗi gloss hoặc chứa đúng cặp dấu lân cận dùng làm điều kiện kiểm tra. Hai fold còn **3.077 và 3.197** lần xuất hiện train từ **709 và 700** clip. Sau khi yêu cầu đủ mẫu cho từng gloss trong gallery, còn **344 đoạn trên 132 clip dev**. Gallery của từng fold cũng qua cùng bộ lọc. Pretraining của checkpoint Sign-JEPA có thể từng thấy người ký bị giữ ngoài. Điều kiện giữ ngoài áp dụng cho predictor, PCA và gallery. [Chuẩn bị dữ liệu](../../../configs/experiments/morae_slp/probe_rwth_masked_prediction.py) · [Mã predictor](../../../configs/experiments/morae_slp/pilot_rwth_masked_targets.py) · [I-JEPA](https://arxiv.org/abs/2301.08243) · [V-JEPA 2.1](https://arxiv.org/abs/2603.14482).

| Đích huấn luyện | Caption + pose lân cận | Chỉ caption | Chỉ pose lân cận | Vị trí, cả hai nguồn đều bị bỏ |
|---|---:|---:|---:|---:|
| Hồi quy pose | 37,8% | 43,6% | 34,6% | 38,7% |
| Pose và PCA | 39,2% | 39,8% | 37,8% | 39,5% |
| Pose và Sign-JEPA | 36,6% | 40,1% | 33,1% | 39,8% |

Chấm top-1 ở pose dự đoán bằng gallery pose độc lập với loss teacher, trong tập ứng viên các gloss cạnh tranh cùng hai dấu lân cận. Cơ hội đều trung bình **33,8%**. Khi dùng cả hai nguồn, Δ của Sign-JEPA so với hồi quy pose là **−1,2 điểm phần trăm** với CI 95% **[−5,9, 3,6]**. So với PCA là **−2,6 [−7,5, 2,3]**. Với pose thật đã có sẵn, cùng bài nhận dạng đạt **79,4%** từ pose trực tiếp, **80,2%** từ PCA và **78,8%** từ đặc trưng Sign-JEPA đã chiếu. Hồi quy phục hồi RMS sai phân tay bằng **32%** pose thật khi có cả hai nguồn. Hai đích phụ nâng tỷ lệ đó lên **41%** và **39%**, nhưng chưa cải thiện nhận dạng đáng tin cậy. Thêm pose lân cận vào hồi quy làm giảm top-1 trung bình và giảm top-1 đọc tay **7,8 điểm [1,5, 14,3]** so với chỉ caption. Đây là bằng chứng về ba đích và một kiến trúc nhỏ trong phép thử che toàn dấu, với một seed fit mỗi fold. [Điểm và CI ghép cặp](../../../outputs/morae_slp/lexical_bridge/phoenix/masked/summary.json).

### Xếp hạng gloss thay vì dự đoán pose trung bình

Giữ bộ mã hóa điều kiện và lịch huấn luyện. Đổi đầu ra sang xác suất mục từ, dùng loss cross-entropy. Hai đối chứng thay classifier tự do bằng độ tương tự với **một hoặc bốn prototype chuyển động cố định** cho mỗi gloss, trên cùng PCA pose fit từ train. Loại gloss có dưới năm mẫu train. Bộ đọc giới hạn ứng viên chỉ dùng trong đánh giá. Khi tính toàn bộ từ vựng, không được cấp các mục thay thế, nhưng vị trí tương đối của dấu trong câu vẫn dùng từ annotation.

| Đọc chỉ caption và vị trí | Top-1 trong tập đối chứng (344 đoạn) | Top-1 toàn từ vựng (652 đoạn) | Top-5 toàn từ vựng |
|---|---:|---:|---:|
| Đầu phân loại | 60,8% | 24,1% | 49,1% |
| Một prototype | 56,4% | 22,9% | 48,9% |
| Bốn prototype | 57,6% | 26,5% | 50,5% |

Đầu phân loại tăng **17,2 điểm** [10,8, 23,5] trong tập đối chứng so với hồi quy pose từ cùng caption. Thêm pose lân cận làm giảm điểm của chính classifier **9,3** [3,9, 14,6]. Điểm khác giữa ba loại đầu ra còn phụ thuộc cách đặt bộ ứng viên. Có đủ bằng chứng để kiểm tra mục từ như điều kiện cho flow. Top-1 toàn từ vựng còn thấp để coi argmax là một chuỗi gloss đáng tin. [Mã xếp hạng](../../../configs/experiments/morae_slp/pilot_rwth_lexical_plan.py) · [Tổng hợp hai fold](../../../outputs/morae_slp/lexical_bridge/phoenix/masked/summary.json).

### Flow cục bộ với posterior của mục từ

Cùng kiến trúc Transformer ba block dự báo trường vận tốc trên pose 133D của đoạn trung tâm. Mỗi arm fit 2.500 update. Dùng nguồn chuẩn Gaussian, cùng caption, pose lân cận, thời lượng 12 frame chuẩn hóa và 5 bước Euler. Flow thứ nhất học trực tiếp từ caption và ngữ cảnh. Flow thứ hai còn nhìn vector trọng số mục từ, đôi khi bị bỏ hoặc làm mềm lúc train. Khi chấm, giữ nguyên trọng số mô hình thứ hai và truyền posterior từ caption, argmax, posterior của clip khác hoặc gloss đúng. Posterior và argmax được tính trên toàn từ vựng train của model, trước khi bộ đọc áp danh sách gloss đối chứng. Hai seed Gaussian trên mỗi fit ghép từng mẫu giữa các arm. Các CI bootstrap theo clip, trung bình qua hai seed lấy mẫu. [Mã flow](../../../configs/experiments/morae_slp/pilot_rwth_lexical_flow.py) · [Tổng hợp kết quả](../../../outputs/morae_slp/lexical_bridge/phoenix/masked/summary.json).

| Điều kiện đầu vào flow | Top-1 đọc dấu | Top-1 đọc chỉ tay | MSE tay chuẩn hóa ↓ | RMS sai phân tay / GT |
|---|---:|---:|---:|---:|
| Flow trực tiếp | 36,2% | 36,5% | 1,218 | 1,154 |
| Flow có nhánh gloss, bỏ điều kiện gloss | 35,6% | 34,3% | 1,231 | 1,181 |
| Posterior từ caption | 40,1% | 38,2% | 1,210 | 1,176 |
| Argmax từ caption | 41,1% | 40,7% | 1,229 | 1,165 |
| Posterior tráo clip | 34,7% | 33,7% | 1,241 | 1,180 |
| Gloss thật (oracle) | 65,3% | 64,5% | 1,110 | 1,149 |

Posterior tăng top-1 **3,9 điểm** [0,9, 7,0] so với flow trực tiếp và **5,4 điểm** [2,3, 8,5] so với posterior tráo. MSE tay giảm **2,5%** so với posterior tráo, còn hiệu với flow trực tiếp có CI chứa 0. Argmax tăng điểm nhận dạng trung bình hơn posterior khoảng một điểm, đồng thời có MSE cao hơn. Cùng flow, oracle đạt **+29,7 điểm** [26,0, 33,3] so với bỏ điều kiện gloss. RMS sai phân của các vùng sinh cao hơn pose thật, nên cần chấm hoạt động có chủ ý và jitter riêng ở quy mô cả câu. Đây là pilot sinh đoạn cục bộ với **vị trí gloss và pose hai dấu lân cận biết trước**. Tất cả nhánh chạy trên Phoenix dev và dùng gloss train. Lợi ích trên chuyển động cả câu và so với SignNMFlow vẫn cần đo.

### Kiến trúc cần kiểm tra trên chuỗi đầy đủ

Kết quả phân tách hai giới hạn có thể kiểm tra. Flow cục bộ chuyển được một phần thông tin của mục từ thành động tác. Bộ dự đoán caption đưa vào ít thông tin hơn oracle. Bước quyết định tiếp theo là dự đoán **phân phối trên mục từ và thời điểm** chỉ từ caption và thời lượng do mô hình dự đoán. So dự đoán trên lưới thời gian với text-to-gloss có dự báo duration rồi đưa cả hai vào cùng DiT. Có thể học từ RGB-HMM trên Phoenix và đo độ lệch miền trước khi áp dụng căn tự động ở CSL hoặc pseudo-gloss trên How2Sign. [SIGNER](https://taeryunglee.github.io/projects/signer/) · [MonoCL](https://github.com/VIPL-SLP/MonoCL).

Một ứng viên cụ thể là lấy mẫu một giả thuyết ngữ nghĩa-thời gian từ posterior rồi giữ nó xuyên suốt quá trình tích phân. Nếu $a$ gồm vị trí và độ dài dấu, mô hình hóa

$$
p(x\mid c) = \sum_{g,a} p_\theta(g,a\mid c)\,p_\phi(x\mid g,a,c).
$$

CFM học thành phần thứ hai. Biên thực nghiệm vừa đo dùng trung bình embedding, không thực hiện tổng mixture này. Lấy mẫu theo giả thuyết giữ phân biệt các khả năng ở những đoạn mơ hồ. Phép thử cần so với argmax và trung bình embedding ở cùng NFE và độ dài dự đoán, rồi đo riêng vùng thay lexical và các đoạn chung dưới cùng Gaussian. Cần cùng recipe giữa mô hình train có plan và các đối chứng thường, kèm số lần gọi bộ lập plan và độ trễ. Điều kiện dừng là lợi ích chỉ còn dưới các mốc oracle, hoặc đổi nhầm dấu lân cận và làm xấu DTW-JPE/PA tay. So riêng với SIGNER đã có gloss và duration theo frame, FGDM đã dùng CTC giám sát ngữ nghĩa trong denoising, và SignTok đã căn text với cửa sổ latent. Việc dùng posterior hoặc thêm một loss ngữ nghĩa tự thân chưa đủ cho claim mới. Claim cần bằng chứng rằng phân phối nhiều giả thuyết giữ đúng dấu và bảo toàn phần không đổi, đồng thời cải thiện hình học trên benchmark cùng giao thức. [SIGNER](https://arxiv.org/abs/2506.07460v2) · [FGDM](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_Focal-General_Diffusion_Model_with_Semantic_Consistent_Guidance_for_Sign_Language_CVPR_2026_paper.html) · [SignTok](https://arxiv.org/html/2611.23944v2) · [SignFlow](https://doi.org/10.1145/3716553.3750765).

## Kế hoạch mục từ theo thời gian trên cả câu

### Kiểm tra khi chỉ có caption

Huấn luyện bộ giải mã tự hồi quy hai block trên **7.092 caption và chuỗi gloss train**, từ đặc trưng mBART của V3 đã đóng băng. Mỗi bước dự báo gloss tiếp theo và phân phối log-thời lượng của nó. Giám sát thời lượng chỉ ở **2.419 clip** có chuỗi match chính xác với RGB-HMM và timestamp đủ để áp lại crop MaDiS. Giữ từng chuỗi giả thuyết cùng các thời lượng của nó rồi chiếu lên lưới 61 mốc tiến độ. Normalize thời lượng dự báo trong mỗi câu. Khi sinh, tổng số frame đến từ duration head đóng băng của V3. Mô hình lập plan không dùng số dấu, nhãn gloss hay pose thật của mẫu dev. Gloss xuất hiện dưới ba lần train được gộp vào một lớp unknown. [Mã cache](../../../configs/experiments/morae_slp/prepare_rwth_timeline.py) · [Mã planner](../../../configs/experiments/morae_slp/fit_rwth_timeline.py) · [Kết quả dự đoán kế hoạch](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/planner/planner.json).

| Điều kiện lập plan | Khớp nhãn theo frame (185 clip dev có timing) |
|---|---:|
| Gloss dự đoán greedy, học thời lượng | 34,54% |
| Cùng gloss dự đoán, chia đều thời lượng | 33,03% |
| Gloss thật, học thời lượng | 67,88% |
| Gloss thật, chia đều thời lượng | 67,81% |
| Trung bình tỷ lệ khớp của tám giả thuyết sinh | 31,39% |
| Chọn được giả thuyết đúng riêng ở từng frame bằng oracle | 60,78% |

WER trên toàn bộ **519 dev** là **64,41%**, với **1,01%** reference token được ánh xạ thành unknown. Khi giữ đúng chuỗi gloss, độ dài học được hầu như bằng chia đều ở phép đo này. Hai lỗi dự đoán chuỗi và dự đoán ranh thời gian chưa độc lập hoàn toàn vì thời lượng phụ thuộc gloss. Tỷ lệ bất kỳ giả thuyết khớp tại frame là phép đo độ phủ, có thể dùng giả thuyết khác nhau ở hai frame liền nhau.

Khi chọn **một giả thuyết tốt nhất cho mỗi câu** bằng oracle, độ khớp là **47,21%**, thấp hơn mức 60,78% khi được đổi giả thuyết theo frame. Khi ít nhất sáu trong tám mẫu đồng ý ở một frame, nhóm đó bao phủ **37,66%** frame và nhãn được bỏ phiếu khớp **53,34%**. Khi cả tám cùng đồng ý, độ phủ còn **13,29%** và tỷ lệ khớp **64,80%**. Đây là chỉ số sau phân nhóm trên dev. Thử bỏ qua gợi ý ở vùng không chắc chắn cần đối chứng dịch vị trí của chính mask để giữ mức bao phủ.

| Nguồn chuỗi gloss từ caption | WER | Recall mục từ, bỏ thứ tự | Khớp frame | Nhãn thật xuất hiện đâu đó trong chuỗi dự đoán |
|---|---:|---:|---:|---:|
| Caption train gần nhất theo TF-IDF ký tự, chia đều | 86,21% | 38,05% | 21,73% | 49,84% |
| Planner hiện tại, học duration | 64,41% | 54,78% | 34,54% | 63,98% |
| Dự đoán do SignSparK phát hành, chia đều | 52,08% | 63,98% | 37,61% | 71,96% |

Tệp dự đoán SignSparK nối khớp đúng **519 ID**. Các chuỗi được ánh xạ về cùng từ vựng của pilot, với khoảng **4,75%** token dự đoán ngoài từ vựng. WER tự chấm này có cùng chuẩn hóa với hai hàng kia. Kết quả công bố của checkpoint SignSparK dùng chuẩn hóa khác. Khoảng chênh giữa recall mục từ trên câu và độ khớp frame là headroom hỗn hợp gồm thứ tự, thời lượng và các dấu thêm hoặc thiếu. Mô hình thêm thời lượng phải cải thiện trên đối chứng cùng đúng chuỗi gloss. [Số liệu và đối chứng](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/planner_audit.json) · [Mã audit](../../../configs/experiments/morae_slp/audit_rwth_timeline.py) · [Artifact SignSparK](https://huggingface.co/LionelLow/SignSparK_Retrieval).

### Fine-tune và đối chứng trên chuỗi đầy đủ

Hai arm khởi tạo cùng DiT V3, cache latent native 64D từ đúng codec và cùng calibration. Đóng băng mBART, codec và duration head. Cả hai fine-tune **1.250 update, batch 16**, bucket theo chiều dài, cùng caption dropout và cùng seed cho timestep, Gaussian và dữ liệu. Arm có điều kiện cục bộ thêm embedding mục từ, temporal convolution nhỏ và projection zero-init vào mỗi frame của DiT. Dùng cả plan dự đoán train, forced timing khi có và dropout điều kiện. Plan train được dự đoán từ chính planner đã fit trên train, một giới hạn về khớp phân phối với dev. Tại suy luận giữ cùng **5 NFE Euler, cùng nhiệt độ và cùng duration dự đoán** trên 519 clip. Đối chứng gồm direct fine-tune, một mô hình đã học điều kiện nhưng bỏ điều kiện lúc sinh, greedy, trung bình projection của tám plan, một plan đã lấy mẫu cố định hết rollout, tráo plan giữa các clip và oracle ở các clip có timing. Hai lần lấy mẫu plan giữ cùng Gaussian motion để đo biến thiên do plan. [Fine-tune và sampler](../../../configs/experiments/morae_slp/pilot_rwth_timeline_flow.py) · [Mã DiT](../dit.py).

| Arm trên 519 clip dev | JPE tay ↓ | PA tay ↓ | JPE thân ↓ | BLEU-4 nội bộ ↑ |
|---|---:|---:|---:|---:|
| V3 gốc | 6,903 | 1,345 | 5,178 | 12,483 |
| Fine-tune trực tiếp | 6,963 | 1,377 | 5,276 | 12,289 |
| Fine-tune có plan, bỏ plan | 6,966 | 1,377 | 5,279 | 12,274 |
| Trung bình tám plan | 6,965 | 1,377 | 5,277 | 12,503 |
| Một plan lấy mẫu, lần 1 | 6,966 | 1,376 | 5,277 | 12,529 |
| Greedy | 6,968 | 1,376 | 5,277 | — |
| Plan công bố của SignSparK | 6,962 | 1,376 | 5,276 | — |

Trung bình và lấy mẫu một plan trong pilot chưa đồng thời hạ JPE, PA hoặc cải thiện ổn định hai bộ đọc CTC so với V3. Việc dùng chuỗi từ SignSparK hạ WER ở **đầu lập kế hoạch** nhiều hơn thay duration, nhưng thay đổi JPE tay downstream ở mức khoảng một phần nghìn so với fine-tune trực tiếp. Mức tăng BLEU nội bộ 0,02–0,05 so với V3 cần thận trọng. Biên ghép caption trên 258 cặp gần như giống giữa trung bình plan và fine-tune trực tiếp, **0,810** ở cả hai, thấp hơn **0,853** của V3. BT và pose reader ở đây là những phép chấm dev nội bộ. [V3 và fine-tune](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/direct/summary.json) · [Các ghi nhận có plan](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/conditional_exact/summary.json) · [BT toàn dev](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/backtranslation.json).

Bootstrap ghép theo caption cho thấy fine-tune trực tiếp tăng JPE tay **+0,059 [0,019, 0,099]** và PA tay **+0,032 [0,025, 0,039]** so với V3. Hai lần lấy mẫu kế hoạch cho JPE tay **6,966** và **6,966**, còn trung bình cho **6,965**. Hai CI chênh so với trung bình đều chứa 0. So trung bình plan đúng clip với tráo clip, Δ tay là **−0,0016 [−0,0044, 0,0012]** JPE và **−0,00066 [−0,00117, −0,00017]** PA. Trên đúng **185 clip** có mốc, plan oracle giảm JPE tay **0,0106 [0,0032, 0,0222]** và PA tay **0,0022 [0,0011, 0,0033]** so với tắt plan trên cùng DiT. Mức giảm JPE oracle khoảng **0,19%** trên tập này. So sánh này cô lập tác động của embedding plan trong checkpoint, còn khác biệt V3–fine-tune bao gồm sức mạnh của việc tiếp tục tối ưu toàn DiT.

Đối chứng độ tin cậy chỉ dùng gợi ý ở các frame có ít nhất sáu trong tám giả thuyết đồng ý. Dịch mask một phần ba clip giữ mức bao phủ của từng clip. Với gợi ý nhân bốn, Δ JPE tay giữa mask đúng và mask dịch là **−0,0035 [−0,0082, 0,0010]**. So với fine-tune trực tiếp, Δ là **−0,0013 [−0,0065, 0,0040]**. Các phép thử này dùng cùng DiT và cùng 5 NFE. Ngưỡng lấy từ audit planner trên dev và hệ số nhân là can thiệp lúc suy luận, nên coi là thăm dò độ nhạy. Hiệu oracle toàn chuỗi và các đối chứng đều dưới ngưỡng mở rộng **3%** đã đặt. [Mọi cặp và các CI](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/comparison.json).

Để chấm trọn 519 clip qua nhiều arm, chuyển Procrustes sang CPU, giữ cùng SMPL-X, dồn forward kinematics tham chiếu về một lần và dùng DTW chính xác theo hàng. Đối chiếu sáu metric trên 12 clip trải đều theo manifest với đường chấm trước đó, sai lệch tuyệt đối lớn nhất **3,55 × 10⁻¹⁵**. Chạy lại arm có plan từ cùng seed sau khi lưu mốc null của lần chạy đầu. Dùng mốc null trong lần chạy lại cho đối chiếu oracle cùng trọng số. [Bộ chấm DTW](../../../src/slp/evaluation/metrics.py) · [Điều kiện kiểm thử DiT và timeline](../../../tests/morae_slp/test_timeline_condition.py).

### Can thiệp một mục từ trong kế hoạch

Trên **60 clip dev**, chọn mỗi clip một dấu có mục thay thế trong train với cùng hai dấu kề. Giữ caption, số frame, mọi vị trí còn lại của kế hoạch RGB-HMM và Gaussian. Đưa mục từ thay thế vào đúng slot hoặc vào cửa sổ cùng độ rộng nằm ngoài vùng đích và hai dấu kề. Đo chênh giữa logit của dấu thay thế và dấu gốc ở vùng đích trên pose đầu ra. Lặp với ba seed Gaussian và các bộ đọc độc lập train từ hai fold.

| Bộ đọc pose | Biên logit tăng thêm của can thiệp đúng chỗ so với dịch sai (CI 95%) |
|---|---:|
| Tất cả kênh, fold 0 | +0,296 [0,178, 0,447] |
| Tất cả kênh, fold 1 | +0,309 [0,179, 0,486] |
| Chỉ ngón, fold 0 | +0,320 [0,187, 0,492] |
| Chỉ ngón, fold 1 | +0,234 [0,109, 0,401] |

MSE tay chuẩn hóa do can thiệp là **0,00161** trong vùng đích và **0,000080** ở xa, giữa hai mẫu dùng cùng Gaussian và caption. Các tác động khá nhỏ trong đơn vị tuyệt đối. Tín hiệu cho thấy cơ chế có thể điều khiển **nơi** thay đổi và **hướng** thay đổi bằng một điều kiện lexical. Phép thử dùng kế hoạch bắt đầu từ nhãn thật, caption vẫn là caption gốc, và từ thay thế xác định từ cùng ngữ cảnh train. Việc đầu đọc tăng điểm chưa xác nhận người ký nhận ra mục thay thế hoặc câu sửa phù hợp về ngữ pháp. [Can thiệp ba seed và sáu bộ đọc](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/oracle_locality_multiview.json) · [Mã tạo đối chứng cửa sổ](../../../configs/experiments/morae_slp/probe_rwth_plan_locality.py).

### Giả thuyết về phân phối nhiều kế hoạch

Nếu chọn một kế hoạch $k=(g,a)$ rồi sinh, phân phối đích là mixture các conditional flow. Để dùng một trường marginal tương đương, trọng số mixture phải phụ thuộc vào trạng thái và thời điểm,

$$
v_\mathrm{mix}(z,t,c)=\sum_k
\frac{\pi_k(c)\,p^k_t(z\mid c)}{\sum_j\pi_j(c)\,p^j_t(z\mid c)}
\,v_k(z,t,c).
$$

Lấy trung bình embedding trước DiT dùng trọng số caption cố định và đi qua một hàm phi tuyến, nên chưa thực hiện phép lấy marginal này. So lấy mẫu kế hoạch giữ cố định trên đường đi với trung bình embedding làm thí nghiệm phân xử. Vấn đề khác với mixture of motion primitives theo frame trong Mixed SIGNals. SIGNER căn duration với một chuỗi gloss, còn SignSparK dùng keyframe truy hồi để giữ hình học. Đóng góp cần được chứng minh trên biến thiên ở cấp **cả chuỗi và dấu thay thế**, với SOKE DTW, đầu đọc lexical độc lập và chấm ngữ cảnh lân cận. [Flow Matching](https://arxiv.org/abs/2210.02747) · [Mixed SIGNals](https://openaccess.thecvf.com/content/ICCV2021/papers/Saunders_Mixed_SIGNals_Sign_Language_Production_via_a_Mixture_of_Motion_ICCV_2021_paper.pdf) · [SIGNER](https://arxiv.org/abs/2506.07460v2) · [SignSparK](https://arxiv.org/html/2603.10446v2).

Kết quả ưu tiên kiểm định tác động lên **hình học của dấu** trước khi mở rộng bộ lập plan. Dùng cùng một nhãn và cùng mốc oracle, so embedding gloss với điều kiện vật lý được tạo từ những lần ký khác trong train. Đọc riêng hướng lòng bàn tay, hình ngón và động học trong slot đích. Giữ đối chứng slot dịch, cùng target clock và pose lân cận. Phép kiểm tra oracle toàn chuỗi ở trên cho thấy tăng độ đúng nhãn đơn thuần chưa đủ giải thích khoảng cách hình học. Sau khi cơ chế vượt ngưỡng oracle trên hai corpus, mới đánh giá lấy mẫu đa giả thuyết từ caption như hệ thống hoàn chỉnh.

Nhánh kiểm tra corpus thứ hai có một nguồn khả thi. Annotation SignSparK CSL-Daily nối đúng **1.077/1.077 ID dev** theo manifest SOKE. Có **1.063** clip có gloss đúng thứ tự và mọi span nằm trong độ dài pose, trong đó **848** clip không chồng span. Chỉ **1.036** file pose đã pack bằng số frame trong metadata SOKE. Các độ dài thường gặp là **5, 9, 13 frame**, với overlap tới 13 frame. Các khoảng này đủ để đối chiếu mức độ phủ của vùng dấu sau kiểm tra frame mapping. Tần suất lượng tử hóa và khác biệt bản fitting cần được xác minh trước khi dùng chúng như biên thời gian chính xác. [Audit CSL-Daily](../../../outputs/morae_slp/lexical_bridge/phoenix/timeline/external/csl_timing_audit.json) · [Mã audit](../../../configs/experiments/morae_slp/audit_signspark_csl_timing.py) · [Schema và điều kiện sử dụng](https://huggingface.co/LionelLow/SignSparK_Retrieval).

## Mẫu hình học theo dấu và phân phối nguồn trên SO(3)

### Thử chuyển mẫu tay giữa người ký

Lấy pose từ split train, cắt các lần xuất hiện của gloss và lấy mẫu theo 12 mốc trong đoạn. So mỗi lần chuyển một mẫu đúng gloss và một mẫu sai gloss. Hai mẫu lấy từ **cùng một người ký khác người ký trong dev**, có cùng số dấu kề trùng với ngữ cảnh đích, loại caption và chuỗi gloss trùng hoàn toàn. Mẫu sai phải có ít nhất một dấu kề trùng và gloss của nó không xuất hiện trong câu đang sinh. Cả hai được xếp hạng bằng độ dài và pose vai–khuỷu từ V3. Pose thật của dev xác định nhãn, mốc thời gian và kết quả chấm. Donor chọn bằng pose đã sinh, không dùng target tay. Trên Phoenix dùng RGB-HMM với ID frame của fitting. Trên CSL chỉ giữ clip có cùng số frame với metadata SOKE, cùng chuỗi gloss và không chồng span trong annotation SignSparK. Việc khớp số frame chưa xác nhận hoàn toàn phép đồng bộ giữa hai bộ fitting.

Giữ thân V3, ghép hướng cổ tay từ donor qua hệ tọa độ của vai–khuỷu bên nhận. Hình ngón dùng 30 góc quay cục bộ với hand mean của rig SMPL-X. Trộn trên SO(3) theo cửa sổ sin bình phương và giữ RMS bước quay theo articulated group như nhau giữa đúng gloss, sai gloss, copy local và đảo tiến độ. Chuỗi ghép chỉ thay tay trong các đoạn đã chọn. Có **333 đoạn/96 clip Phoenix** và **342 đoạn/96 clip CSL**. Cặp yêu cầu hai dấu kề trùng chiếm 15/333 trên Phoenix và 4/342 trên CSL. Các cặp còn lại khớp một dấu kề. Vì vậy, so sánh điều kiện hóa một phần bối cảnh. [Mã chọn donor và chuyển khung](../../../configs/experiments/morae_slp/probe_articulated_donors.py) · [SignSparK Retrieval](https://huggingface.co/LionelLow/SignSparK_Retrieval) · [HandMDM](https://arxiv.org/abs/2508.15902).

| Corpus và arm | Hướng tay trong đoạn ↓ | Góc ngón trong đoạn ↓ | PA tay trong đoạn ↓ | DTW-JPE tay cả câu ↓ | DTW-PA tay cả câu ↓ |
|---|---:|---:|---:|---:|---:|
| Phoenix V3 | 54,35° | 24,26° | 1,434 cm | 5,759 | 1,148 |
| Phoenix đúng gloss, chuyển khung | 50,16° | 21,93° | 1,307 cm | 5,687 | 1,129 |
| Phoenix sai gloss, cùng chuyển khung | 52,16° | 22,89° | 1,380 cm | 5,707 | 1,145 |
| Phoenix đúng gloss, copy cổ tay local | 51,14° | 21,93° | 1,307 cm | 5,711 | 1,129 |
| Phoenix hướng và ngón thật, oracle | 35,08° | 15,73° | 0,968 cm | 5,133 | 1,029 |
| CSL V3 | 53,44° | 20,85° | 1,384 cm | 7,221 | 1,309 |
| CSL đúng gloss, chuyển khung | 48,07° | 18,53° | 1,231 cm | 7,103 | 1,277 |
| CSL sai gloss, cùng chuyển khung | 53,03° | 20,16° | 1,358 cm | 7,184 | 1,309 |
| CSL đúng gloss, copy cổ tay local | 49,22° | 18,53° | 1,231 cm | 7,138 | 1,277 |
| CSL hướng và ngón thật, oracle | 34,85° | 13,58° | 0,946 cm | 6,659 | 1,220 |

So đúng với sai gloss cùng người ký và cùng RMS cập nhật, giảm sai số hướng tay **2,00° [1,21, 2,79]** ở Phoenix và **4,90° [4,09, 5,73]** ở CSL. PA tay trong đoạn giảm **0,073 [0,053, 0,094] cm** và **0,127 [0,108, 0,146] cm**. Khoảng tin cậy bootstrap theo caption. Lợi thế DTW-JPE tay cả câu so với donor sai rõ ở CSL **−0,080 [−0,107, −0,053]**, còn Phoenix **−0,021 [−0,050, 0,008]**. Sai số hướng tay được lợi thêm từ chuyển cổ tay sang hệ tọa độ của người nhận. Đảo thứ tự frame của donor làm thay đổi các trung bình ít hơn việc đổi gloss. Điều đó gợi ý hình học chính có thể dễ chuyển hơn nhịp động tác. Ở CSL, sai số vận tốc trong vùng tăng từ **1,978 lên 2,275 cm/frame** ngay với donor đúng. [Phoenix](../../../outputs/morae_slp/articulated_donors/phoenix/scores.json) · [CSL](../../../outputs/morae_slp/articulated_donors/csl/scores.json).

### Mẫu đo thực nghiệm cho nguồn conditional flow

Mạng ba block chỉ dự báo trường vận tốc của hai hướng cổ tay trong hệ thân và 30 khớp ngón local. Các arm cùng thấy 12 frame vai–khuỷu, cùng gloss đích và hai dấu kề, cùng mẫu donor. Có **10.074** cặp train trên Phoenix và **12.000** trên CSL. Đổi giữa tâm quay pooled, trung bình từng gloss/từng pha loại chính người ký, hoặc từng donor. Các arm học 2.000 update cùng kiến trúc và scale nhiễu tiếp tuyến theo khớp. Đường tắt nhất trên SO(3) nâng qua quaternion có

$$
Q_t=\operatorname{Exp}_{Q_0}(t\,u),\qquad
\dot Q_t=\cos(t\|u\|)u-\|u\|\sin(t\|u\|)Q_0,\qquad
u=\log_{Q_0}(\mathrm{alignSign}(Q_1,Q_0)).
$$

Lấy một hoặc năm bước Euler trên đa tạp rồi trộn tay vào pose V3 trong cùng vùng. Arm `wrong_source_5` giữ nguyên embedding gloss và donor đúng trong bộ điều kiện, chỉ đổi tâm nguồn sang donor sai. Đây là kiểm tra khả năng trường sửa một nguồn sai. V3 vẫn chạy phía trước, nên cộng số lần gọi mạng local khi bàn về chi phí. [Mã thử nghiệm](../../../configs/experiments/morae_slp/pilot_articulated_source_flow.py) · [Kiểm tra đạo hàm và phép chuyển cổ tay](../../../tests/morae_slp/test_articulated_source_flow.py) · [Riemannian Flow Matching](https://arxiv.org/abs/2302.03660).

| Nguồn của CFM | Phoenix JPE / PA tay cả câu ↓ | Phoenix sai số vận tốc vùng đích ↓ | CSL JPE / PA tay cả câu ↓ | CSL sai số vận tốc vùng đích ↓ |
|---|---:|---:|---:|---:|
| V3 | 5,759 / 1,148 | 3,060 | 7,221 / 1,309 | 1,978 |
| Chuyển donor thẳng, cùng taper của pilot flow | 5,667 / 1,128 | 3,168 | 6,969 / 1,264 | 2,831 |
| Tâm pooled, 5 bước | 5,744 / 1,126 | 3,544 | 7,383 / 1,288 | 5,796 |
| Tâm gloss bỏ chính người ký, 5 bước | 5,786 / 1,122 | 4,133 | 7,314 / 1,273 | 5,823 |
| Tâm donor đúng, 5 bước | 5,825 / 1,123 | 4,205 | 7,326 / 1,284 | 6,073 |
| Tâm donor đúng, 1 bước | 5,787 / 1,116 | 4,089 | 7,317 / 1,282 | 6,035 |
| Tâm donor sai, 5 bước | 5,972 / 1,275 | 4,349 | 7,422 / 1,388 | 6,016 |

Sai số vận tốc trong bảng tính bằng cm/frame trên lưới đoạn đã căn. Tâm donor sai làm PA tăng rõ dù cung cấp bộ điều kiện đúng. Tâm donor đúng cũng chưa thắng ghép donor thẳng về JPE. Nguồn donor không mặc nhiên rút ngắn đường. Trên train, khoảng cách S³ trước khi cộng nhiễu của tâm pooled / tâm gloss / donor lần lượt là **0,205 / 0,171 / 0,209 rad** ở Phoenix và **0,235 / 0,146 / 0,156 rad** ở CSL. Khi donor và target là hai hiện thực hóa khác người, biến thiên giữa hai hiện thực hóa cộng vào độ dài đường. Điều kiện giữ ngoài người ký giúp so trạng thái này với prior gloss, và chưa có bằng chứng đưa một mẫu donor đơn lẻ tốt hơn prior đó trên toàn chuỗi. [Kết quả Phoenix](../../../outputs/morae_slp/articulated_source_flow/phoenix/scores.json) · [Kết quả CSL](../../../outputs/morae_slp/articulated_source_flow/csl/scores.json).

Việc chọn prior có điều kiện đã được nghiên cứu ở Better Source, Better Flow và các công trình trước đó. Việc thay đổi tương quan thời gian đồng thời giữ biên Gaussian cũng có tiền lệ trong sinh video. Phần cần kiểm định ở SLP là mức chuyển được của phần hình học giữ ổn định qua người ký, và thành phần theo thời gian thực sự thay đổi theo dấu. Các đối chứng phải giữ phân phối biên mỗi frame, điều kiện và cả ngân sách suy luận. Với chênh động học hiện thấy, một mô hình chỉ nâng PA bằng tay ít hoặc sai chuyển động chưa đủ cho benchmark. [Better Source, Better Flow](https://arxiv.org/abs/2602.05951) · [Designing a Conditional Prior](https://arxiv.org/abs/2502.09611) · [Go-with-the-Flow](https://openaccess.thecvf.com/content/CVPR2025/papers/Burgert_Go-with-the-Flow_Motion-Controllable_Video_Diffusion_Models_Using_Real-Time_Warped_Noise_CVPR_2025_paper.pdf) · [FlowMotion](https://www.sciencedirect.com/science/article/pii/S0097849325002158).

### Hai nguyên nhân làm flow mất lợi thế của donor

**Nguồn nhiễu thời gian.** Dùng trung bình theo gloss loại người ký làm hệ quy chiếu. Chuyển hiệu quay donor về đại số Lie tại identity rồi tách phần trung bình qua 12 frame và phần biến đổi theo thời gian. Ước lượng hai hệ số hồi quy trong [0,1] từ train, riêng cho từng cổ tay/cụm ngón và tứ phân vị khoảng cách vai–khuỷu với donor. Trên cả hai tập, hệ số giữ phần tĩnh lớn hơn hệ số giữ phần động. Ví dụ tứ phân vị gần nhất của ngón trái có cặp hệ số **0,210 / 0,033** Phoenix và **0,319 / 0,183** CSL. Khoảng cách trước nhiễu trên dev của tâm gloss → tâm sau shrinkage là **0,1652 → 0,1653 rad** ở Phoenix và **0,1446 → 0,1398 rad** ở CSL. Tỷ lệ pose sinh nằm trong tứ phân vị ghép khó nhất của train là **39,6%** và **57,0%**. Shrinkage không cải thiện đường ở cả hai ngôn ngữ.

Hai flow tiếp theo dùng cùng tâm shrinkage. Thay i.i.d. bằng Gaussian theo thời gian thông qua kernel $K_{uv}=\rho^{|u-v|}$ cho từng khớp, với $\rho$ ước lượng từ residual train. Đường chéo kernel bằng 1. Do vậy, trước phép chiếu tiếp tuyến, mỗi frame vẫn có cùng phương sai. Phép chiếu và Exp giống nhau ở cả hai arm. Trung vị $\rho$ là **0,829** Phoenix và **0,929** CSL. Cùng 5 bước, sai số vận tốc tay giảm **4,124 → 3,514 cm/frame** và **5,848 → 4,782 cm/frame**, với chênh ghép cặp **−0,606 [−0,714, −0,474]** và **−1,098 [−1,295, −0,908]**. Đồng thời DTW-JPE tay tăng **+0,066** và **+0,052**. Điều chỉnh hiệp phương sai giải thích một phần vấn đề vận tốc mà chưa đồng thời cải thiện hình học. [Phoenix nhiễu thời gian](../../../outputs/morae_slp/articulated_source_temporal/phoenix/scores.json) · [CSL nhiễu thời gian](../../../outputs/morae_slp/articulated_source_temporal/csl/scores.json).

**Điều kiện vai–khuỷu của người nhận.** Giữ cùng trường sau huấn luyện, gloss, donor, tâm nguồn, nhiễu, 5 bước và chính pose V3 dùng để render. Chỉ đổi pose proximal đầu vào mạng từ pose sinh sang pose thật đã căn. Trên Phoenix, JPE tay trong đoạn giảm **0,749 [0,643, 0,860] cm** và sai số hướng tay giảm **5,58° [4,89, 6,29]**. Trên CSL, mức giảm là **0,572 [0,465, 0,688] cm** và **3,98° [3,15, 4,88]**. Sai số vận tốc vẫn cao, và chênh CSL tăng thêm **0,167 [0,088, 0,251] cm/frame**. Điều này cô lập độ nhạy với đầu vào proximal, vì phần cơ thể thật chỉ đi vào trường và không được dùng để render. Cần xử lý cả lệch phân phối khi conditioning lẫn động học của tay. [Mã can thiệp](../../../configs/experiments/morae_slp/probe_articulated_receiver.py) · [Phoenix](../../../outputs/morae_slp/articulated_source_temporal/phoenix/receiver.json) · [CSL](../../../outputs/morae_slp/articulated_source_temporal/csl/receiver.json).

### Tách thay đổi pose ổn định khỏi thay đổi động tác

Tính hiệu quay trái giữa tay donor và tay V3 trên cùng đoạn. Một arm dùng hiệu ở từng frame. Arm kia giữ một hiệu quay trung bình cho cả đoạn. So donor đúng và sai trong mỗi chế độ, cùng RMS thay đổi cho hướng cổ tay và hình ngón. Mọi arm dùng cùng cửa sổ chuyển tiếp có phần giữa phẳng. Khi hiệu quay $A$ đứng yên, các bước quay nội tại của $R'_\tau=A R_\tau$ thỏa

$$
(R'_\tau)^{-1}R'_{\tau+1}=R_\tau^{-1}R_{\tau+1}.
$$

Trên phần giữa này, chênh đo được trong bước quay SO(3) xấp xỉ **8,5 × 10⁻⁶ độ** khi giữ hiệu tĩnh. Khi dùng hiệu từng frame là **5,16°** ở Phoenix và **3,46°** ở CSL. Vận tốc của đầu ngón trong không gian vẫn có thể thay đổi vì chuỗi động học và vì hệ số taper ở hai đầu. Hai phép đo trả lời các câu hỏi khác nhau.

| Cách chuyển donor đúng ở mốc oracle | Phoenix DTW-JPE / PA tay ↓ | Phoenix sai số vận tốc vùng đích ↓ | CSL DTW-JPE / PA tay ↓ | CSL sai số vận tốc vùng đích ↓ |
|---|---:|---:|---:|---:|
| V3 | 5,759 / 1,148 | 3,060 | 7,221 / 1,309 | 1,978 |
| Hiệu quay từng frame | 5,673 / 1,126 | 2,993 | 7,048 / 1,276 | 2,339 |
| Hiệu quay tĩnh | 5,722 / 1,143 | 3,204 | 7,060 / 1,279 | 2,311 |

Hiệu quay từng frame giảm JPE trong vùng hơn hiệu tĩnh **0,158 [0,121, 0,195] cm** ở Phoenix và **0,052 [0,024, 0,083] cm** ở CSL. Hiệu tĩnh bảo toàn bước quay ở giữa nhưng tăng sai số vận tốc đầu ngón đối với V3. So donor tĩnh đúng và sai gloss, PA trong đoạn giảm **0,076 [0,050, 0,101] cm** ở Phoenix và **0,178 [0,150, 0,205] cm** ở CSL. Khả năng chuyển phần pose ổn định có thể đo riêng. Kết quả cũng đặt giới hạn cho một mô hình chỉ dời pose theo một phép quay tĩnh. [Phoenix](../../../outputs/morae_slp/articulated_offsets/phoenix/scores.json) · [CSL](../../../outputs/morae_slp/articulated_offsets/csl/scores.json) · [Mã kiểm định bước quay](../../../configs/experiments/morae_slp/probe_articulated_offsets.py) · [Semantics2Hands](https://hcsi.cs.tsinghua.edu.cn/Paper/Paper23/MM23_YEZIJIE.pdf).

### Kiểm tra toàn bộ dev khi chỉ dùng kế hoạch dự đoán

Dùng chuỗi gloss do SignSparK phát hành từ caption, chia đều thời lượng theo chuỗi đó và áp dụng hiệu quay từng frame cho mẫu tay lấy từ train. Chọn cả donor thuận và đối chứng sai theo cùng luật và cùng pose vai–khuỷu đã sinh. Lúc chọn mẫu, metadata dev về signer, gloss thật và boundary thật đều bị che. Pose thật chỉ dùng chấm. Giữ cùng 5 lần gọi V3, cùng clip và thời lượng. Thời gian thêm của bộ dự đoán gloss và tìm donor phải tính riêng nếu so chi phí hệ thống. Cải thiện ban đầu trên mẫu ngẫu nhiên 96 clip được kiểm tra lại trên toàn bộ dev với cùng công thức, gồm cả clip không tìm được donor. [Kế hoạch phát hành](https://huggingface.co/LionelLow/SignSparK_Retrieval) · [Mã suy luận và đối chứng](../../../configs/experiments/morae_slp/probe_articulated_offsets.py).

| Tập và điều kiện | DTW-JPE tay ↓ | DTW-PA tay ↓ | BLEU-4 nội bộ ↑ | WER đọc pose, hai fold ↓ |
|---|---:|---:|---:|---:|
| Phoenix V3 | 6,903 | 1,345 | 12,483 | 81,46 / 80,20 |
| Phoenix donor theo gloss dự đoán | 6,782 | 1,330 | 12,025 | 79,88 / 79,86 |
| Phoenix donor sai tại cùng đoạn | 6,836 | 1,346 | 11,806 | 82,36 / 81,99 |
| CSL V3 | 7,784 | 1,419 | 4,661 | 83,58 / 83,91 |
| CSL donor theo gloss dự đoán | 7,685 | 1,411 | 4,700 | 83,31 / 83,91 |
| CSL donor sai tại cùng đoạn | 7,776 | 1,434 | 4,524 | 84,75 / 84,88 |

Chấm toàn bộ **519 Phoenix dev** và **1.077 CSL dev**. Có **487 clip / 2.001 đoạn** được chỉnh ở Phoenix và **922 / 3.169** ở CSL. Bao phủ **53,9%** và **38,1%** frame, tính cả clip không chỉnh. JPE tay giảm **1,75%** và **1,26%** trên hai tập. Δ ghép cặp với V3 là **−0,122 [−0,146, −0,098]** và **−0,101 [−0,123, −0,080]**. So donor theo gloss với donor sai là **−0,054 [−0,076, −0,033]** và **−0,101 [−0,121, −0,081]**. Sai số vận tốc theo thời gian giả thuyết trên các vùng được chỉnh thay đổi **3,103 → 2,978** Phoenix và **1,894 → 2,045** CSL. V3 Phoenix có BLEU-4 tốt hơn, còn biên ghép caption giảm **−0,005 [−0,026, 0,017]** và **−0,022 [−0,048, 0,004]** giữa donor và V3. Vì vậy lợi thế hình học chưa đi kèm một cải thiện ngữ nghĩa cả câu ổn định theo các scorer. [Phoenix hình học](../../../outputs/morae_slp/articulated_offsets_text_full/phoenix/scores.json) · [Phoenix BT](../../../outputs/morae_slp/articulated_offsets_text_full/phoenix/backtranslation.json) · [Phoenix CTC](../../../outputs/morae_slp/articulated_offsets_text_full/phoenix/pose_ctc.json) · [CSL hình học](../../../outputs/morae_slp/articulated_offsets_text_full/csl/scores.json) · [CSL BT](../../../outputs/morae_slp/articulated_offsets_text_full/csl/backtranslation.json) · [CSL CTC](../../../outputs/morae_slp/articulated_offsets_text_full/csl/pose_ctc.json).

**Kiểm định vị trí từ vai–khuỷu.** Giữ đúng chuỗi gloss và tổng thời lượng để chỉ đo thời điểm. Dùng quy hoạch động để ghép các đoạn pose vai–khuỷu với prototype theo gloss từ những người ký khác trong train. So với chia đều, accuracy vị trí sau khi dùng pose vai–khuỷu sinh là **66,4% so với 67,7%** trên 185 clip Phoenix, và **61,1% so với 68,6%** trên 823 clip CSL. Khi chỉ thay phần đầu vào quy hoạch động bằng pose vai–khuỷu thật, accuracy tăng lên **77,1%** và **83,0%**. Chênh so với chia đều là **+9,9 [7,6, 12,2] điểm** và **+14,3 [13,1, 15,7] điểm** theo bootstrap caption. Thuật toán đã có đúng thứ tự gloss nên đây là phép tách lỗi thời gian, chưa giải mã timeline từ caption. Căn trực tiếp vào prototype train không được hỗ trợ trên pose sinh. [Mã căn chỉnh](../../../configs/experiments/morae_slp/probe_proximal_plan_alignment.py) · [Phoenix](../../../outputs/morae_slp/articulated_offsets_text_full/phoenix/proximal_clock.json) · [CSL](../../../outputs/morae_slp/articulated_offsets_text_full/csl/proximal_clock.json).

**Quyết định nghiên cứu.** Giữ phép chuyển donor từ caption làm baseline thực nghiệm cho một mô hình mới. Hai kết quả oracle độc lập cho thấy pose proximal sinh hạn chế cả định vị dấu lẫn hiện thực hóa hướng cổ tay. Bài toán tiếp theo có thể kiểm định là học đường đi của tay và vị trí dấu trên **chính phân phối pose proximal mẫu sinh**, bằng coarse rollout ngoài fold và supervision hình học theo vùng. Giữ một nhánh quỹ đạo liên tục cho chuyển động, và một điều kiện vật lý từ những lần ký khác cho hướng tay/hình ngón. Kiểm tra loại donor và các cửa sổ lân cận với cùng chi phí. Kết quả hiện có không ủng hộ mở rộng nguồn donor đơn lẻ trên cùng trường hoặc thay hiệp phương sai như lời giải độc lập. Claim bài báo cần lợi ích vượt baseline chuyển trực tiếp trên nhiều corpus, kèm độ đúng dấu và động học. Các phép đo hiện tại đều ở dev.

## Đặt mốc dấu và sửa tay trên rollout ngoài fold

### Thiết kế và đối chứng

Tạo kho pose với một CFM compact sinh SMPL-X 133D ở lưới 61 frame, 3 bước Euler. Train hai fold, nhóm mọi clip có cùng caption hoặc cùng chuỗi gloss vào cùng fold. Lấy pose train từ trường đã loại fold chứa clip đó. Dữ liệu khớp **7.092** rollout Phoenix và **18.399** CSL. Dev compact dùng trường phía đối diện của fold 0 và bộ dự đoán độ dài chỉ fit trên phần train của trường đó. Đánh giá thêm trên output V3 5 bước đã lưu để đo chuyển miền từ coarse compact sang baseline mạnh. Đây là cross-fitting cho receiver compact. Nó chưa tái tạo full train V3 theo từng fold. [Mã rollout](../../../configs/experiments/morae_slp/build_proximal_oof.py) · [Kho Phoenix](../../../outputs/morae_slp/receiver_oof/phoenix/train_oof.json) · [Kho CSL](../../../outputs/morae_slp/handshape_condition/csl_oof_native_3nfe.json).

Nối nhãn thời gian với pose theo đúng điều kiện đã audit. Giữ **2.419 clip train Phoenix** và **14.733 CSL**, dùng 185 và 823 clip dev có mốc cho phép đo thời gian. Donor được lấy từ fold đối diện và khác signer khi xây dữ liệu train. Khi suy luận, chọn donor bằng gloss được dự đoán, caption đã biết và pose proximal sinh. Bảng đánh giá thời gian cố định thứ tự gloss thật để cô lập sai số đặt mốc. Bảng chấm cả câu chỉ nhận chuỗi gloss do SignSparK dự đoán từ caption. [Chuẩn bị dữ liệu](../../../configs/experiments/morae_slp/prepare_receiver_oof.py) · [Manifest Phoenix](../../../outputs/morae_slp/receiver_oof/phoenix/data.json) · [Manifest CSL](../../../outputs/morae_slp/receiver_oof/csl/data.json).

Mạng mã hóa vai–khuỷu và thân qua ba lớp thời gian. Mỗi vị trí gloss truy vấn trên chuỗi pose này và dự báo độ dài dương. Tổng độ dài được chuẩn hóa về một, trộn 25% chia đều để giữ độ phủ tối thiểu. Các mốc tích lũy cho phép nội suy donor liên tục theo pha trong từng đoạn. Hướng cổ tay được truyền qua hệ tọa độ chung và hình ngón qua khớp local. Flow tay dùng residual góc quay, khởi tạo tại hiệu quay donor có nhiễu chuẩn nhỏ. Đích tập là tay thật đã warp về lưới coarse theo vai–khuỷu. Loss gồm sai số SO(3), sai số bước quay theo thời gian và sai số mốc sau warp. Train hai nhánh cùng 1.800 update, cùng batch 24, cùng donor, cùng hand state sinh và cùng đích. Nhánh **real** chỉ đổi điều kiện proximal trong lúc train thành pose thật đã căn. Khi suy luận, cả hai thấy đúng cùng pose proximal sinh. Tách hiệu ứng mốc bằng việc dùng mốc học hoặc chia đều trên cùng trọng số. Phần tay thêm 2 lần gọi mạng vào 3 hoặc 5 lần gọi upstream. [Mô hình](../receiver_slot_flow.py) · [Pilot và phép chấm](../../../configs/experiments/morae_slp/pilot_receiver_slot_flow.py).

SIGNER dự báo độ dài gloss từ text để điều kiện hóa cục bộ. SignRR học refine chuỗi đã ghép donor, với bước chọn đoạn theo chất lượng và độ trơn của biên. Spectral OT thay ghép nguồn–đích theo thông tin phổ động học. Thí nghiệm ở đây kiểm tra một câu hỏi khác có đối chứng trực tiếp. **Khi receiver được sinh và có sai lệch phân phối, việc học mốc lẫn correction trên chính pose sinh có giúp hơn cùng mô hình học điều kiện pose thật hay không?** Giá trị kiến trúc vẫn cần thể hiện so baseline donor trực tiếp ở cùng trạng thái, thay vì chỉ cải thiện so với điều kiện thật. [SIGNER](https://arxiv.org/html/2506.07460v2) · [SignRR](https://arxiv.org/html/2608.28568v3) · [Spectral Optimal Transport](https://arxiv.org/abs/2611.33818).

### Mốc và hình học trên pilot 160 clip

| Input bộ đặt mốc, chuỗi gloss cố định | Phoenix accuracy theo occurrence ↑ | CSL accuracy theo occurrence ↑ |
|---|---:|---:|
| Chia đều trên V3 | 67,66% | 68,61% |
| Học điều kiện proximal thật, suy luận V3 | 56,25% | 48,65% |
| Học điều kiện proximal ngoài fold, suy luận V3 | 58,54% | 58,29% |
| Học ngoài fold và bỏ receiver lúc suy luận | 61,44% | 56,35% |
| Học ngoài fold, suy luận coarse cùng kiến trúc | 61,23% | 58,86% |

Ở CSL, xem được pose V3 giúp nhánh ngoài fold hơn chính bản bỏ receiver gần 2 điểm. Phoenix có xu hướng ngược lại. Cả hai chưa vượt chia đều khi chấm theo mốc annotation. Đây có thể là tác động của việc dùng đích mốc đã warp lúc train trong khi chấm theo mốc danh nghĩa. So clock-only trên hai đích, giữ nguyên input và kiến trúc, là phép tách hai giải thích. [Clock Phoenix](../../../outputs/morae_slp/receiver_slot_flow/phoenix/clock.json) · [Clock CSL](../../../outputs/morae_slp/receiver_slot_flow/csl/clock.json).

| Sửa tay trên V3, 160 clip mỗi corpus | Phoenix DTW-JPE / PA tay ↓ | CSL DTW-JPE / PA tay ↓ |
|---|---:|---:|
| V3 | 7,170 / 1,403 | 7,889 / 1,431 |
| Áp donor trực tiếp, chia đều | 7,018 / 1,397 | 7,611 / 1,402 |
| Áp donor trực tiếp, mốc học ngoài fold | 7,029 / 1,404 | 7,659 / 1,414 |
| Flow ngoài fold, chia đều | 7,103 / 1,436 | 7,771 / 1,462 |
| Flow ngoài fold và mốc học | 7,102 / 1,446 | 7,781 / 1,486 |
| Flow học điều kiện thật và mốc học | 7,320 / 1,444 | 8,474 / 1,523 |

Học trên pose sinh giảm JPE so với cùng kiến trúc học điều kiện thật. Chênh ghép cặp **−0,218 [−0,291, −0,144]** trên Phoenix và **−0,683 [−0,829, −0,543]** trên CSL khi suy luận từ V3. Tuy nhiên nhánh tốt hơn vẫn kém phép áp donor trực tiếp, cả khi giữ đúng cùng bộ đặt mốc. Ví dụ chênh DTW-PA tay giữa hai nhánh đó là **+0,042 [0,031, 0,053]** và **+0,070 [0,057, 0,083]**. Tỷ lệ tốc độ tay so với pose thật ở nhánh flow chung là **0,686** và **0,630**, thấp hơn **0,813** và **0,748** của phép donor trực tiếp chia đều. Chỉ số body giữ gần như nguyên vì thay đổi áp vào cổ tay/ngón.

Khi dùng đúng bộ sinh compact, áp donor trực tiếp ở mốc học hạ JPE **7,504 → 7,271** Phoenix và **8,705 → 8,155** CSL. Chênh mốc học so chia đều trong phép donor trên CSL là **−0,071 [−0,106, −0,038]**. Lợi ích không chuyển sang V3, nơi chênh cùng phép thử là **+0,050 [0,009, 0,094]**. Hiệu timing phụ thuộc miền của chính bộ sinh và cách phối hợp với donor. Flow học trên pose sinh còn thua donor trực tiếp ở cả ngân sách **3+2** và thử nghiệm chuyển miền **5+2**. [Phoenix V3](../../../outputs/morae_slp/receiver_slot_flow/phoenix/v3/scores.json) · [Phoenix compact](../../../outputs/morae_slp/receiver_slot_flow/phoenix/coarse/scores.json) · [CSL V3](../../../outputs/morae_slp/receiver_slot_flow/csl/v3/scores.json) · [CSL compact](../../../outputs/morae_slp/receiver_slot_flow/csl/coarse/scores.json).

### Tách ảnh hưởng của nhãn mốc và độ mạnh correction

Huấn luyện hai bộ đặt mốc độc lập, cùng kiến trúc, cùng pose sinh ngoài fold, cùng 1.200 update. Chỉ thay mốc danh nghĩa bằng mốc sau warp. Bỏ loss tay để loại ảnh hưởng của nhiều mục tiêu. Hai bộ đều được chấm theo cả nhãn danh nghĩa lẫn nhãn sau warp trên cùng dev có thứ tự gloss thật. Tắt receiver dùng cùng mạng với attention keys bằng zero, biến bài toán thành dự báo thời lượng theo gloss và vị trí.

| Giám sát và điều kiện, chấm theo mốc danh nghĩa trên V3 | Phoenix occurrence accuracy ↑ | CSL occurrence accuracy ↑ |
|---|---:|---:|
| Chia đều | 67,66% | 68,61% |
| Mốc danh nghĩa, có receiver | 67,11% | 71,93% |
| Mốc danh nghĩa, bỏ receiver | 70,28% | 71,49% |
| Mốc đã warp, có receiver | 60,10% | 68,46% |
| Mốc đã warp, bỏ receiver | 68,41% | 69,62% |

Khi chấm theo mốc đã warp, mô hình học nhãn warp trên V3 cho **55,88%** Phoenix và **56,57%** CSL, so với **57,46%** và **56,74%** của chia đều. Do đó, chênh nhãn train/dev không tự giải thích thất bại của điều kiện receiver. Trên CSL, mốc danh nghĩa tốt hơn mốc warp ở đúng cùng kiến trúc. Trên Phoenix, bỏ receiver tăng điểm nhiều hơn thêm coarse motion vào. Hiệu ứng dương khi bỏ receiver nên xem như một baseline thời lượng theo gloss và vị trí, với thứ tự gloss biết trước. [Mã tách giám sát](../../../configs/experiments/morae_slp/audit_receiver_clock_supervision.py) · [Phoenix](../../../outputs/morae_slp/receiver_slot_flow/phoenix/clock_supervision.json) · [CSL](../../../outputs/morae_slp/receiver_slot_flow/csl/clock_supervision.json).

Một đối chứng khác học hệ số áp donor riêng cho cổ tay và ngón từ OOF. Giữ mốc chia đều, dự báo hệ số [0,1] rồi làm trơn cục bộ. So với hệ số cố định 0,70 và đối chứng hằng số giữ đúng tổng bình phương biên độ góc quay theo từng clip và nhóm khớp. Trên 160 clip Phoenix, hệ số học hạ PA **1,397 → 1,386**, nhưng bản hằng số cùng năng lượng cũng đạt **1,386**. Trên CSL, hệ số học làm JPE tăng **7,611 → 7,709**, và đối chứng cùng năng lượng đạt **7,710**. Chênh JPE giữa học và đối chứng cùng năng lượng có CI chứa 0 trên cả hai tập. Việc giảm cường độ trung bình giải thích tốt hơn kết quả hiện tại so với điều chỉnh động tại từng vùng. [Mã gate](../../../configs/experiments/morae_slp/pilot_receiver_trust.py) · [Phoenix](../../../outputs/morae_slp/receiver_slot_flow/phoenix/trust/scores.json) · [CSL](../../../outputs/morae_slp/receiver_slot_flow/csl/trust/scores.json).

Với gloss dự đoán từ caption, thay chia đều bằng mốc học theo chú giải gốc cho JPE tay **7,051 so với 7,018** trên Phoenix và **7,609 so với 7,611** trên CSL. Chênh ghép cặp là **+0,033 [0,003, 0,061]** và **+0,0003 [−0,023, 0,023]**. Bỏ receiver chỉ giảm độ chênh trên Phoenix, còn CI của cả JPE và PA vẫn chứa 0 trên hai tập. Đặt mốc tốt hơn với thứ tự gloss biết trước chưa chuyển thành lợi ích hình học trên plan sinh từ caption. [Phoenix](../../../outputs/morae_slp/receiver_slot_flow/phoenix/nominal_transfer/scores.json) · [CSL](../../../outputs/morae_slp/receiver_slot_flow/csl/nominal_transfer/scores.json).

### Giao thức baseline donor cố định trên official test

Khóa một baseline để đo khoảng cách tới SignNMFlow trên đúng split báo cáo. Giữ output V3 5 bước đã lưu, bộ gloss dự đoán từ caption do SignSparK phát hành, thứ tự gloss dự đoán, và độ dài frame của V3. Dùng phép chọn donor train và phép nội suy SO(3) của arm raw uniform, với hệ số **0,70** đã dùng trước đó. Công thức mỗi câu giống nhau trên cả hai ngôn ngữ và không dùng học mốc, gate hay field sửa tay. Pose thật của test chỉ vào phép chấm sau khi đã sinh. So sánh này dùng thêm supervision gloss và tài nguyên external T2G. Điểm dịch ngược nội bộ dùng checkpoint mBART cục bộ. [Mã baseline cố định](../../../configs/experiments/morae_slp/score_frozen_receiver_atlas.py) · [SignNMFlow](https://arxiv.org/html/2609.33339v1#S4).

| Corpus và arm test | DTW-JPE tay ↓ | DTW-PA tay ↓ | BLEU-4 nội bộ ↑ | Biên ghép caption ↑ |
|---|---:|---:|---:|---:|
| Phoenix V3, 642 clip | 6,440 | 1,279 | 13,676 | 0,772 |
| Phoenix donor, chia đều | 6,349 | 1,278 | 13,425 | 0,736 |
| Phoenix SignNMFlow công bố | 5,570 | 1,070 | — | — |
| CSL V3, 1.176 clip | 8,074 | 1,461 | 4,769 | 1,866 |
| CSL donor, chia đều | 7,854 | 1,445 | 4,580 | 1,810 |
| CSL SignNMFlow công bố | 7,430 | 1,300 | — | — |

So với V3, JPE tay giảm **1,42%** và **2,73%** trên đích chính. Hiệu paired bootstrap là **−0,092 [−0,117, −0,068]** và **−0,210 [−0,245, −0,176]**. PA tay Phoenix gần như giữ nguyên với CI chứa 0, còn CSL giảm **−0,0135 [−0,0212, −0,0054]**. Cùng SOKE FK, tốc độ tay so với GT tăng **0,775 → 0,815** và **0,649 → 0,765**. Biên ghép caption giảm **−0,036 [−0,061, −0,012]** và **−0,055 [−0,093, −0,017]**, nên chưa có một gain đồng thời về hình học và ngữ nghĩa. Các phép đối chiếu paper có cùng loại metric đã báo, còn quy trình training, gloss và evaluator BT khác. Chưa vượt các mốc hình học của SignNMFlow. [Phoenix hình học](../../../outputs/morae_slp/receiver_frozen_test/phoenix/scores.json) · [Phoenix BT](../../../outputs/morae_slp/receiver_frozen_test/phoenix/backtranslation.json) · [CSL hình học](../../../outputs/morae_slp/receiver_frozen_test/csl/scores.json) · [CSL BT](../../../outputs/morae_slp/receiver_frozen_test/csl/backtranslation.json).

### Supervision hình học trực tiếp trong trường sinh

Thử một nhánh không dùng gloss hay truy hồi ở đầu vào. Gắn cập nhật hạng 16, zero-init đầu ra, vào MLP của mỗi block DiT và đầu cuối V3. Đóng băng text encoder, codec và các trọng số V3. Huấn luyện hai arm **800 update, batch 8**, cùng mẫu train, nhiễu và timestep. Giữ loss CFM trong latent. Tại endpoint đã decode, hai arm cùng dùng sai số vận tốc góc của khớp. Arm pose dùng MSE rotvec chuẩn hóa của cổ tay/ngón. Arm hình học thay bằng góc SO(3) ở hệ thân cho cổ tay và hệ local cho ngón, cộng sai số điểm 3D tương đối cổ tay bằng FK ở sáu frame. Các hệ số loss hình học khác nhau theo đơn vị và chưa cân bằng chuẩn gradient. Pilot dùng một seed train Phoenix. Lấy mẫu với đúng năm bước Euler, cùng độ dài dự đoán và cùng seed của V3. [Mã fine-tune](../../../configs/experiments/morae_slp/pilot_v3_articulatory_metric.py) · [SignNMFlow](https://arxiv.org/abs/2609.33339) · [Flow Matching on General Geometries](https://arxiv.org/abs/2302.03660).

| 160 clip Phoenix dev | DTW-JPE tay ↓ | DTW-PA tay ↓ | DTW-JPE thân ↓ | Tốc độ tay / GT | BLEU-4 nội bộ ↑ |
|---|---:|---:|---:|---:|---:|
| V3 | 7,170 | 1,403 | 5,350 | 0,768 | 10,872 |
| Donor theo gloss, chia đều | 7,018 | 1,397 | 5,350 | 0,813 | 10,626 |
| Fine-tune rotvec | 7,193 | 1,425 | 5,426 | 0,820 | 11,140 |
| Fine-tune hình học | 7,153 | 1,424 | 5,413 | 0,807 | 11,086 |

Fine-tune hình học hạ JPE tay **0,040 [0,025, 0,055]** so với fine-tune rotvec. So với V3, Δ là **−0,017 [−0,068, 0,033]**, trong khi PA tay tăng **+0,021 [0,014, 0,029]** và JPE thân tăng **+0,064 [0,033, 0,094]**. Điểm BLEU-4 nội bộ cao hơn V3 **0,214**, còn biên ghép caption thay đổi **−0,007 [−0,046, 0,030]**. Cùng cohort, donor hạ biên **−0,060 [−0,111, −0,008]**. Phép fine-tune cho tín hiệu riêng về bảo toàn biên caption khi đổi mục tiêu hình học, nhưng chưa vượt V3 hoặc donor về đồng thời JPE và PA. [So sánh ghép cặp](../../../outputs/morae_slp/v3_articulatory_metric/phoenix/comparison.json) · [BT cùng cohort](../../../outputs/morae_slp/v3_articulatory_metric/phoenix/backtranslation.json).

**Tiêu chí phân xử tiếp theo.** Hai đường ưu tiên giải hai phần khác nhau của gap. Điều kiện hình học từ một lần ký khác thêm thông tin cho tay, nhưng có thể ghi đè tín hiệu ngữ cảnh. Loss trực tiếp trên endpoint giảm một phần gap giữa hai loss cùng backbone, nhưng tác động lan sang thân. Thiết kế đáng kiểm tra là dự báo vận tốc với can thiệp có trục rõ trong không gian quay, được bảo toàn qua codec và kiểm tra trên rollout. Giữ nhánh cập nhật không liên quan đến tay gần V3 và bảo vệ khả năng phân biệt caption ngay trong quá trình huấn luyện. Đối chứng phải ghép lượng cập nhật hoặc chuẩn gradient, kiểm tra biên caption trên scorer độc lập, và báo đủ JPE/PA tay lẫn thân. Chưa có bằng chứng ủng hộ tăng quy mô riêng cho clock warp, gate biên độ hoặc thêm hai bước hand flow.

## Giới hạn cập nhật tay theo độ nhạy của decoder

### Ước lượng không gian con từ rollout train

Tách hai readout của decoder đông cứng tại latent cuối của V3. Readout tay là vi phân hướng cổ tay trong hệ thân và góc quay ngón cục bộ, cân bằng trung bình theo hai nhóm. Readout giữ nguyên là 37 kênh pose chuẩn hóa của thân, vai–khuỷu và mặt. Trên **240 rollout train/corpus**, dùng năm vector dấu ngẫu nhiên cho mỗi readout để ước lượng hai ma trận Gram cỡ **64 × 64** từ đạo hàm ngược. Phép gộp theo frame giữ năng lượng vi phân theo kênh latent và giảm chiều khi decoder có attention thời gian. Với $H$ và $B$ là hai Gram, lấy 16 hướng có trị riêng lớn nhất của

$$
H v=\lambda(B+0{,}1\operatorname{mean}(\mathrm{diag}(B))I)v .
$$

Sau đó trực chuẩn hóa Euclid cơ sở của không gian con. Đây là phép đo độ nhạy trung bình, không gian con không bảo đảm kernel chính xác của readout thân tại từng clip. Chấm lại bằng vector dấu độc lập trên dev. So với 16 hướng chỉ lấy theo $H$, cơ sở chọn lọc giảm độ nhạy với readout thân **68% trên Phoenix** và **69% trên CSL**. Đi kèm giảm độ nhạy tay khoảng **33%** và **43%**. Phép phân tích dùng một không gian chung trên tất cả frame. [Mã cơ sở](../decoder_subspace.py) · [Mã oracle](../../../configs/experiments/morae_slp/probe_decoder_selective_oracle.py) · [Diffusion Pullback](https://papers.neurips.cc/paper_files/paper/2023/hash/4bfcebedf7a2967c410b64670f27f904-Abstract-Conference.html) · [LOCO Edit](https://proceedings.neurips.cc/paper_files/paper/2024/file/3018804d037cc101b73624f381bed0cb-Paper-Conference.pdf).

Hai checkpoint có cùng decoder ở tọa độ nguyên thủy. Chuẩn hóa lại theo độ lệch chuẩn của bên nhận, phần chồng của hai không gian chọn lọc đạt **0,76–0,77**, tính bằng $\|U_A^\top U_B\|_F^2 / 16$. Khi chuyển không gian Phoenix sang CSL, độ nhạy tay/thân dev đổi từ **0,000817 / 0,001160** thành **0,000792 / 0,001211**. Khi chuyển ngược, độ nhạy thân tăng từ **0,002596 lên 0,003271**. Tính chung được phần lớn trục giữa hai ngôn ngữ cho cùng decoder. Kết quả chưa xác nhận chung qua kiến trúc hoặc checkpoint codec khác. [Đối chiếu chuyển corpus](../../../outputs/morae_slp/decoder_selective_oracle/cross_corpus.json) · [Mã đổi chuẩn](../../../configs/experiments/morae_slp/check_decoder_basis_transfer.py).

### Oracle có giới hạn biến dạng thân

Trên **48 clip dev/corpus**, giữ cùng V3, chiều dài dự đoán, tham chiếu đã warp bằng vai–khuỷu và 32 bước tối ưu. Tối ưu delta latent để hạ sai số góc cổ tay/ngón. Áp cùng bán kính RMS latent tối đa 0,20. Kiểm tra trực tiếp decoder phi tuyến, chỉ chấp nhận điểm có RMS thay đổi thân/mặt **≤0,035** trong pose chuẩn hóa. Báo pose giải mã đầy đủ. Không ghép lại riêng tay. So cơ sở 16 chiều ngẫu nhiên, cơ sở 16 chiều có độ nhạy tay cao nhất, cơ sở chọn lọc và cả 64 chiều. Các mức là cận trên trên tập khám phá, vì khâu tối ưu dùng pose tay thật để định hướng.

| Không gian cập nhật oracle | Phoenix DTW-JPE / PA tay ↓ | CSL DTW-JPE / PA tay ↓ |
|---|---:|---:|
| V3 | 7,618 / 1,480 | 7,615 / 1,451 |
| Ngẫu nhiên, 16 | 7,374 / 1,483 | 7,349 / 1,450 |
| Độ nhạy tay, 16 | 7,230 / 1,473 | 7,285 / 1,442 |
| Chọn lọc tay / thân, 16 | 7,165 / 1,473 | 7,244 / 1,442 |
| Cả 64 | 6,985 / 1,463 | 7,004 / 1,432 |

Cơ sở chọn lọc hạ JPE tay **5,94%** Phoenix và **4,87%** CSL dưới giới hạn biến dạng thân. PA hạ **0,44%** và **0,58%**. Chênh thể hiện có hướng chủ yếu tác động tới chuyển động tay phục vụ JPE. 64 chiều vẫn tốt hơn ở cả hai metric trong cùng giới hạn thân, với chi phí đổi latent thực tế cao hơn. Về RMS latent thực tế, cơ sở hand-only dùng **0,062 / 0,065**, chọn lọc dùng **0,078 / 0,078** và full dùng **0,086 / 0,102**. Cùng ngân sách tối đa vẫn có khác biệt mức sử dụng. [Kết quả Phoenix](../../../outputs/morae_slp/decoder_selective_oracle/phoenix/scores.json) · [Kết quả CSL](../../../outputs/morae_slp/decoder_selective_oracle/csl/scores.json).

### Huấn luyện trường với cập nhật giới hạn

Dùng đúng train split, caption và loss vật lý của pilot fine-tune trước, nhưng chỉ thêm **8.192** trọng số vào đầu ra DiT. Hệ số học sinh thay đổi đầu ra trong cơ sở chọn lọc hoặc cơ sở ngẫu nhiên cùng rank. Mỗi frame giới hạn RMS delta đầu ra **0,08** ở cả hai arm. Mỗi arm học 800 update và sinh bằng 5 Euler vào đúng cohort 160 clip Phoenix. Cả hai dùng cùng seed và quy trình. Basis được tính từ decoder trên train, còn suy luận chỉ cần một phép chiếu ma trận đã cố định.

| 160 Phoenix dev | DTW-JPE tay ↓ | DTW-PA tay ↓ | DTW-JPE thân ↓ |
|---|---:|---:|---:|
| V3 | 7,170 | 1,403 | 5,350 |
| Cơ sở ngẫu nhiên | 7,142 | 1,407 | 5,358 |
| Cơ sở chọn lọc | 7,152 | 1,404 | 5,346 |
| Donor chia đều, thêm gloss dự đoán khi suy luận | 7,018 | 1,397 | 5,350 |

So với cơ sở ngẫu nhiên, chọn lọc làm JPE thân thấp hơn **0,0125 [0,0028, 0,0227]** và PA tay thấp hơn **0,00315 [0,00165, 0,00470]**. JPE tay của chọn lọc so với ngẫu nhiên thay đổi **+0,0095 [−0,0004, +0,0193]**. So với V3, nhánh chọn lọc giảm JPE tay **0,0178 [0,0018, 0,0335]**, nhỏ hơn nhiều headroom của oracle và chưa bằng baseline có donor. Đây là bằng chứng về giữ thân khi giới hạn subspace, với gain sinh JPE tay dưới 0,3%. [Mã cập nhật trường](../../../configs/experiments/morae_slp/pilot_v3_articulatory_metric.py) · [So sánh ghép cặp](../../../outputs/morae_slp/v3_decoder_subspace_flow/phoenix/comparison.json).

Dịch ngược nội bộ cho BLEU-4 **10,872 / 11,221 / 11,103** ở V3, ngẫu nhiên và chọn lọc. Biên ghép caption là **1,021 / 1,028 / 1,010**. Như vậy mức giảm JPE tay nhỏ không đi cùng một xu hướng ngữ nghĩa nhất quán giữa hai bộ đo. [BT cùng cohort](../../../outputs/morae_slp/v3_decoder_subspace_flow/phoenix/backtranslation.json).

### Readout hình ngón gần với metric PA

Tại 12 frame mỗi clip, lấy cổ tay và năm đầu ngón của mỗi tay bằng skinning SMPL-X. Dùng ma trận khoảng cách giữa sáu điểm, chia cho RMS khoảng cách của từng cấu hình. Đặc trưng này bất biến khi tịnh tiến, quay hoặc đổi scale đều. Nó cũng không phân biệt phản chiếu và chỉ nhìn sáu điểm. Vì vậy vẫn giữ một hạng sai số góc, và chấm PA nghiêm bằng đầy đủ 21 điểm trên pose giải mã. Dùng lại cùng 48 clip, cùng giới hạn RMS thân và latent, cùng số bước và cùng cơ sở 16 hoặc 64 chiều. [Mã readout](../decoder_subspace.py) · [Kiểm thử bất biến](../../../tests/morae_slp/test_decoder_subspace.py).

| Oracle theo readout hình ngón | Phoenix DTW-JPE / PA tay ↓ | CSL DTW-JPE / PA tay ↓ |
|---|---:|---:|
| V3 | 7,618 / 1,480 | 7,615 / 1,451 |
| 16 chiều chọn lọc, loss góc | 7,165 / 1,473 | 7,244 / 1,442 |
| 16 chiều chọn lọc, loss hình ngón | 7,255 / 1,460 | 7,329 / 1,422 |
| 64 chiều, loss góc | 6,985 / 1,463 | 7,004 / 1,432 |
| 64 chiều, loss hình ngón | 6,964 / 1,410 | 7,097 / 1,361 |

Đổi mục tiêu oracle 64 chiều tăng mức cải thiện PA lên **4,69%** trên Phoenix và **6,16%** trên CSL so với V3. Mức sử dụng latent RMS của nhánh này cũng cao hơn loss góc, **0,156 / 0,176** so với **0,086 / 0,102**. Đây là phép đo thấy đích và khác mức sử dụng bên trong cùng bán kính. Nó cho thấy decoder có thể mang thay đổi hình ngón có ích cho PA, trong khi một basis học bằng sai số góc khai thác được ít hơn. [Phoenix hình ngón](../../../outputs/morae_slp/decoder_shape_oracle/phoenix/scores.json) · [CSL hình ngón](../../../outputs/morae_slp/decoder_shape_oracle/csl/scores.json).

Khi thay loss bằng đặc trưng hình ngón ở arm sinh từ caption, cùng basis 16 và 800 update, kết quả trên 160 clip Phoenix là **7,176 JPE, 1,403 PA tay, 5,356 JPE thân**. Δ PA so V3 **+0,0003 [−0,0009, 0,0014]**. BLEU-4 nội bộ **10,569** và biên ghép caption **1,015**. Hai loss chưa ghép chuẩn gradient, nên kết quả chỉ áp dụng cho cấu hình đã chạy. Chênh mạnh giữa oracle biết tay thật và sinh từ caption không tạo cơ sở để thêm loss này vào phương pháp chính ngay. [Paired kết quả](../../../outputs/morae_slp/v3_decoder_subspace_flow/phoenix/shape_comparison.json) · [BT loss hình ngón](../../../outputs/morae_slp/v3_decoder_subspace_flow/phoenix/shape/backtranslation.json).

### Kiến trúc và phép thử tiếp theo

**Câu hỏi.** Với cùng số chiều latent, có thể làm cho thông tin hình ngón mà caption dự đoán được dễ tiếp cận hơn khi codec được huấn luyện trên sai số của các endpoint sinh hay không? Cần tách ba đại lượng là khả năng tái tạo pose thật, mức thay đổi mà decoder cho phép dưới giới hạn thân và mức thay đổi mà trường thực sự học được từ caption.

**Ứng viên.** Encode cả người nhưng tổ chức mã thành biến ngữ cảnh và biến hình tay. Decoder thân chỉ đọc ngữ cảnh. Decoder hình tay đọc cả hai để giữ phụ thuộc giữa các dấu và phối hợp thân–tay. Đưa vào huấn luyện loss hình ngón và động học cùng với perturbation latent có phân bố đo được từ endpoint rollout ngoài fold. Tạo perturbation so với các đích đã căn cùng độ dài, và ghép phương sai theo từng trục khi đổi covariance. Giữ cùng latent dimension, cùng số tham số decoder và cùng 5 NFE. Chấm cả thay đổi thân khi chỉ sửa mã tay và mức giữ được mục từ thông qua probe đã học mà không thấy pose dev. Hình ngón bất biến quan sát ở trên là một ứng viên teacher cho mask đoạn. So dự đoán representation của JEPA với chính supervision hình học trực tiếp ở cùng loại mask trước khi gắn vào generator.

**Đối chứng gần nhất.** SOKE và MV-Sign đã phân luồng mã theo bộ phận. MoRAE v1 cho gradient loss motion đi qua cả feature decoder và encoder để thay đổi cách sai số flow được khuếch đại. MoRAE v2 tập trung vào cấu trúc phương sai và độ ưu tiên các trục trong quá trình sinh. SignTok đã thêm loss động học và căn từ vào tokenizer. Điểm nghiên cứu phải kiểm tra là tương tác giữa **tách chiều điều khiển hình ngón** và **huấn luyện codec với cấu trúc sai số sinh quan sát**, với ràng buộc thay đổi thân và khả năng phân biệt caption. Dùng ablation chéo hai yếu tố, đối chứng codec tách đơn giản, và cùng một trường sinh. Chỉ mở rộng nếu thay đổi codec cải thiện cả oracle bị giới hạn thân lẫn sampling dev trên hai tập, thay vì chỉ hạ sai số reconstruct. [SOKE](https://openaccess.thecvf.com/content/ICCV2025/papers/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.pdf) · [MV-Sign](https://arxiv.org/abs/2611.07811) · [MoRAE v1, §3.4](https://arxiv.org/html/2607.29180v1#S3.SS4) · [MoRAE v2](https://arxiv.org/abs/2607.29180v2) · [SignTok](https://arxiv.org/html/2611.23944v2).

## Đối chứng codec với nhiễu từ endpoint ngoài fold

### Đo sai số trước khi thay decoder

Giữ encoder JEPA và compressor V3 đã đóng băng ở đúng phép chuẩn hóa của từng checkpoint. Lấy **4.800 clip train mỗi corpus**, với pose coarse ba bước đã sinh từ trường ngoài fold. Cùng resample về 61 frame, warp pose thật vào thời gian của coarse bằng vai–khuỷu, rồi mã hóa từng pose qua encoder. Hiệu latent giữa coarse và đích đã warp tạo thư viện residual. Giữ **120 dev/corpus** với coarse dev và endpoint V3 năm bước thực, kèm pose gốc và độ dài native để chấm. Residual coarse train là proxy trong cùng codec, còn residual V3 dev được đo để kiểm tra chuyển miền. Hai mẫu đại diện train và dev dùng chung encoder, và residual vẫn chứa khác biệt giữa các hiện thực hóa cùng caption, lỗi coarse và sai số căn. Chúng chưa phải nhiễu đo độc lập với nội dung. [Chuẩn bị dữ liệu](../../../configs/experiments/morae_slp/prepare_codec_endpoint_errors.py) · [Cache Phoenix](../../../outputs/morae_slp/endpoint_codec/phoenix/cache.json) · [Cache CSL](../../../outputs/morae_slp/endpoint_codec/csl/cache.json).

| Sai số latent sau trừ mean từng vị trí và kênh | Phoenix coarse train | Phoenix V3 dev | CSL coarse train | CSL V3 dev |
|---|---:|---:|---:|---:|
| RMS | 1,187 | 1,120 | 1,187 | 1,055 |
| Tương quan trễ 1 frame | 0,491 | 0,623 | 0,604 | 0,721 |
| Năng lượng năm bin Fourier đầu | 55,0% | 62,2% | 63,0% | 68,7% |
| Năng lượng trong 16 trục chọn lọc tay | 22,5% | 23,4% | 25,8% | 26,3% |

Cosine giữa các phần ngoài đường chéo covariance coarse train và V3 dev là **0,938** Phoenix và **0,885** CSL. Sai số tự tương quan cao hơn ở V3, dù cấu trúc theo kênh khá gần. Áp biến đổi nguyên đoạn giữ cả tương quan thời gian và cùng frame. Đối chứng lấy từng giá trị từ cùng phân phối biên theo frame/kênh phá hai loại tương quan, nên phép so không quy được riêng hiệu cho một trong hai loại. [Phân tích Phoenix](../../../outputs/morae_slp/endpoint_codec/phoenix/error_transfer.json) · [Phân tích CSL](../../../outputs/morae_slp/endpoint_codec/csl/error_transfer.json).

### Chéo đường giải mã và loại nhiễu

Đổi cơ sở trực chuẩn về **48 chiều ngữ cảnh và 16 chiều chọn lọc tay**, giữ toàn bộ 64 chiều. Hai decoder có cùng topology, cùng seed và loss. Cả hai nhánh hand đọc đủ 64. Nhánh body ở arm full đọc đủ 64, còn arm factor chỉ đọc 48 chiều ngữ cảnh. Do đó thay mã tay ở arm factor giữ 37 kênh thân/mặt theo đúng cấu trúc. Đây là kiểm tra đường giải mã trong chart đã cố định. Phần encoder vẫn hoàn toàn giống V3, nên chưa đo việc học phân bổ lại thông tin giữa hai nhóm.

Chéo mỗi decoder với train sạch, nhiễu marginal và residual nguyên đoạn từ thư viện train. Hai arm nhiễu lấy mẫu độc lập với clip đích, đặt biên độ **0,45** và xác suất dùng **0,60**. Khi dùng nhiễu độc lập, mỗi mẫu riêng theo phase/kênh rút từ đúng tập giá trị của residual nguyên đoạn. Loss pose, sai phân và khoảng cách hình ngón giữ như nhau ở cả sáu arm. Chấm ba điều kiện: reconstruct sạch, decode coarse có sai số với đích đã warp, và decode đúng latent từ V3 năm bước với chiều dài dự đoán của V3. Bảng V3-grid dùng decoder V3 đông cứng sau resample cùng lưới, để đo chi phí của việc dùng 61 frame. Cả encoder và trường V3 đều đóng băng xuyên thí nghiệm này. [Mã decoder và lấy mẫu](../endpoint_readout.py) · [Mã pilot](../../../configs/experiments/morae_slp/pilot_endpoint_codec.py).

| 120 dev/corpus, decode mẫu V3 5 bước | Phoenix JPE / PA tay ↓ | Phoenix JPE thân ↓ | CSL JPE / PA tay ↓ | CSL JPE thân ↓ |
|---|---:|---:|---:|---:|
| V3 native | 7,002 / 1,355 | 5,306 | 7,593 / 1,395 | 5,761 |
| V3-grid | 7,074 / 1,351 | 5,303 | 7,635 / 1,399 | 5,749 |
| Full sạch | 7,071 / 1,356 | 5,322 | 7,681 / 1,409 | 5,814 |
| Full marginal | 7,172 / 1,376 | 5,317 | 7,721 / 1,405 | 5,823 |
| Full nguyên đoạn | 7,220 / 1,375 | 5,411 | 7,716 / 1,413 | 5,780 |
| Factor sạch | 7,034 / 1,356 | 5,178 | 7,716 / 1,409 | 5,789 |
| Factor marginal | 7,140 / 1,376 | 5,282 | 7,750 / 1,405 | 5,806 |
| Factor nguyên đoạn | 7,205 / 1,376 | 5,353 | 7,739 / 1,413 | 5,822 |

Hoán đổi mã 16 chiều tay giữa các clip gây RMS thay đổi thân khoảng **0,28–0,34** ở full và đúng **0** ở factor. Trên pose coarse, reconstruction MSE tay chuẩn hóa Phoenix giảm **0,966 → 0,943** khi thêm nhiễu nguyên đoạn vào factor. CSL đổi **0,939 → 0,936**, còn marginal đạt **0,923**. Trên mã pose thật sạch, cả hai loại nhiễu làm reconstruction MSE tay tăng. Ở chế độ sinh, nhiễu nguyên đoạn so với sạch của factor làm JPE tay tăng **0,172 [0,110, 0,236]** Phoenix và **0,025 [−0,028, 0,076]** CSL. Tương tác factor × nhiễu nguyên đoạn về JPE tay là **+0,021 [−0,018, 0,057]** Phoenix / **−0,016 [−0,063, 0,029]** CSL. Phân tích ghép cặp lấy caption làm cụm.

Nhiễu nguyên đoạn cũng tăng tốc độ tay. Trong arm factor, tỷ lệ tốc độ so với pose thật tăng từ **0,658 lên 0,758** Phoenix và **0,606 lên 0,641** CSL. Vì vậy sự khác biệt JPE giữa các arm đi kèm thay đổi lượng chuyển động, không thể suy rằng nhiễu tạo nhiều dấu sai hơn chỉ từ JPE. V3 native có tốc độ **0,767** và **0,665**. Bao gồm V3-grid để tách phần biến dạng do downsample khỏi phần do huấn luyện decoder. Cả sáu arm train mới từ đầu ở mức thử nghiệm 2.000 update, chưa cân bằng thời gian huấn luyện so với decoder V3 tham chiếu. [Phoenix kết quả](../../../outputs/morae_slp/endpoint_codec/phoenix/factorial/scores.json) · [Phoenix CI](../../../outputs/morae_slp/endpoint_codec/phoenix/factorial/comparison.json) · [CSL kết quả](../../../outputs/morae_slp/endpoint_codec/csl/factorial/scores.json) · [CSL CI](../../../outputs/morae_slp/endpoint_codec/csl/factorial/comparison.json).

V3-grid hạ BLEU-4 dịch ngược nội bộ từ **15,974 xuống 14,726** Phoenix và **4,957 xuống 4,649** CSL so với native. Factor nguyên đoạn đạt **13,600** và **4,751**. Biên ghép caption so V3 native thay đổi **+0,022 [−0,042, 0,086]** Phoenix và **−0,080 [−0,159, −0,005]** CSL. Factor sạch đạt BLEU-4 **5,552** trên CSL nhưng biên ghép caption lại giảm. Độ phân biệt caption chưa được cải thiện nhất quán và một phần thay đổi đi kèm việc đổi lưới. [Dịch ngược Phoenix](../../../outputs/morae_slp/endpoint_codec/phoenix/factorial/backtranslation.json) · [Dịch ngược CSL](../../../outputs/morae_slp/endpoint_codec/csl/factorial/backtranslation.json).

### Sai số rollout chồng lấn với biến thiên giữa các bản ký

Trên chính kho train CSL, chọn **964 cặp độc lập khác người ký** có cùng caption chuẩn hóa và cùng chuỗi gloss, một cặp mỗi câu. Căn mẫu thứ hai theo vai–khuỷu của mẫu thứ nhất và nội suy latent tại các mốc đã căn. Dùng hiệu latent chia $\sqrt{2}$ làm ước lượng thang sai khác của một lần ký. RMS là **0,797** so với **1,259** của sai số coarse trên cùng 1.928 clip. Cosine ngoài đường chéo covariance là **0,832**, cosine phổ thời gian **0,996**. Sai khác còn chứa coarticulation, mức không chính xác của fitting và phép warp. Trị số này không nhận diện phần biến thiên hợp lệ theo ngôn ngữ một cách hoàn hảo.

Fit hai cơ sở hạng 16 từ hai Gram trên **482 câu**, rồi chấm trên **482 câu giữ ngoài**. Cơ sở ưu tiên sai số coarse so với biến thiên lặp chứa **32,9% năng lượng sai số / 22,0% năng lượng biến thiên**. Cơ sở ưu tiên biến thiên cho **20,2% / 27,9%**. Cơ sở ngẫu nhiên cho **24,8% / 25,4%**. Tỷ lệ phương sai biến thiên/sai số tương ứng **0,296 / 0,613 / 0,452**. Hai yếu tố có phần phân tách được nhưng cùng tồn tại trong mỗi cơ sở. Đây là lý do phải kiểm tra thêm nhiễu chiếu theo hai không gian cùng rank, khớp RMS, trước khi coi residual nguyên đoạn là mục tiêu huấn luyện. [Audit cặp lặp](../../../outputs/morae_slp/endpoint_codec/csl/repeat_overlap.json) · [Mã và quy tắc chia theo câu](../../../configs/experiments/morae_slp/check_repeat_residual_overlap.py).

Hai nhánh factor bổ sung chiếu cùng thư viện sai số vào từng cơ sở, sau đó chuẩn hóa về cùng tổng RMS trước khi huấn luyện. Giữ 2.000 update, seed, đầu vào 61 frame và tất cả loss. Nhánh ưu tiên sai số đạt **7,821 / 1,418 JPE/PA tay**, so với **7,680 / 1,409** của nhánh ưu tiên biến thiên. Chênh JPE ghép cặp **+0,139 [0,079, 0,200]** và PA **+0,0084 [0,0031, 0,0138]**. Cả hai chưa vượt V3-grid **7,635 / 1,399**. Giảm biến thiên lặp trong một không gian con covariance toàn cục chưa đủ để xác định thành phần cần sửa. Phép chiếu thay các marginal trong từng trục và khớp RMS tổng, nên kết quả cũng phụ thuộc vị trí của nhiễu so với độ nhạy decoder. [Kết quả CSL](../../../outputs/morae_slp/endpoint_codec/csl/selective_corruption/comparison.json).

### Đối chứng giải mã ở độ dài native

Lấy lại cùng clip và trường V3, giữ nguyên số frame latent được sinh, bỏ hoàn toàn bước resample trước decoder. Tải đúng các checkpoint factor sạch và nguyên đoạn đã fit trên lưới 61 frame, không train thêm. Điều này đo xem chiều dài native có xóa được bất lợi của decoder mới không, trong khi giữ flow và độ dài suy luận giống nhau. [Mã decode native](../../../configs/experiments/morae_slp/score_endpoint_codec_native.py).

| Native, 120 clip dev/corpus | Phoenix JPE / PA tay ↓ | Phoenix JPE thân ↓ | CSL JPE / PA tay ↓ | CSL JPE thân ↓ |
|---|---:|---:|---:|---:|
| V3 | 7,002 / 1,355 | 5,305 | 7,593 / 1,394 | 5,760 |
| Factor sạch | 6,964 / 1,358 | 5,168 | 7,640 / 1,396 | 5,789 |
| Factor nguyên đoạn | 7,111 / 1,370 | 5,326 | 7,676 / 1,402 | 5,821 |

Trên Phoenix, factor sạch giảm JPE thân **0,137 [0,095, 0,179]** và tốc độ thân giảm từ **0,707 xuống 0,636** so với GT. CI của JPE/PA tay đều chứa 0. Với factor nguyên đoạn, JPE tay tăng **0,112 [0,051, 0,175]** và **0,092 [0,030, 0,155]** ở hai tập. Native thu hẹp một phần chênh do lưới nhưng chưa phục hồi lợi ích cho mục tiêu chính. [Phoenix](../../../outputs/morae_slp/endpoint_codec/phoenix/native/scores.json) · [CSL](../../../outputs/morae_slp/endpoint_codec/csl/native/scores.json).

Dịch ngược native cho BLEU-4 **15,974 / 14,358 / 13,984** trên Phoenix và **4,957 / 5,378 / 5,447** trên CSL theo thứ tự V3, factor sạch, factor nguyên đoạn. Trên CSL, biên ghép caption đồng thời giảm từ **2,079** ở V3 còn **2,039** và **1,980**. Dùng cả hai phép chấm nội bộ thay vì chọn theo một metric. [Phoenix BT native](../../../outputs/morae_slp/endpoint_codec/phoenix/native/backtranslation.json) · [CSL BT native](../../../outputs/morae_slp/endpoint_codec/csl/native/backtranslation.json).

**Quyết định nghiên cứu.** Giữ ràng buộc decoder thân như một công cụ kiểm soát can thiệp. Kết quả phản biện cả residual nguyên đoạn lẫn phép chia sai số bằng covariance toàn cục. Hướng mới cần xây mục tiêu học trên **phần khác biệt có thể dự đoán từ caption hoặc ngữ cảnh**, trong khi vẫn biểu diễn biến thiên qua người ký. Dùng hai bản ký giữ cùng caption để định nghĩa tập chấp nhận hình ngón và nhịp, rồi kiểm tra model có hạ lỗi so với từng bản thật mà vẫn giữ độ phân tán giữa các mẫu sinh. Một đích kiểu JEPA cần chứng minh ưu thế so với đặc trưng hình học trực tiếp ở phép thử giữ ngoài signer, trước khi train codec và flow cùng nhau. Với biến thiên còn phụ thuộc từ, thời đoạn và người ký, không dùng covariance gộp làm nhãn phân biệt dấu đúng hoặc sai. Kết quả hiện tại chưa đủ để đưa các biến thể decoder này vào official test.

## Dự đoán dấu đã che từ các bản ký khác người

**Câu hỏi.** Khi phần giữa đã bị che, dự đoán đặc trưng của Sign-JEPA và học từ hai người ký có giúp một mô hình nhận biết caption và giữ biến thiên hình tay không? Phép thử này tách chất lượng của đích supervision khỏi lỗi trường flow và decoder. I-JEPA cung cấp nguyên lý dự đoán đặc trưng ẩn. MV-JEPA dùng nhiều góc nhìn của cùng một lần thực hiện. Ở CSL-Daily, hai người thực hiện hai lần riêng biệt, nên khác biệt có thể là coarticulation, nhịp, phong cách hoặc sai số fitting. Mỗi bản ký góp một quan sát riêng vào phép chấm. Chia tập theo signer vì đặc điểm người ký đủ mạnh để ảnh hưởng chấm SLP qua mô hình dịch ngược. [I-JEPA](https://arxiv.org/abs/2301.08243) · [MV-JEPA](https://arxiv.org/abs/2611.25172) · [Signer Dependence](https://aclanthology.org/2025.findings-emnlp.997/).

Lấy 1.800 caption train được chọn trước và official dev CSL-Daily, thu được 24.725 lần xuất hiện. Giữ clip khớp số frame, chuỗi gloss và ranh giới không chồng lấn trong pseudo-alignment của SignSparK. Chỉ thấy nửa xa của hai dấu kề, caption mBART và vị trí tương đối của dấu. Đích giữa được lấy mẫu về 12 frame và độ dài native đi qua một kênh log-duration riêng. Ghép hai người theo caption chuẩn hóa, toàn bộ chuỗi gloss và vị trí xuất hiện. Hai fold giữ ngoài lần lượt **3 và 7 signer**, đồng thời loại khỏi train tất cả caption hoặc toàn chuỗi gloss của dev trong fold. Còn **88 và 179 cặp dev**, tổng **267 cặp trên 55 caption**. Bootstrap ghép cặp theo caption qua cả hai fold. Việc giữ ngoài áp dụng cho predictor, PCA và chuẩn hóa. Checkpoint Sign-JEPA có sẵn được pretrain trước khi tạo fold, nên tập pretrain có thể gồm các signer giữ ngoài của pilot. [Mã chuẩn bị](../../../configs/experiments/morae_slp/prepare_repeat_masked_signs.py) · [Mã pilot](../../../configs/experiments/morae_slp/pilot_repeat_masked_signs.py).

Giữ cùng mô hình điều kiện và sáu mẫu 64 chiều. Đích chính của mọi arm là hình học gồm khoảng cách đầu ngón chuẩn hóa, hướng cổ tay, quỹ đạo cổ tay và log-duration. Loss dùng energy score với bản cùng người hoặc trung bình điểm theo hai bản quan sát. Head phụ hồi quy đặc trưng hình học hoặc Sign-JEPA, cùng 64 chiều và trọng số. Các arm dùng chung chỉ số train, seed, số tham số, budget 2.000 update và biến ngẫu nhiên đánh giá. Chấm lại hình học ở không gian chuẩn hóa trước PCA. Energy score đánh giá phân phối điểm trong không gian đặc trưng này. Các mẫu 64 chiều chưa được giải mã thành pose. [Energy score để huấn luyện mô hình sinh](https://jmlr.org/papers/v25/23-0038.html) · [Số liệu đầy đủ theo fold](../../../results/morae_slp_repeat_masked_signs_20261130.json).

| Head phụ và số bản tham chiếu | Energy ↓ | Khoảng cách hình ngón ↓ | Phân tán mẫu | Sai số log-duration ↓ | Thắng đối chứng caption ↑ |
|---|---:|---:|---:|---:|---:|
| Hình học, 1 bản | 0,7905 | 1,1165 | 1,128 | 0,4547 | 56,7% |
| Hình học, 2 bản | 0,7900 | 1,1277 | 1,184 | 0,4214 | 56,2% |
| Sign-JEPA, 1 bản | 0,8022 | 1,1476 | 1,149 | 0,4250 | 53,4% |
| Sign-JEPA, 2 bản | 0,7853 | 1,1302 | 1,157 | 0,4174 | 54,5% |

Đối chứng caption có **178 cặp** mà đích dương và đích âm cùng người ký, lệch dấu giữa và toàn chuỗi gloss, trùng đúng một dấu kề và khớp gần độ dài. Giữ nguyên pose ngữ cảnh và nhiễu khi đổi caption. Chỉ có hai mẫu trùng cả hai dấu kề, nên báo riêng. Chênh energy giữa Sign-JEPA và hình học ở điều kiện hai bản là **−0,0047 [−0,0206, 0,0119]**. Hình học hai bản cải thiện log-duration **−0,0333 [−0,0665, −0,0007]**, đồng thời tăng phân tán **+0,0564 [0,0319, 0,0787]**. Tương tác head × số bản trên energy là **−0,0164 [−0,0378, 0,0059]**. Chưa đủ bằng chứng để chuyển cả head Sign-JEPA và mục tiêu hai bản vào huấn luyện generator. [Số liệu chênh ghép cặp](../../../results/morae_slp_repeat_masked_signs_20261130.json).

### Đo đặc trưng đích và hoán đổi biến thiên giữa caption

Cho oracle đọc pose thật của dấu đã che từ người ký nguồn, rồi hỏi đặc trưng nào xếp bản đúng khác người cao hơn bản sai. Trên 178 cặp trùng đúng một dấu kề, hình ngón đúng **91,0% [86,6%, 94,7%]**, quỹ đạo cổ tay **82,0% [76,8%, 86,9%]**, toàn bộ hình học **92,7% [89,3%, 96,0%]** và Sign-JEPA **95,5% [91,9%, 98,4%]**. Hạng 64 cho **92,1%** hình học và **94,9%** Sign-JEPA. CI ghép cặp của chênh hạng 64 là **−1,3 đến +7,0 điểm phần trăm**. Log-duration riêng chỉ **9,0%**, vì thời lượng hai người ký cùng dấu có thể khác trong khi đối chứng âm được chọn có caliper độ dài. Điều đáng theo đuổi là khoảng cách từ oracle trên pose thật tới **53–57%** của predictor. Còn thiếu bằng chứng cho thấy thay representation tự nó thu hẹp khoảng cách này. [Mã oracle](../../../configs/experiments/morae_slp/probe_repeat_masked_variation.py) · [Số liệu oracle](../../../results/morae_slp_repeat_masked_variation_20261130.json).

Khoảng cách giữa hai bản dev trung bình **0,846**, thấp hơn khoảng cách giữa các mẫu ở cả bốn arm. Với cùng điểm trung tâm dự đoán, giữ nguyên sáu residual từng nhóm và hoán đổi chúng sang caption khác. Energy gốc trừ hoán đổi bằng **+0,0007 [−0,0040, 0,0054]** ở hình học một bản và **−0,00002 [−0,0056, 0,0053]** ở Sign-JEPA hai bản. Rescale trung bình cùng mức phân tán giữa hai bản train sau PCA làm energy xấu đi khoảng **0,069–0,073**. Điểm này thưởng độ phân tán lớn hơn trong phép thử khi trung tâm dự đoán còn sai. Hai CI của hoán đổi chứa 0, nên bằng chứng về biến thiên theo caption còn yếu. Phân tán tham chiếu từ cặp khác người chỉ đại diện một phần bất định có điều kiện. CI theo caption áp dụng cho permutation cố định đã dùng. [Đối chứng phân tán](../../../results/morae_slp_repeat_masked_variation_20261130.json).

### Thêm ràng buộc thứ hạng từ hoán đổi caption

Tạo **4.531 và 4.689 bộ ba train** cùng quy tắc đối chứng âm trùng một dấu kề. Cả hai arm dùng chung mô hình, 2.000 update, loss hai bản, head hình học và thêm loss hình ngón tới người ký thứ hai. Arm thử nghiệm thêm một margin mềm yêu cầu kết quả với caption thật gần hình ngón của dấu thật hơn, và kết quả khi đổi caption gần đích của dấu thay thế hơn. Cả hai thấy đúng input pose và caption, dùng cùng nhiễu cho hai caption. Điều này đo tác động của loss thứ hạng khi giữ mức giám sát hình học dương.

Nhãn đối chứng trên dev thắng **55,1%** khi chỉ dùng loss hình ngón và **52,2%** khi thêm thứ hạng, chênh ghép cặp **−2,8 điểm phần trăm [−7,3; +1,7]**. Khi chỉ chấm hình ngón, chênh **−3,4 điểm [−7,4; +0,6]**. Energy đổi **+0,0048 [−0,0117; +0,0214]**. Dùng cùng official dev làm phép thăm dò cơ chế sau factorial ở trên. TMR đã dùng contrastive loss cho text–motion, SegMo dùng ở mức đoạn và SignTok đưa căn chỉnh từ vào tokenizer. Loss thứ hạng này chưa tạo cải thiện thực nghiệm đủ để làm trụ cột của phương pháp. [Kết quả](../../../results/morae_slp_repeat_masked_contrast_20261130.json) · [TMR](https://arxiv.org/abs/2305.00976) · [SegMo](https://openaccess.thecvf.com/content/WACV2026/papers/Dang_SegMo_Segment-aligned_Text_to_3D_Human_Motion_Generation_WACV_2026_paper.pdf) · [SignTok](https://arxiv.org/abs/2611.23944).

### Dư địa chọn dấu và gán dấu vào đúng thời điểm

Giữ kho train ngoài fold và cùng một phép lấy tối đa sáu exemplar trong gloss đã chọn. Điểm lấy mẫu dùng cosine mBART, pose ngữ cảnh đã che và sai khác vị trí tương đối. Chỉ đổi nguồn chọn gloss. Chấm hình học trên **248/267 cặp** có gloss thật trong kho train, và chấm phân biệt trên **152/178 cặp** cũng có gloss âm trong kho. Nhánh kNN bỏ phiếu top 32. Nhánh SignSparK dùng chuỗi dự đoán từ caption đã công bố, gán dấu có hỗ trợ trong kho gần vị trí tương đối nhất. Oracle vị trí chọn đúng nếu dấu có mặt trong chuỗi đó, còn lại dùng gán vị trí thường. Oracle đầy đủ biết gloss thật; đối chứng sai dùng gloss âm. Mọi nhánh đều dùng vị trí tương đối lấy từ mask gốc của phép thử. [Mã đối chứng](../../../configs/experiments/morae_slp/probe_repeat_gloss_oracle.py) · [Kết quả theo fold](../../../results/morae_slp_repeat_gloss_oracle_20261130.json) · [Dự đoán SignSparK CSL-Daily](https://huggingface.co/LionelLow/SignSparK_Retrieval/tree/main/predictions/CSL-Daily).

| Nguồn chọn gloss, cùng kho và cùng cách lấy mẫu | Energy ↓ | Khoảng cách hình ngón ↓ | Thắng đối chứng ↑ |
|---|---:|---:|---:|
| kNN caption và pose kề | 0,8868 | 1,1596 | 47,4% |
| SignSparK, gán theo vị trí tương đối | 0,8078 | 1,0200 | 67,1% |
| SignSparK, oracle gán vị trí | 0,6513 | 0,8329 | 84,9% |
| Oracle gloss thật | 0,5535 | 0,7179 | 90,8% |
| Gloss đối chứng sai | — | — | 5,3% |

SignSparK chứa gloss đúng đâu đó trong chuỗi ở **74,2% [68,5%, 79,4%]** cặp, còn gán theo vị trí tương đối đạt **36,3% [28,3%, 44,3%]**. Giữ nguyên danh sách và chỉ thay bộ chọn bằng oracle hạ sai số hình ngón **0,187 [0,141, 0,236]** và tăng tỷ lệ thắng **17,8 điểm phần trăm [11,3, 24,7]**. Khoảng này là dư địa của **quyết định gloss tại đoạn**, điều kiện trên kho train và mask thật. Hai nguồn dự đoán có độ mạnh khác nhau, còn chênh giữa hai arm SignSparK tránh thay nguồn danh sách. Toàn phép thử vẫn có pose kề thật, pseudo-alignment và điều kiện gloss phải có trong kho. Chuyển sang motion sinh từ caption cần đo lại từng yếu tố. [Kết quả ghép cặp](../../../results/morae_slp_repeat_gloss_oracle_20261130.json).

### Thiết kế ứng viên và phép kiểm định

**Câu hỏi ưu tiên.** Có thể học một bộ chọn dấu và thời điểm dùng tín hiệu đã thấy ngoài fold, sao cho thu hồi được phần dư địa của oracle vị trí khi đầu vào là motion sinh? Điều này kiểm tra một giả thuyết cụ thể hơn so với thêm embedding plan vào DiT. Trong phép thử Phoenix ở trên, embedding plan oracle chỉ hạ JPE tay khoảng 0,19%. Vì vậy cần đo khả năng đưa mục từ vào đầu ra bằng thay đổi có thể quan sát ở hình học, trước khi tăng kích thước mô hình.

1. **Ước lượng cùng lúc dấu và biên.** Dùng chuỗi ứng viên từ caption và timeline coarse ngoài fold để chấm từng bộ ba gloss, thời điểm bắt đầu, thời điểm kết thúc. Fit bộ chấm bằng các dấu thật và phủ định cùng chuỗi nhưng ở sai slot. Cố định prior độ dài, sau đó tách tác động của văn bản, chuyển động cổ tay coarse và thứ tự bằng các đối chứng bỏ từng tín hiệu. Thử trên caption và signer chưa dùng để chọn cấu hình. Các nhánh đang so phải dùng đúng cùng một danh sách ứng viên.
2. **Ràng buộc đầu ra theo các bản ký phù hợp.** Từ mỗi dấu đã chọn, lấy các exemplar train khác người, điều kiện trên chuyển động trước và sau. Dùng các bản phù hợp để định nghĩa một miền endpoint cho hình ngón, hướng và quỹ đạo cổ tay. Ưu tiên đầu tiên là kiểm tra phép chiếu đến miền đó có tác động lên tay của pose sinh khi giữ nguyên thân và biên đoạn. Sau đó mới so phép chiếu trực tiếp cùng một trường flow học vận chuyển cục bộ với cùng điểm đầu, đích, seed và ngân sách NFE. V3 và SignSparK là đối chứng gần. SignSparK đã dùng keyframe thưa với CFM. Đóng góp tiềm năng nằm ở cách nhận diện bất định của quyết định theo đoạn và tác động của quyết định đó lên endpoint quan sát được. [Flow Matching](https://arxiv.org/abs/2210.02747) · [SignSparK](https://arxiv.org/abs/2603.10446).
3. **Điều kiện mở rộng.** So bộ chọn với gán theo vị trí, danh sách hoán đổi, oracle cùng danh sách và cùng bộ chọn với donor trực tiếp. Chấm độ chính xác slot, hình tay của từng bản được giữ ngoài, ngoài vùng tác động và dịch ngược theo caption. Giữ V3 năm bước và thêm so sánh JPE/PA với cùng manifest trên dev cả hai corpus. Thử nghiệm trên mask CSL lặp đã được dùng để chọn hướng, nên lần xác nhận cơ chế cần một cohort khác. Benchmark official giữ cho cấu hình đã chọn qua dev.

## Đọc mục từ theo đoạn trên motion đã sinh

### Đo thông tin chỉ vị trí trong cùng một chuỗi ứng viên

Phép kiểm tra chuyển từ pose kề thật sang motion sinh chỉ từ caption. Huấn luyện bộ đọc theo frame trên rollout native ngoài fold của trường compact ba bước, từ **1.931 clip PHOENIX-2014T và 12.930 clip CSL-Daily**. Loại caption và toàn chuỗi gloss trùng official dev trước khi học. Hiệu chỉnh trên 240 clip train giữ ngoài theo caption và chuỗi gloss, với chèn, xóa và thay gloss mô phỏng lỗi ứng viên. Phần reference cùng kiến trúc học từ pose thật đã căn về timeline train. Kết quả chính dùng **185 clip Phoenix** và **713 clip CSL** có mốc; 713 clip loại các caption CSL đã dùng ở phép thử dấu che. Điều kiện loại trùng áp dụng cho bộ đọc và độ dài. Người ký có thể xuất hiện ở cả fit lẫn dev, và các checkpoint sinh pose có quy trình huấn luyện riêng. [Mã thí nghiệm](../../../configs/experiments/morae_slp/pilot_segmental_grounding.py).

Bộ đọc nhận một lân cận motion ngắn và chấm các gloss thuộc cùng chuỗi. Hai cấu hình dùng pose thân/mặt, hoặc bổ sung hướng cổ tay và hình học bàn tay từ FK. Áp quy hoạch động tìm dãy đoạn đơn điệu trên chuỗi cố định, với điểm bằng tổng bằng chứng theo frame cộng prior độ dài có shrinkage. Hiệu chỉnh độ mạnh bằng chứng và chi phí bỏ dấu trên train. Giữ cùng bộ giải khi chỉ dùng prior, dùng pose đúng thứ tự, dịch vòng bằng chứng một phần ba clip hoặc lấy điểm trung bình cả clip. Với chuỗi thật, giữ toàn bộ dấu để đo sai số thời gian, kể cả hai lần xuất hiện cùng gloss. Hướng tương tự đã có trong căn đoạn hành động với transcript và CTC/segmental CRF trong nhận dạng tiếng nói. Phép thử ở đây đo khả năng đọc dấu trong **pose đã sinh**, dưới cùng danh sách từ caption và có đối chứng bỏ tín hiệu motion. [Mã bộ đọc và bộ giải](../segmental_grounding.py) · [NeuralNetwork-Viterbi](https://arxiv.org/abs/1805.06875) · [CTC và segmental CRF](https://arxiv.org/abs/1702.06378).

| Cùng chuỗi SignSparK, tỷ lệ frame đúng gloss ↑ | Phoenix | CSL |
|---|---:|---:|
| Chia đều | 36,36% | 38,43% |
| Prior độ dài | 37,74% | 39,61% |
| Prior + thân/mặt V3 | 37,77% | 38,27% |
| Prior + có hình học tay V3 | 38,03% | 38,26% |
| Cùng bộ đọc, dịch thời gian | 36,72% | 35,72% |
| Cùng bộ đọc, dùng trung bình cả clip | 37,70% | 39,24% |
| Bộ đọc riêng học và chấm trên pose thật | 55,77% | 57,63% |

Chênh thời gian thật trừ prior với tay V3 là **+0,29 điểm phần trăm [−0,47, +1,04]** ở Phoenix và **−1,35 [−2,21, −0,51]** ở CSL. So với dịch vòng, cả hai tốt hơn lần lượt **+1,31** và **+2,54** điểm. Vị trí trong motion sinh có tín hiệu, nhưng bộ đọc chưa khai thác được lợi thế so với prior độ dài. Khi biết đúng chuỗi gloss, dùng tay V3 cho **68,56%** và **62,93%** frame đúng lần xuất hiện dấu, với prior **68,41%** và **70,40%**. Bộ đọc riêng trên pose thật đạt **86,90%** và **87,32%**. Khi giữ đúng trọng số của bộ đọc học từ coarse và chỉ đổi đầu vào sang pose thật, điểm CSL tăng từ **38,26% lên 43,39%** ở điều kiện chuỗi dự đoán. Điều này đặt giới hạn lên giả thuyết rằng thay bộ giải thời gian là đủ. Bootstrap lấy trung bình clip theo caption và dùng caption làm đơn vị lấy mẫu lại. [Số liệu Phoenix](../../../outputs/morae_slp/segmental_grounding/phoenix/summary.json) · [Số liệu CSL](../../../outputs/morae_slp/segmental_grounding/csl/summary.json).

### Tác động của đặt mốc lên JPE và PA trên toàn dev

Giữ đúng danh sách SignSparK, pose V3 native năm bước, cùng danh tính từng donor train, cùng mức nội suy 0,70 và cùng taper. Các nhánh chỉ đổi vùng áp donor. Dấu bị bỏ hoặc đoạn dưới bốn frame sẽ không áp donor. Oracle dùng nhãn theo frame để tìm đoạn trong cùng danh sách và dùng chia đều ở clip thiếu mốc. Do đó oracle có cả tác động của bỏ dấu và di chuyển biên, giới hạn trong kho exemplar cố định của phép thử. [Mã dựng và chấm pose](../../../configs/experiments/morae_slp/render_segmental_grounding.py).

| Toàn bộ official dev, JPE tay / PA tay ↓ | Phoenix, 519 clip | CSL, 1.077 clip |
|---|---:|---:|
| V3 | 6,903 / 1,345 | 7,784 / 1,419 |
| Donor, chia đều | 6,752 / 1,338 | 7,546 / 1,403 |
| Donor, prior độ dài | 6,747 / 1,337 | 7,532 / 1,399 |
| Donor, prior + tay V3 | 6,751 / 1,335 | 7,514 / 1,390 |
| Donor, prior + tay V3 dịch vòng | 6,758 / 1,337 | 7,587 / 1,412 |
| Donor, oracle trong cùng danh sách | 6,736 / 1,334 | 7,447 / 1,371 |

So với prior, thêm tay V3 cho CSL giảm JPE **0,020 [0,005, 0,034]** và PA **0,0079 [0,0049, 0,0110]** ở bootstrap theo caption. Phoenix có CI chứa 0 cho cả hai. Vì gloss theo frame của nhánh đọc tay giảm ở CSL, giảm JPE/PA có thể đến từ đặt interpolant vào đoạn thuận hơn về hình học. Lợi ích của donor so với V3 lớn hơn lợi ích của bộ đọc mốc. Ngay cả oracle dùng gold cũng chỉ đo hiệu quả của định vị trong danh sách cố định, và **7,447 / 1,371** là điểm dev. Các số official test của SignNMFlow cần so trên đúng giao thức. [Hình học Phoenix](../../../outputs/morae_slp/segmental_grounding/phoenix/render/summary.json) · [Hình học CSL](../../../outputs/morae_slp/segmental_grounding/csl/render/summary.json).

Trên toàn dev, BT BLEU-4 của V3, donor chia đều và donor theo tay V3 là **12,483 / 12,495 / 12,694** ở Phoenix và **4,661 / 5,261 / 5,042** ở CSL. Biên ghép caption của nhánh đặt mốc theo tay so với V3 thay đổi **−0,027 [−0,057, 0,005]** và **−0,056 [−0,097, −0,017]**. Do vậy lựa chọn theo hình học ở CSL chưa tạo lợi ích đồng thời trên phép ghép caption. [BT Phoenix](../../../outputs/morae_slp/segmental_grounding/phoenix/backtranslation.json) · [BT CSL](../../../outputs/morae_slp/segmental_grounding/csl/backtranslation.json).

### Kiểm tra hình tay, băng thông và ranh giới

Đóng băng cùng một bộ đọc học từ pose thật. Với lõi 60% mỗi đoạn có mốc, xếp hạng gloss đúng trong số các gloss khác nhau của cùng câu, bỏ qua các lần xuất hiện lặp cùng nhãn. Tại cùng pha chuẩn hóa, chéo thân/mặt thật hoặc sinh với cổ tay trong hệ tọa độ thân và 30 khớp ngón thật hoặc sinh. Thay cổ tay qua chart SO(3), giữ nguyên kênh thân/mặt của mẫu nhận. Một đối chứng khác giảm các thành phần DCT của đặc trưng pose thật theo công suất quan sát của V3, giữ thành phần không đổi theo thời gian. Độ lệch chuẩn vận tốc đặc trưng giảm **0,543 → 0,385** Phoenix và **0,538 → 0,256** CSL, đạt cùng mức V3 trên hai corpus.

| Phương án đầu vào, top-1 trong lõi dấu ↑ | Phoenix | CSL |
|---|---:|---:|
| Pose thật | 79,14% | 84,33% |
| V3 | 43,99% | 36,11% |
| Coarse ba bước | 27,72% | 18,33% |
| Thân/mặt V3 với tay thật | 66,15% | 72,57% |
| Thân/mặt thật với tay V3 | 53,52% | 44,56% |
| Pose thật sau giảm băng thông | 76,96% | 81,64% |
| Pose thật warp sang V3, chấm mốc gốc | 57,04% | 53,29% |
| Cùng pose đã warp, chấm mốc warp tương ứng | 77,94% | 82,33% |

Thay tay thật khi giữ thân V3 tăng **22,16 [18,98, 25,37]** và **36,46 [34,83, 37,98]** điểm. Chuyển nhãn theo warp phục hồi **20,90 [17,57, 24,31]** và **29,03 [27,44, 30,64]** điểm trên cùng pose thật đã warp, cho thấy độ nhạy lớn của phép chấm với đồng hồ. Băng thông toàn cục tương đương V3 vẫn giữ phần lớn khả năng phân biệt khi đặc trưng theo pha đến từ pose thật. Đối chứng DCT thực hiện trên đặc trưng sau FK và không mô phỏng mọi dạng mất động học. Phép thay tay dùng pose thật ở cùng pha nên gain cùng lúc chứa cấu hình tay, quỹ đạo nội tại và thời điểm tương đối. Chúng khoanh vùng vấn đề trong tay và đồng hồ ở kết quả V3, còn toàn bộ joint distribution vẫn cần kiểm tra khi train. [Mã phép chéo và đối chứng](../../../configs/experiments/morae_slp/probe_segmental_cue_loss.py) · [Phoenix](../../../outputs/morae_slp/segmental_grounding/phoenix/cue_loss.json) · [CSL](../../../outputs/morae_slp/segmental_grounding/csl/cue_loss.json).

### Giả thuyết cần kiểm chứng trong trường sinh

**Câu hỏi.** Khi giữ cùng backbone và 5 NFE, loss trên **pose đã giải mã từ rollout** có làm xuất hiện dấu phân biệt được ở đúng đoạn hay chỉ làm tăng điểm bộ đọc được dùng để huấn luyện? Thử học theo đoạn có biên bất định. Dùng nhiều bản khác người của cùng gloss để tham chiếu hình ngón, hướng cổ tay và chuyển động, rồi đặt cạnh gloss cạnh tranh trong câu. Khi nhãn biên nhiễu, tính điểm trên một tập đoạn lân cận với prior độ dài xác định trước. Một thay đổi về pha nhỏ có thể được chấp nhận, còn gán gloss nhầm đoạn vẫn bị phạt. Cần chấm cả thời điểm theo mốc độc lập và khả năng phân biệt trong lõi đoạn để tránh cải thiện một chỉ số bằng cách dịch toàn bộ tay.

**Thiết kế thử đầu tiên.** Giữ thân/mặt và codec V3 cố định để định lượng khả năng can thiệp. Với cùng latent noise và ngân sách cập nhật, so supervision hình học, loss phân biệt gloss trên endpoint từ một trạng thái nội suy train, và cùng loss trên pose được sinh thực sự qua rollout. Ghép chuẩn gradient của loss phụ trong một holdout train, dùng cùng gloss và cùng mask thời gian ở các arm. Huấn luyện bộ đọc phụ trên pose thật đã chia theo signer hoặc văn bản, rồi đánh giá bằng bộ đọc độc lập và BT. Chỉ tăng quy mô nếu dấu được phân biệt tốt hơn trên scorer độc lập mà JPE/PA cùng cải thiện trên dev. SignTok dùng giám sát từ ở tokenizer và SOT sửa metric ghép noise–motion. Giả thuyết cần kiểm chứng ở đây là tác dụng của **vị trí đặt supervision trong quá trình sinh**, dưới cùng định nghĩa gloss và cùng hình học, khi pose đầu ra còn có sai số theo người ký và phase. [SignTok](https://arxiv.org/html/2611.23944v2) · [SOT](https://arxiv.org/html/2611.33818v1).

Trong tập đã có mốc, cặp câu tự nhiên chỉ đổi đúng một gloss ở giữa còn **37 cặp train / 1 dev** trên Phoenix và **22 train / 0 dev** trên CSL sau chia theo caption. Khi yêu cầu cùng ít nhất hai người ký cho hai câu, train còn **0 và 17**. Học chính từ đối chứng giữa các đoạn có sẵn trong câu và giữ đúng caption của mỗi pose. Phép đổi đúng một ô gloss trên cùng trạng thái sinh phù hợp để đo can thiệp trong mô hình. Chấm đúng nghĩa toàn câu vẫn cần caption tự nhiên và scorer độc lập. [Mã audit](../../../configs/experiments/morae_slp/audit_segmental_caption_pairs.py) · [Số liệu cohort](../../../results/morae_slp_segmental_caption_pairs_20261130.json).

### Loss gloss trong trường sửa tay

Pilot đặt loss gloss trực tiếp lên endpoint tay dự đoán trong trường hiệu chỉnh nhận pose coarse đã sinh ngoài fold. Giữ cùng trường, donor, lịch train, seed và loss pose–vận tốc–đồng hồ. Nhánh thêm loss dùng bộ đọc thật đã đóng băng, chấm qua FK khả vi trên tay đã cập nhật. Với cả hai nhánh, suy luận giữ mốc chia đều của chuỗi SignSparK và **3 NFE coarse + 2 NFE tay**. Đây là phép thử trên cùng pose coarse trong cả hai nhánh. Gradient đi qua endpoint dự đoán trong train, còn hai bước tay lúc suy luận là rollout thực để chấm. Dùng hai bộ đọc CTC độc lập đã huấn luyện trước đó và không dùng trong loss. [Mã pilot](../../../configs/experiments/morae_slp/pilot_segmental_lexical_endpoint.py).

| 160 clip dev Phoenix | JPE tay ↓ | PA tay ↓ | WER từ hai bộ đọc độc lập ↓ |
|---|---:|---:|---:|
| Coarse ba bước | 7,504 | 1,462 | 97,15% / 97,40% |
| Sửa tay với loss hình học | 7,493 | 1,476 | 96,22% / 95,47% |
| Thêm loss gloss trên endpoint | 7,408 | 1,528 | 94,46% / 93,12% |

Loss gloss hạ JPE tay **0,085 [0,042, 0,130]** và WER nội bộ giảm trên cả hai bộ đọc. PA tay tăng **0,052 [0,042, 0,062]**. JPE thân thay đổi dưới **0,0001**. Qua một seed, việc bộ đọc độc lập cũng cải thiện cho thấy tín hiệu chuyển được sang scorer khác. Độ lớn tuyệt đối của WER vẫn cao và PA xấu đi, nên đây là bằng chứng về can thiệp có tác dụng, với đánh đổi hình học cần giải quyết. Trọng số loss gloss **0,08** được chọn trước pilot, chưa được ghép theo chuẩn gradient. [Số liệu đầy đủ](../../../outputs/morae_slp/segmental_grounding/phoenix/endpoint_loss/scores.json).

Chạy lại cả hai nhánh với cùng loss phụ hình ngón. Loss mới so khoảng cách từng cặp cổ tay–đầu ngón và đầu ngón–đầu ngón đã chuẩn hóa, trọng số **0,12**, ở endpoint với đích thật đã căn. Khi cả hai nhánh dùng loss này, gloss giảm JPE **0,113 [0,062, 0,166]** và giảm WER từ **96,47% / 96,39%** xuống **94,96% / 93,95%**. PA vẫn tăng **0,029 [0,021, 0,038]**. Nhánh gloss có loss hình ngón đạt **7,423 / 1,494**, so với **7,408 / 1,528** của gloss trước đó. Hình ngón làm nhỏ phần đánh đổi ở cohort thăm dò này. Một trường sửa tay vẫn chưa hạ đồng thời PA và JPE so với phương án hình học. [Đối chứng hình ngón](../../../outputs/morae_slp/segmental_grounding/phoenix/endpoint_shape/scores.json).

Trên cùng 160 clip, BT BLEU-4 nội bộ là **3,755** ở coarse, **4,112** ở loss hình học và **5,557** ở loss gloss. Khi có loss hình ngón, BLEU-4 là **2,738 / 4,368**. Với loss gloss 0,08, biên ghép đúng caption thay đổi **+0,047 [−0,011, 0,106]** so với coarse. Kết quả BT bổ sung bằng chứng cho khả năng chuyển qua scorer, với bất định về biên và mức tăng PA đã đo. [Dịch ngược trên cohort train loss](../../../outputs/morae_slp/segmental_grounding/phoenix/endpoint_backtranslation.json).

**Quyết định.** Ưu tiên huấn luyện trường sinh tạo dấu phân biệt được bằng tay, theo dõi PA như ràng buộc cần thỏa cùng lúc. Bước đầu có thể dùng tập endpoint được chấp nhận từ nhiều người thực hiện cùng gloss và điều kiện lân cận, thay vì dồn khoảng cách tới một hình tay duy nhất. Ghép cùng định nghĩa gloss và hình học giữa nhánh chấm endpoint ở đường nội suy và nhánh chấm rollout đủ bước. Đo đồng thời PA, JPE, bộ đọc ngoài mục tiêu train và biên ghép caption trên cả hai corpus. So với bản có loss hình ngón đơn, yêu cầu giảm PA và giữ mức đọc được thông tin lexical trước khi chọn cấu hình đi tiếp. Corpus train và cách cắt đoạn hiện có giới hạn cho đối chứng qua cặp câu tự nhiên. [Kết quả tổng hợp và CI](../../../results/morae_slp_segmental_grounding_20261130.json).

## Huấn luyện bước sửa tay thứ hai trên trạng thái đã sinh

### Tách nguồn trạng thái và số bản tham chiếu

Ở cùng kiến trúc trường tay, giữ hai lần gọi với thời điểm 0 và 0,5, cùng seed, chuỗi gloss, donor, lưới 61 frame và số lần cập nhật. Đặt $u_0$ là residual donor cộng nhiễu, $hat u_1^{(0)}$ là endpoint được dự đoán ở lần gọi đầu, $u_1$ là residual của pose thật đã căn. Nhánh nội suy nhận $(u_0+u_1)/2$ ở lần gọi thứ hai. Hai nhánh rollout nhận $(u_0+hat u_1^{(0)})/2$, lần lượt ngắt và giữ gradient qua endpoint lần đầu. Tất cả chấm hai endpoint bằng cùng lỗi quay và chấm endpoint cuối bằng cùng lỗi chuyển động, PA và gloss trong đối chiếu chính. Suy luận luôn hai bước tay sau ba bước coarse, dùng chuỗi SignSparK được dự đoán và chia đều thời gian. Nhánh đối chứng rollout hình học bỏ loss gloss. Số lần gọi huấn luyện ngang nhau, còn chi phí backward của nhánh truyền gradient qua cả hai lần gọi cao hơn. [Mã huấn luyện](../../../configs/experiments/morae_slp/pilot_rollout_hand.py) · [Self Forcing](https://arxiv.org/abs/2506.08009) · [AnyFlow](https://arxiv.org/abs/2605.13724) · [Self-OPD](https://arxiv.org/abs/2608.26872).

Thay khoảng cách 30 cặp điểm bằng lỗi Procrustes trên **đủ 21 khớp mesh mỗi tay** của SOKE. Chỉ skin 1.479 vertex có trọng số trong regressor tay, giữ đúng skinning của bộ chấm. Sai lệch tối đa so với dựng đầy đủ trên tám pose ngẫu nhiên là $2,98\cdot10^{-7}$ m. Lỗi huấn luyện lấy RMS điểm theo từng tay sau khi căn similarity hợp lệ, ở 16 frame. Tách gradient của nghiệm SVD vì nó cực tiểu hóa sai số bình phương theo phép căn. Bộ chấm dev vẫn dùng sai số Euclid trung bình trên tất cả frame và DTW chuẩn. [FK khả vi](../../../src/slp/fingertip_fk.py) · [Lỗi căn và logic nửa bước](../rollout_hand.py).

CSL có **12.451/12.930** clip train tìm được bản khác người ký cùng caption chuẩn hóa và đúng toàn chuỗi gloss. Phoenix có **8/1.931**. Vì vậy CSL thêm hai arm nội suy và rollout có tham chiếu thứ hai. Căn từng vị trí theo pha nội tại của lần xuất hiện gloss và chọn một bản thay thế cố định cho mỗi clip. Lỗi tham chiếu gồm một nửa tới bản gốc và một nửa soft-min qua hai lỗi toàn clip, với nhiệt độ 0,20 cm. Trọng số soft-min dùng chung trên các frame và hai tay, tránh chuyển người ký tùy frame. Với clip thiếu bản thay thế, công thức trở về đúng loss một đích. Loss quay, vận tốc và gloss vẫn giữ bản mục tiêu gốc. Mục tiêu này kiểm tra việc chấp nhận biến thiên quan sát khi học hình tay. Phép kiểm tra độ đa dạng giữa các lần lấy mẫu là câu hỏi khác. [Mã căn và tổng hợp](../../../configs/experiments/morae_slp/pilot_rollout_hand.py) · [DLow, đánh giá nhiều đích motion](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123540324.pdf).

| 160 clip dev/corpus, cùng coarse compact, JPE / PA tay ↓ | Phoenix | CSL |
|---|---:|---:|
| Coarse ba bước | 7,504 / 1,462 | 8,705 / 1,690 |
| Nội suy | 7,496 / 1,481 | 8,481 / 1,623 |
| Rollout ngắt gradient | 7,433 / 1,471 | 8,418 / 1,601 |
| Rollout giữ gradient | 7,434 / 1,471 | 8,416 / 1,601 |
| Rollout chỉ dùng hình học | 7,448 / 1,449 | 8,475 / 1,593 |
| Nội suy, hai bản tham chiếu | — | 8,479 / 1,613 |
| Rollout, hai bản tham chiếu | — | 8,425 / 1,603 |

So với nội suy, rollout giữ gradient giảm JPE **0,063 [0,025, 0,100]** và PA **0,0105 [0,0044, 0,0167]** ở Phoenix, giảm **0,066 [0,025, 0,108]** và **0,0223 [0,0149, 0,0299]** ở CSL. CI của hiệu giữa hai biến thể rollout chứa 0 trên cả hai corpus. Lợi ích đo được phù hợp với việc dùng trạng thái sẽ xuất hiện ở suy luận. Tín hiệu về việc truyền gradient ngược qua bước trước còn yếu ở độ sâu hai lần gọi.

Trên CSL, hai bản hạ PA **0,0105 [0,0062, 0,0148]** khi nội suy, còn PA tăng **0,0027 [0,0009, 0,0045]** khi rollout. Tương tác theo cặp **+0,0131 [0,0084, 0,0181]**. Dung sai toàn clip với hai bản và việc thay nguồn trạng thái có tác động phụ thuộc lẫn nhau. Thêm gloss vào rollout với một đích hạ JPE CSL **0,058 [0,030, 0,087]** nhưng tăng PA **0,0082 [0,0048, 0,0116]**. Ở Phoenix, mức tăng PA là **0,021 [0,016, 0,027]** và CI JPE chứa 0. WER từ hai bộ đọc độc lập rất cao ở coarse, và vài chênh nhỏ theo rollout đổi dấu giữa hai bộ đọc. Kết quả này dùng một seed. CI lấy mẫu lại caption để đo độ bất định theo cohort. [Phoenix](../../../outputs/morae_slp/rollout_hand/phoenix/scores.json) · [CSL](../../../outputs/morae_slp/rollout_hand/csl/scores.json).

Lặp hai arm chính trên cùng cohort Phoenix với seed 3141. Hiệu rollout trừ nội suy là **+0,0074 JPE [−0,0247, +0,0408]** và **−0,0125 PA [−0,0178, −0,0071]**. Lợi ích PA lặp lại. Ưu thế JPE ở seed 1627 chưa lặp lại, và mức WER hai bộ đọc lần lượt tăng **0,17 và 1,09 điểm phần trăm** ở seed 3141. Đây là hai lần fit độc lập trên cùng dữ liệu, định lượng độ nhạy seed trong cùng cohort. [Seed 3141](../../../outputs/morae_slp/rollout_hand/phoenix/seed3141/scores.json).

### Can thiệp nguồn trạng thái ở bước thứ hai

Dùng 240 clip thuộc nhóm caption train đã giữ ngoài khi fit trên mỗi corpus. Giữ cùng lần gọi đầu và ghép ba trạng thái vào lần gọi thứ hai: trạng thái được sinh, trạng thái có hiệu chỉnh theo đích thật, và hiệu chỉnh tráo từ clip có chuỗi gloss khác. Ghép RMS của hai hiệu chỉnh trong vùng có donor và giới hạn hệ số rescale ở 4. RMS trung bình khoảng 0,11 rad cho cả hai điều kiện. Chấm cùng 16 frame bằng RMS tay sau Procrustes với pose thật đã căn. Phép này dùng đích thật trong điều kiện oracle để phân tích, với bộ sinh thực tế dùng trạng thái của chính nó.

| Thay đổi lỗi RMS tay sau căn, cm, so với trạng thái được sinh | Phoenix | CSL |
|---|---:|---:|
| Học nội suy, đưa trạng thái oracle | −0,411 | −0,542 |
| Học nội suy, đưa hiệu chỉnh tráo | +0,181 | +0,232 |
| Học rollout, đưa trạng thái oracle | +0,055 | +0,030 |
| Học rollout, đưa hiệu chỉnh tráo | +0,007 | +0,004 |
| Học rollout, dừng ở endpoint lần gọi đầu | +0,006 | +0,010 |

Với nội suy lý tưởng, midpoint chứa một nửa biến đích, nên có thể suy đích bằng cách trừ phần nguồn. Mức nhạy lớn với cả đích đúng và hiệu chỉnh tráo phù hợp với cơ chế này. Nhánh rollout giảm mức nhạy nhưng cũng hạ tác dụng thực tế của lần gọi thứ hai. PA từ lần gọi đầu đến lần gọi thứ hai giảm **0,0062 [0,0037, 0,0089]** và **0,0097 [0,0056, 0,0139]** cm trong phép đo theo frame. Kết quả thúc đẩy đối chứng 4 bước V3 + 1 bước tay ở cùng tổng 5 NFE. [Mã can thiệp](../../../configs/experiments/morae_slp/diagnose_rollout_midpoint.py) · [Phoenix](../../../outputs/morae_slp/rollout_hand/phoenix/midpoint.json) · [CSL](../../../outputs/morae_slp/rollout_hand/csl/midpoint.json).

### Chuyển sang V3 với cùng ngân sách NFE

Sinh lại V3 với ba và năm bước Euler dùng cùng noise theo clip, dự đoán độ dài và CFG 1. Nhiệt độ 1 ở Phoenix và 0,7 ở CSL. Trên Phoenix dùng đúng text cache và độ dài của baseline năm bước; trên CSL dùng cùng runtime cho cả hai ngân sách. So lại với archive cũ, 160/160 clip Phoenix có cùng độ dài và sai khác đặc trưng chuẩn hóa trung bình 0,00164, còn 150/160 clip CSL trùng độ dài, 10 clip lệch đúng một frame. Mọi hiệu số chính dùng các arm mới sinh cùng runtime. Tái tạo thư viện donor và kiểm tra toàn bộ tensor trùng atlas dùng khi fit. Chọn donor theo ba bước V3 và caption, nên phép 3+2 không phụ thuộc pose V3 năm bước. V3 và trường tay khác số tham số, và quy trình donor dùng chuỗi SignSparK dự đoán sẵn. Giữ số lần đánh giá trường ngang nhau trong so sánh 3+2 với 5. [Mã transfer](../../../configs/experiments/morae_slp/transfer_rollout_hand.py).

| 160 clip dev/corpus, JPE / PA tay ↓ | Phoenix | CSL |
|---|---:|---:|
| V3 năm bước | 7,170 / 1,403 | 7,883 / 1,431 |
| V3 ba bước | 7,092 / 1,372 | 7,830 / 1,424 |
| V3 ba bước + donor trực tiếp | 6,964 / 1,373 | 7,552 / 1,387 |
| V3 ba bước + trường nội suy | 7,155 / 1,420 | 7,754 / 1,450 |
| V3 ba bước + trường rollout | 7,030 / 1,405 | 7,672 / 1,419 |
| V3 ba bước + trường rollout hình học | 7,006 / 1,387 | — |
| V3 ba bước + trường rollout hai bản | — | 7,665 / 1,422 |

So với donor trực tiếp, trường rollout có thêm **0,066 [0,026, 0,108] JPE và 0,032 [0,025, 0,040] PA** ở Phoenix. CSL thêm **0,117 [0,071, 0,167] JPE và 0,032 [0,023, 0,041] PA**. WER donor là **79,85% / 79,68%** và **83,01% / 82,36%**, thấp hơn cả trường rollout và V3 năm bước ở hai bộ đọc. Số điểm cho phép bác bỏ lựa chọn trường đã fit trên coarse compact làm lớp sửa mặc định cho V3 ở hai cohort này. Để định lượng lỗi do chuyển miền cần một nhánh train có đầu vào từ V3 mạnh ngoài fold. [Phoenix](../../../outputs/morae_slp/rollout_hand/phoenix/transfer/scores.json) · [CSL](../../../outputs/morae_slp/rollout_hand/csl/transfer/scores.json).

Trên cùng 160 clip Phoenix, đổi phân bổ thành bốn bước V3 và một bước tay cho **7,034 / 1,419** với trường rollout và **7,024 / 1,401** với trường rollout chỉ hình học. Donor áp trực tiếp trên V3 bốn bước đạt **7,000 / 1,388**, còn donor trên ba bước đạt **6,964 / 1,373**. Trường một bước dùng đúng dự đoán endpoint đầu, theo động lực từ phép can thiệp giữa hai bước. Các điểm này phân xử cách phân bổ NFE với checkpoint đã fit. Đường lưới của Euler ba và bốn bước khác nhau, nên chưa quy được chênh cho một đoạn cụ thể của quỹ đạo. [Phép phân bổ 4+1](../../../outputs/morae_slp/rollout_hand/phoenix/transfer4/scores.json).

### Xác nhận donor trực tiếp trên toàn bộ dev

Đóng cấu hình donor theo đúng quy tắc đã dùng ở pilot, sau đó chạy trên toàn bộ 519 clip Phoenix và 1.077 clip CSL. So sánh V3 năm bước với V3 ba bước trước/sau donor để tách lợi ích của hai quyết định. Hai ngân sách dùng cùng noise theo clip và cùng độ dài dự đoán. Archive V3 năm bước CSL khớp từng điểm khi chạy lại đầy đủ. Phoenix khớp độ dài trên cả 519 clip, sai khác đặc trưng chuẩn hóa trung bình 0,00158. Dùng bộ đọc độc lập và dịch ngược với cùng scorer, báo biên ghép caption trên cặp gần nhau về thời lượng. Nhánh donor có 3 lần gọi trường V3 và phép nội suy hình học. Dự đoán gloss bằng SignSparK và truy hồi donor tạo thêm chi phí ngoài trường sinh.

| Toàn dev, JPE / PA tay ↓ | Phoenix, 519 clip | CSL, 1.077 clip |
|---|---:|---:|
| V3 năm bước | 6,902 / 1,346 | 7,784 / 1,419 |
| V3 ba bước | 6,838 / 1,320 | 7,733 / 1,410 |
| V3 ba bước + donor | 6,708 / 1,321 | 7,518 / 1,393 |

So với V3 năm bước, donor giảm JPE **0,197 [0,163, 0,233]** và PA **0,0250 [0,0185, 0,0315]** ở Phoenix, giảm **0,260 [0,220, 0,300]** và **0,0248 [0,0165, 0,0331]** ở CSL. Sau khi cố định đúng V3 ba bước, hiệu riêng của donor là **−0,132 JPE / +0,0008 PA** ở Phoenix và **−0,209 JPE / −0,0157 PA** ở CSL. CI PA của Phoenix chứa 0, nên phần lớn giảm PA so với năm bước đến từ đổi sampler. WER donor đạt **80,42% / 78,84%** và **83,54% / 83,76%**. Dịch ngược Phoenix cho BLEU-4 **12,549** so với **12,614** ở V3 năm bước và biên ghép caption **+0,018 [−0,015, 0,052]**. CSL cho **5,082** so với **4,661**, nhưng biên giảm **0,073 [0,031, 0,116]**. Mốc này là baseline dev cho phương pháp mới. [Geometry Phoenix](../../../outputs/morae_slp/rollout_hand/phoenix/direct_full/scores.json) · [Geometry CSL](../../../outputs/morae_slp/rollout_hand/csl/direct_full/scores.json) · [BT Phoenix](../../../outputs/morae_slp/rollout_hand/phoenix/direct_full/backtranslation.json) · [BT CSL](../../../outputs/morae_slp/rollout_hand/csl/direct_full/backtranslation.json).

So với donor có mốc học trên V3 năm bước của đợt trước, donor ba bước giảm **0,043 JPE [0,022, 0,062]** và **0,014 PA [0,011, 0,018]** trên đúng manifest Phoenix. Ở CSL, CI chứa 0 cho cả chênh JPE và PA. Chênh này tổng hợp cả số bước, mốc và hàm áp donor. Số liệu dev và nhãn đối chứng được lưu để các lượt sau có thể đối chiếu khi dọn checkpoint. [Kết quả tổng hợp](../../../results/morae_slp_rollout_hand_20261130.json).

### Câu hỏi phương pháp sau phép transfer

Trường sửa tay đã fit có thể khai thác donor, nhưng khi đưa lên V3 mạnh, kết quả ủng hộ giữ cấu trúc hình học của donor. Hướng cần phân xử là liệu flow có thể **sinh cả chuyển động với tập hình tay khả dĩ ngay trong điều kiện sinh**, và học cách hiện thực hóa chúng cùng chuyển động cổ tay, khi chỉ biết caption. Dùng đại diện tay từ nhiều người ký ở những đoạn có gloss và ngữ cảnh hỗ trợ. Học bộ chọn phân phối các đại diện theo câu, dự báo biên cùng điều kiện hình học, rồi sinh chuyển động liên tục có điều kiện. Giữ một đại diện tay nhất quán trong từng segment khi lấy mẫu, có phép chuyển pha ở biên. Khi số người ký thấp, cần dùng các lần xuất hiện cùng gloss khác câu và báo riêng ảnh hưởng coarticulation. 

Giả thuyết định lượng là việc biểu diễn **tập neo hình tay** theo gloss, bao gồm lựa chọn dạng và độ tin cậy, có thể khôi phục dấu trong thân V3 mà mức PA không tăng theo cách đã đo của loss gloss. Đối chứng cần cùng encoder văn bản, kích thước trunk và 5 NFE. So với neo theo một exemplar, neo trung vị, và donor áp trực tiếp. Thử trước trên CSL có nhiều bản độc lập. Đọc kết quả theo nhóm mức hỗ trợ atlas, và thử tráo cùng nhịp để xác nhận flow nhận đúng hình tay. SignSparK đã dùng keyframe thưa để điều kiện flow. Học âm vị học cho sinh 3D và truy hồi primitive kèm mô hình chuyển tiếp cũng đã có. Cần cho thấy tác dụng riêng của bất định hình tay và phase so với các đối chứng này trước khi xác lập đóng góp. [SignSparK](https://arxiv.org/abs/2603.10446) · [Phonology-Guided Motion Generation](https://arxiv.org/abs/2603.17388) · [Latent Pose Dynamics for Retrieval-Driven SLG](https://doi.org/10.1007/s44267-026-00136-y).

## Benchmark và tái lập

SignNMFlow công bố **JPE tay / PA tay** lần lượt **5,57 / 1,07** trên PHOENIX-2014T, **7,43 / 1,30** trên CSL-Daily, **9,72 / 2,07** trên How2Sign. Bảng baseline donor cố định ghi kết quả official test riêng với các pilot train/dev. So benchmark chính thức cần cùng manifest, fitting, FPS, cách tính PA, thời lượng và back-translator. ASL Citizen là cohort isolated để kiểm tra cơ chế. [Bảng 1–2 SignNMFlow](https://arxiv.org/html/2609.33339v1#S4).

Spectral Optimal Transport, công bố 25/11/2026, bổ sung khoảng cách DCT có trọng số tần số vào ghép minibatch CFM-OT. Hiệu quả BT phụ thuộc CFG và nhiều lợi ích đến từ nhánh bỏ điều kiện trong ablation CSL. SOT báo JPE/PA tay **6,06 / 0,97** Phoenix và **4,43 / 1,01** CSL. Hàng SignFlow cơ sở trong chính bảng đó là **6,52 / 1,00** và **4,51 / 1,03**, khác đáng kể với **6,21 / 1,20** và **8,82 / 1,65** của SignFlow trong bảng SignNMFlow. Tác giả SOT dùng biểu diễn 6D, 10 hệ số shape và BT tự huấn luyện. Giữ các số này là kết quả công bố theo từng giao thức và chấm lại cùng bộ đánh giá khi có dự đoán. Một khoảng cách DCT toàn chuỗi là đối chứng hiện hành cho bất kỳ phương pháp mới nào dựa trên động học. [SOT, bảng 1–3 và mục 3.2](https://arxiv.org/html/2611.33818v1#S3.SS2) · [SignNMFlow, bảng 1](https://arxiv.org/html/2609.33339v1#S3).

Các CLI có đầu vào và đầu ra tường minh. [Probe ASL 2D](../../../configs/experiments/morae_slp/probe_asl_handshape.py) · [Probe ASL 3D](../../../configs/experiments/morae_slp/probe_asl_3d_handshape.py) · [Flow và probe lịch nhiễu](../../../configs/experiments/morae_slp/pilot_articulator_clock.py) · [Oracle factorial](../../../configs/experiments/morae_slp/probe_wrist_hand_factorial.py) · [Completion](../../../configs/experiments/morae_slp/pilot_hand_completion.py).

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
external=outputs/morae_slp/lexical_bridge/phoenix/timeline/external
for corpus in phoenix csl; do
  cache="outputs/morae_slp/receiver_oof/$corpus"
  out="outputs/morae_slp/rollout_hand/$corpus"
  readers="outputs/morae_slp/lexical_bridge/$corpus"
  python -m configs.experiments.morae_slp.pilot_rollout_hand \
    --data "$corpus" --cache "$cache" --readers "$readers" --output "$out" \
    --teacher "outputs/morae_slp/segmental_grounding/$corpus/hands_reference.pt"
  python -m configs.experiments.morae_slp.diagnose_rollout_midpoint \
    --data "$corpus" --cache "$cache" --weights "$out"/{interpolation,rollout,detached}.pt \
    --output "$out/midpoint.json"
  case "$corpus" in
    phoenix)
      run=outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792
      extra=(--archive "$readers/rwth_multistream.tar.gz" --timeline-val "$readers/timeline/val.pt")
      plans="$external/dev_pres.txt"
      tau=1
      third=rollout_geometry
      ;;
    csl)
      run=outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412
      extra=(--train-spans "$external/csl_iso.train")
      plans="$external/csl_dev_pres.txt"
      tau=.7
      third=rollout_repeat
      ;;
  esac
  common=(--data "$corpus" --cache "$cache" --plans "$plans" --run "$run"
    --temperature "$tau" --readers "$readers" "${extra[@]}")
  python -m configs.experiments.morae_slp.transfer_rollout_hand "${common[@]}" \
    --weights "$out/interpolation.pt" "$out/rollout.pt" "$out/$third.pt" --output "$out/transfer"
  if [[ "$corpus" == phoenix ]]; then
    python -m configs.experiments.morae_slp.transfer_rollout_hand "${common[@]}" \
      --weights "$out/rollout.pt" "$out/rollout_geometry.pt" --receiver-steps 4 --output "$out/transfer4"
  fi
  python -m configs.experiments.morae_slp.transfer_rollout_hand "${common[@]}" \
    --clips 0 --output "$out/direct_full"
  PYTHONPATH=src:. third_party/MaDiS/.venv/bin/python \
    -m configs.experiments.morae_slp.score_completion_bt --data "${corpus}_smplx" \
    --checkpoint "outputs/bt/${corpus}_mbart/best.pt" --caption-assignment \
    --baseline "$out/direct_full/v3_five/generation.npz" \
    --variants "$out/direct_full"/{v3_three,direct_donor}/generation.npz \
    --output "$out/direct_full/backtranslation.json"
done
python -m configs.experiments.morae_slp.pilot_rollout_hand \
  --data phoenix --cache outputs/morae_slp/receiver_oof/phoenix \
  --teacher outputs/morae_slp/segmental_grounding/phoenix/hands_reference.pt \
  --readers outputs/morae_slp/lexical_bridge/phoenix --seed 3141 \
  --arms interpolation rollout --output outputs/morae_slp/rollout_hand/phoenix/seed3141
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for corpus in phoenix csl; do
  cache="outputs/morae_slp/receiver_oof/$corpus"
  out="outputs/morae_slp/segmental_grounding/$corpus"
  repeat=()
  if [[ "$corpus" == csl ]]; then
    repeat=(--repeat-cache outputs/morae_slp/repeat_masked_signs/csl/targets.pt)
  fi
  python -m configs.experiments.morae_slp.pilot_segmental_grounding \
    --data "$corpus" --cache "$cache" --output "$out" "${repeat[@]}"
  python -m configs.experiments.morae_slp.probe_segmental_cue_loss \
    --data "$corpus" --cache "$cache" --checkpoint "$out/hands_reference.pt" \
    --output "$out/cue_loss.json" "${repeat[@]}"
  python -m configs.experiments.morae_slp.render_segmental_grounding \
    --data "$corpus" --cache "$cache" --partitions "$out/partitions.pt" --output "$out/render" \
    --keep-poses uniform v3_hands_oof_ordered oracle_list
  PYTHONPATH=src:. third_party/MaDiS/.venv/bin/python \
    -m configs.experiments.morae_slp.score_completion_bt --data "${corpus}_smplx" \
    --checkpoint "outputs/bt/${corpus}_mbart/best.pt" --caption-assignment \
    --baseline "outputs/morae_slp/articulated_offsets_text_full/$corpus/base/generation.npz" \
    --variants "$out/render/uniform.npz" "$out/render/v3_hands_oof_ordered.npz" \
      "$out/render/oracle_list.npz" --output "$out/backtranslation.json"
done
python -m configs.experiments.morae_slp.audit_segmental_caption_pairs \
  --output results/morae_slp_segmental_caption_pairs_20261130.json
python -m configs.experiments.morae_slp.pilot_segmental_lexical_endpoint \
  --cache outputs/morae_slp/receiver_oof/phoenix \
  --teacher outputs/morae_slp/segmental_grounding/phoenix/hands_reference.pt \
  --readers outputs/morae_slp/lexical_bridge/phoenix \
  --output outputs/morae_slp/segmental_grounding/phoenix/endpoint_loss
python -m configs.experiments.morae_slp.pilot_segmental_lexical_endpoint \
  --cache outputs/morae_slp/receiver_oof/phoenix \
  --teacher outputs/morae_slp/segmental_grounding/phoenix/hands_reference.pt \
  --readers outputs/morae_slp/lexical_bridge/phoenix --shape-weight .12 \
  --output outputs/morae_slp/segmental_grounding/phoenix/endpoint_shape
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
external=outputs/morae_slp/lexical_bridge/phoenix/timeline/external
root=outputs/morae_slp/repeat_masked_signs/csl
python -m configs.experiments.morae_slp.prepare_repeat_masked_signs \
  --train-spans "$external/csl_iso.train" --dev-spans "$external/csl_iso.dev" \
  --teacher outputs/morae_slp/pretrain/ae_union_jepa_d64/ae.pt --cache "$root/targets.pt"
for fold in 0 1; do
  python -m configs.experiments.morae_slp.pilot_repeat_masked_signs \
    --cache "$root/targets.pt" --fold "$fold" --output "$root/fold$fold"
  python -m configs.experiments.morae_slp.probe_repeat_masked_variation \
    --cache "$root/targets.pt" --fold "$fold" --checkpoints "$root/fold$fold" --output "$root/variation$fold"
  python -m configs.experiments.morae_slp.pilot_repeat_masked_signs \
    --cache "$root/targets.pt" --fold "$fold" --experiment contrast --output "$root/contrast$fold"
done
python -m configs.experiments.morae_slp.summarize_repeat_masked_signs "$root" \
  --output results/morae_slp_repeat_masked_signs_20261130.json \
  --variation-output results/morae_slp_repeat_masked_variation_20261130.json \
  --contrast-output results/morae_slp_repeat_masked_contrast_20261130.json
python -m configs.experiments.morae_slp.probe_repeat_gloss_oracle \
  --cache "$root/targets.pt" --caption-plans "$external/csl_dev_pres.txt" \
  --output results/morae_slp_repeat_gloss_oracle_20261130.json
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
root=outputs/morae_slp/endpoint_codec
oracle=outputs/morae_slp/decoder_selective_oracle
for corpus in phoenix csl; do
  case "$corpus" in
    phoenix)
      v3=outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792
      oof=outputs/morae_slp/receiver_oof/phoenix/train_oof.npz
      temp=1
      ;;
    csl)
      v3=outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412
      oof=outputs/morae_slp/handshape_condition/csl_oof_native_3nfe.npz
      temp=.7
      ;;
  esac
  python -m configs.experiments.morae_slp.prepare_codec_endpoint_errors \
    --v3 "$v3" --temperature "$temp" --oof "$oof" \
    --dev-oof "outputs/morae_slp/receiver_oof/$corpus/coarse_dev.npz" --output "$root/$corpus" || exit
  python -m configs.experiments.morae_slp.check_codec_error_transfer \
    "$root/$corpus" --basis "$oracle/$corpus/basis.pt" || exit
  python -m configs.experiments.morae_slp.pilot_endpoint_codec \
    --data "$corpus" --cache "$root/$corpus" --basis "$oracle/$corpus/basis.pt" \
    --output "$root/$corpus/factorial" || exit
  python -m configs.experiments.morae_slp.score_endpoint_codec_native \
    --cache "$root/$corpus" --readouts "$root/$corpus/factorial" \
    --temperature "$temp" --output "$root/$corpus/native" || exit
done
python -m configs.experiments.morae_slp.check_repeat_residual_overlap \
  --cache "$root/csl" --output "$root/csl/repeat_overlap.json"
python -m configs.experiments.morae_slp.pilot_endpoint_codec \
  --data csl --cache "$root/csl" --basis "$oracle/csl/basis.pt" \
  --variation-basis "$root/csl/repeat_overlap.pt" --architectures factor \
  --noise over_error over_variation --output "$root/csl/selective_corruption"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
phoenix_v3=outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792
csl_v3=outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412
oracle=outputs/morae_slp/decoder_selective_oracle
shape=outputs/morae_slp/decoder_shape_oracle
for corpus in phoenix csl; do
  case "$corpus" in
    phoenix) v3="$phoenix_v3"; temp=1 ;;
    csl) v3="$csl_v3"; temp=.7 ;;
  esac
  python -m configs.experiments.morae_slp.probe_decoder_selective_oracle \
    --v3 "$v3" --temperature "$temp" --output "$oracle/$corpus" || exit
  python -m configs.experiments.morae_slp.probe_decoder_selective_oracle \
    --v3 "$v3" --temperature "$temp" --precomputed "$oracle/$corpus/basis.pt" \
    --shape-objective --arms selective all --output "$shape/$corpus" || exit
done
python -m configs.experiments.morae_slp.check_decoder_basis_transfer "$oracle" \
  --phoenix-codec "$phoenix_v3/checkpoints/ae.pt" --csl-codec "$csl_v3/checkpoints/ae.pt"
new_run=outputs/morae_slp/v3_decoder_subspace_flow/phoenix
cache=outputs/morae_slp/lexical_bridge/phoenix/timeline
for mode in selective random; do
  python -m configs.experiments.morae_slp.pilot_v3_articulatory_metric \
    --v3 "$phoenix_v3" --cache "$cache" --basis "$oracle/phoenix/basis.pt" \
    --arm physical --direction "$mode" --output "$new_run/$mode" || exit
done
python -m configs.experiments.morae_slp.pilot_v3_articulatory_metric \
  --v3 "$phoenix_v3" --cache "$cache" --basis "$oracle/phoenix/basis.pt" \
  --arm shape --output "$new_run/shape"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
probe_root=outputs/morae_slp/handshape_condition
python -m configs.experiments.morae_slp.pilot_articulator_clock \
  --mode sync --clips 96 --output "$probe_root/csl_clock0_sync"
python -m configs.experiments.morae_slp.build_proximal_oof \
  --output "$probe_root/csl_oof_proximal.npz"
for mode in none local global sibling_local sibling_global oof_local oof_global; do
  args=()
  case "$mode" in oof_*) args+=(--oof-proximal "$probe_root/csl_oof_proximal.npz" \
    --matched-oracle-length);; esac
  python -m configs.experiments.morae_slp.pilot_hand_completion \
    --proximal-noise "$mode" ${args[@]} \
    --generation "$probe_root/csl_clock0_sync/generation_5nfe.npz" \
    --output "$probe_root/reproduce_completion_$mode" || exit
done
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
probe_root=outputs/morae_slp/handshape_condition
repair_run="$probe_root/csl_repair5_seed0"
v3_run=outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412
python -m configs.experiments.morae_slp.build_proximal_oof --full --steps 3 \
  --output "$probe_root/csl_oof_native_3nfe.npz"
python -m configs.experiments.morae_slp.pilot_hand_repair --prepare --output "$repair_run"
python -m configs.experiments.morae_slp.pilot_hand_repair --output "$repair_run" \
  --cache "$probe_root/csl_oof_native_3nfe.npz" \
  --v3-archive "$v3_run/sweep/euler5_w1_tau0.7/predictions.npz"
PYTHONPATH=src:. third_party/MaDiS/.venv/bin/python \
  -m configs.experiments.morae_slp.score_completion_bt --caption-assignment \
  --checkpoint outputs/bt/csl_mbart/best.pt --baseline "$repair_run/joint_5/generation.npz" \
  --variants "$repair_run/"{joint_3,joint_4,v3,direct_from_3,direct_from_4,gaussian_from_3,residual_from_3}/generation.npz \
  --output "$repair_run/backtranslation.json"
python -m configs.experiments.morae_slp.pilot_hand_repair_gate \
  --cache "$probe_root/csl_oof_native_3nfe.npz" --source "$repair_run/joint_3/generation.npz" \
  --repair "$repair_run/residual_from_3/generation.npz" --output "$probe_root/csl_repair_gate"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
probe_root=outputs/morae_slp/handshape_condition
v3_run=outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412
frozen="$probe_root/v3_frozen_readout_csl"
python -m configs.experiments.morae_slp.probe_v3_latent_headroom \
  --run "$v3_run" --temperature .7 --output "$probe_root/v3_latent_headroom_csl"
python -m configs.experiments.morae_slp.probe_v3_reference_agreement \
  --run "$v3_run" --predictions "$v3_run/sweep/euler5_w1_tau0.7/predictions.npz" \
  --output "$probe_root/v3_reference_common_oracle_csl.json"
python -m configs.experiments.morae_slp.pilot_v3_latent_readout \
  --run "$v3_run" --output "$frozen" --prepare
python -m configs.experiments.morae_slp.pilot_v3_latent_readout \
  --run "$v3_run" --output "$frozen"
python -m configs.experiments.morae_slp.pilot_v3_latent_readout \
  --run "$v3_run" --cache-dir "$frozen" --modes repeat_mean repeat_common \
  --output "$probe_root/v3_repeat_readout_csl"
python -m configs.experiments.morae_slp.pilot_v3_latent_readout \
  --run "$v3_run" --cache-dir "$frozen" --modes repeat_risk \
  --output "$probe_root/v3_repeat_risk_csl"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
probe_root=outputs/morae_slp/handshape_condition
v3_csl=outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412
v3_phoenix=outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792
v3_h2s=outputs/runs/morae_v2ctrl_how2sign_only/morae_slp/seed0_20261126-084739-385442
python -m configs.experiments.morae_slp.probe_v3_caption_time \
  --run "$v3_csl" --temperature .7 --output "$probe_root/v3_caption_time_csl"
python -m configs.experiments.morae_slp.probe_v3_caption_time \
  --run "$v3_phoenix" --temperature 1 --output "$probe_root/v3_caption_time_phoenix"
python -m configs.experiments.morae_slp.probe_v3_caption_time \
  --run "$v3_h2s" --temperature 1 --output "$probe_root/v3_caption_time_how2sign"
python -m configs.experiments.morae_slp.probe_v3_caption_time \
  --run "$v3_phoenix" --temperature 1 --lexical \
  --output "$probe_root/v3_caption_time_lexical_phoenix"
python -m configs.experiments.morae_slp.pilot_v3_guidance_window \
  --run "$v3_csl" --temperature .7 --output "$probe_root/v3_guidance_window_csl"
python -m configs.experiments.morae_slp.pilot_v3_cue_bridge \
  --run "$v3_csl" --temperature .7 --output "$probe_root/v3_cue_bridge_csl"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
lexical=outputs/morae_slp/lexical_bridge
for corpus in phoenix csl; do
  python -m configs.experiments.morae_slp.probe_lexical_alignment \
    --data "${corpus}_smplx" --output "$lexical/$corpus" --parts full body fingers
  python -m configs.experiments.morae_slp.probe_lexical_alignment \
    --data "${corpus}_smplx" --output "$lexical/$corpus" --cross-view
done
phx="$lexical/phoenix"
curl -fL https://www-i6.informatik.rwth-aachen.de/ftp/pub/rwth-phoenix/2016/phoenix2014T-multi-stream-alignments.tar.gz \
  -o "$phx/rwth_multistream.tar.gz"
python -m configs.experiments.morae_slp.audit_rwth_gloss_alignment \
  --archive "$phx/rwth_multistream.tar.gz" --masks "$phx/body_train_masks.json" \
  --output "$phx/rwth_indexed_audit.json"
python -m configs.experiments.morae_slp.audit_rwth_lexical_cohorts \
  --archive "$phx/rwth_multistream.tar.gz" --output "$phx/rwth_cohort_feasibility.json"
v3_phoenix=outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792
python -m configs.experiments.morae_slp.probe_rwth_window_readout \
  --archive "$phx/rwth_multistream.tar.gz" --output "$phx/rwth_window_generation.json" \
  --generation "$v3_phoenix/sweep/rk45_w1.5_tau0.7/predictions.npz"
python -m configs.experiments.morae_slp.pilot_paired_endpoint \
  --run "$v3_phoenix" --probes "$phx" --output "$lexical/paired_phoenix" --temperature 1
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
phoenix=outputs/morae_slp/lexical_bridge/phoenix
masked="$phoenix/masked"
python -m configs.experiments.morae_slp.probe_rwth_masked_prediction \
  --archive "$phoenix/rwth_multistream.tar.gz" \
  --teacher outputs/morae_slp/pretrain/ae_union_jepa_d64/ae.pt --cache "$masked/targets.pt"
for fold in 0 1; do
  python -m configs.experiments.morae_slp.pilot_rwth_masked_targets \
    --cache "$masked/targets.pt" --fold "$fold" --output "$masked/fold_$fold.json"
  python -m configs.experiments.morae_slp.pilot_rwth_lexical_plan \
    --cache "$masked/targets.pt" --fold "$fold" --output "$masked/plan_$fold.json"
  python -m configs.experiments.morae_slp.pilot_rwth_lexical_flow \
    --cache "$masked/targets.pt" --fold "$fold" --output "$masked/flow_$fold.json"
done
python -m configs.experiments.morae_slp.summarize_rwth_masked_targets "$masked"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
v3=outputs/runs/morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792
probes=outputs/morae_slp/lexical_bridge/phoenix
timeline="$probes/timeline"
python -m configs.experiments.morae_slp.prepare_rwth_timeline \
  --v3 "$v3" --archive "$probes/rwth_multistream.tar.gz" --output "$timeline"
python -m configs.experiments.morae_slp.fit_rwth_timeline \
  --cache "$timeline" --output "$timeline/planner"
mkdir -p "$timeline/external"
curl -fL https://huggingface.co/LionelLow/SignSparK_Retrieval/resolve/main/predictions/PHOENIX-2014T/dev_pres.txt \
  -o "$timeline/external/dev_pres.txt"
python -m configs.experiments.morae_slp.audit_rwth_timeline \
  --cache "$timeline" --plans "$timeline/planner" --external "$timeline/external/dev_pres.txt" \
  --output "$timeline/planner_audit.json"
python -m configs.experiments.morae_slp.pilot_rwth_timeline_flow \
  --v3 "$v3" --cache "$timeline" --readers "$probes" --output "$timeline/direct"
python -m configs.experiments.morae_slp.pilot_rwth_timeline_flow \
  --v3 "$v3" --cache "$timeline" --readers "$probes" --output "$timeline/conditional_exact" \
  --plans "$timeline/planner" --additional-plan "$timeline/signspark_plans.pt" --keep-weights \
  --variants posterior_mean coherent_0 external greedy permuted_mean oracle coherent_1 null
python -m configs.experiments.morae_slp.probe_rwth_plan_locality \
  --v3 "$v3" --cache "$timeline" --readers "$probes" \
  --weights "$timeline/conditional_exact/timeline_weights.pt" --seeds 0 1 2 \
  --parts full body fingers --output "$timeline/oracle_locality_multiview.json"
python -m configs.experiments.morae_slp.pilot_rwth_timeline_flow \
  --v3 "$v3" --cache "$timeline" --readers "$probes" --output "$timeline/reliability" \
  --plans "$timeline/planner" --weights "$timeline/conditional_exact/timeline_weights.pt" \
  --variants reliable_mean shifted_reliability amplified_reliable amplified_shifted
python -m configs.experiments.morae_slp.summarize_rwth_timeline "$timeline"
~~~

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
probe=outputs/morae_slp/lexical_bridge/phoenix
external="$probe/timeline/external"
root=outputs/morae_slp
for data in phoenix csl; do
  case "$data" in
    phoenix)
      source=("--archive" "$probe/rwth_multistream.tar.gz")
      pose="$probe/timeline/direct/v3/generation.npz"
      plan="$external/dev_pres.txt"
      ;;
    csl)
      source=("--train-spans" "$external/csl_iso.train" "--dev-spans" "$external/csl_iso.dev")
      pose="outputs/runs/morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412/sweep/euler5_w1_tau0.7/predictions.npz"
      plan="$external/csl_dev_pres.txt"
      ;;
  esac
  python -m configs.experiments.morae_slp.probe_articulated_donors \
    --data "$data" "${source[@]}" --generation "$pose" --output "$root/articulated_donors/$data"
  python -m configs.experiments.morae_slp.pilot_articulated_source_flow \
    --data "$data" "${source[@]}" --generation "$pose" --output "$root/articulated_source_flow/$data"
  temporal="$root/articulated_source_temporal/$data"
  python -m configs.experiments.morae_slp.pilot_articulated_source_flow \
    --data "$data" "${source[@]}" --generation "$pose" --output "$temporal" \
    --source-kinds shrunk shrunk_temporal
  python -m configs.experiments.morae_slp.probe_articulated_receiver \
    --data "$data" "${source[@]}" --generation "$pose" --weights "$temporal" \
    --output "$temporal/receiver.json"
  python -m configs.experiments.morae_slp.probe_articulated_offsets \
    --data "$data" "${source[@]}" --generation "$pose" --output "$root/articulated_offsets/$data"
  results="$root/articulated_offsets_text_full/$data"
  python -m configs.experiments.morae_slp.probe_articulated_offsets \
    --data "$data" "${source[@]}" --generation "$pose" --caption-plans "$plan" \
    --clips 0 --arms base varying varying_wrong --output "$results"
  python -m configs.experiments.morae_slp.probe_proximal_plan_alignment \
    --data "$data" "${source[@]}" --generation "$pose" --output "$results/proximal_clock.json"
  PYTHONPATH=src:. third_party/MaDiS/.venv/bin/python \
    -m configs.experiments.morae_slp.score_completion_bt --data "${data}_smplx" \
    --checkpoint "outputs/bt/${data}_mbart/best.pt" --caption-assignment \
    --baseline "$results/base/generation.npz" \
    --variants "$results/varying/generation.npz" "$results/varying_wrong/generation.npz" \
    --output "$results/backtranslation.json"
done
~~~
