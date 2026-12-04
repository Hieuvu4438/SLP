# Flow matching theo nhịp lặp trong sinh ngôn ngữ ký hiệu

Mốc so sánh chính là SignNMFlow đơn bộ trên PHOENIX-2014T, CSL-Daily và How2Sign. `morae_slp` là baseline biểu diễn và generator. Căn thời gian chỉ từ cánh tay truyền sang tín hiệu ngón và đầu trong các bản ký thật CSL-Daily và một cohort How2Sign. Điều này dẫn đến hai can thiệp độc lập lên generator. Một công thức đưa warp của bản ký thật vào đường xác suất. Công thức thứ hai giữ đường thẳng và đo sai số vận tốc theo hướng làm lệch nhịp giữa tay và ngón.

## Câu hỏi nghiên cứu

1. **Tín hiệu nào thực sự dùng chung theo thời gian?** Trong hai lần ký cùng câu, một ánh xạ thời gian học từ cánh tay có giảm sai số ngón, đầu và mặt trên các kênh chưa dùng để căn không? Ước lượng lợi ích so với căn tuyến tính, warp cùng hệ số nội suy đặt sai thời điểm, và warp lấy từ câu khác. Kiểm tra riêng khi hai kênh lệch nhịp có chủ ý.
2. **Nhịp tự nhiên có phải là thiên lệch hữu ích cho huấn luyện flow?** Với cùng `p₀`, `p₁`, text encoder, backbone, dữ liệu, duration và NFE, đường đi dùng đúng warp cặp thật có cải thiện hình tay và giữ nhịp giữa các kênh hơn đường thẳng và warp đối chứng không? Phép can thiệp trực tiếp là đổi warp trong đường xác suất.
   Nếu trường học đường cong khó hơn, một phép thử riêng giữ path và tăng chi phí sai số theo hướng làm lệch nhịp giữa cánh tay và ngón. Đối chứng dùng cùng hạng, trọng số và biên độ nhưng chiếu lên hướng đổi nhịp chung.
3. **Khi nào biểu diễn học được giữ hoặc phá cơ chế?** Ở cùng mức nén, temporal shift còn đọc được sau encode/decode hay bị receptive field làm mất? Nếu có ích, học predict masked spans trong tọa độ được căn và kiểm tra $D(R_w E(x))\approx R_wD(E(x))$ cùng hình tay và nonmanual tự nhiên. Chỉ đưa JEPA thành phần đóng góp sau ablation của đường flow.

Một câu viết có thể dẫn đến nhiều bản ký hợp lệ, gồm khác lựa chọn từ, handedness và prosody. Giả thuyết hẹp là một phần biến thiên có thể giải thích qua **cùng phép tái tham số hóa thời gian**. Một warp chung giữ nguyên trình tự sự kiện và quan hệ trước–sau trong mô hình liên tục. Số frame giữa các sự kiện vẫn thay đổi. Lợi ích trên proxy hình học chỉ đủ để chọn thí nghiệm sinh.

## Đo trực tiếp trên chuyển động thật

Fit ánh xạ đơn điệu trên 11 nút cách đều, biên ±12 trên grid 61 điểm, giới hạn độ dốc 0,5–2,0. Tất cả clip được nội suy lên cùng grid và trừ trung bình từng kênh trong phép đo này. Chỉ 18 chiều rotation vai, khuỷu và cổ tay vào bộ fit. Chấm MSE trên ngón, đầu/cổ, jaw và expression của bộ fit SMPL-X đã chuẩn hóa. Warp phản chiếu $1-w(1-s)$ giữ phân bố độ dốc, biên độ lệch và tỉ lệ nội suy rời rạc, đồng thời chuyển vị trí các thay đổi theo thời gian. Warp từ câu khác kiểm soát lợi ích do cùng người ký hoặc cùng bản ghi và thời lượng tương tự.

| Validation và cohort | Giảm MSE ngón so với tuyến tính | Đầu/cổ | Jaw | Expression |
|---|---:|---:|---:|---:|
| CSL-Daily, 280 câu ngoài train, 560 cặp có hướng | 19,48% [17,85; 21,10] | 13,90% [12,30; 15,50] | 6,69% [5,04; 8,37] | 6,64% [5,35; 7,92] |
| How2Sign, 191 đoạn, 382 cặp có hướng, 16 video nguồn | 8,02% [6,96; 9,10] | 6,94% [5,31; 8,61] | 4,32% [2,69; 5,90] | 4,05% [2,98; 5,00] |

CSL-Daily yêu cầu trùng text và chuỗi gloss nhưng khác người ký. How2Sign yêu cầu cùng ID đoạn lời nguồn, cùng transcript có ít nhất năm từ, khác bản ghi frontal, video nguồn nằm ngoài train và đoạn dưới 30 giây. Mã bản ghi trong cohort How2Sign xác định các bản ghi khác nhau, còn danh tính người ký và tương đương gloss chưa được gán nhãn. Bootstrap giữ nguyên cả hai hướng và lấy mẫu theo câu CSL hoặc video nguồn ASL. Cỡ mẫu độc lập phía ASL là 16. PHOENIX validation chỉ có ba nhóm trùng cả text và gloss, trong đó hai nhóm xuất hiện ở train. [CSL-Daily](../../../outputs/morae_slp/shared_clock/csl_val.json) · [How2Sign](../../../outputs/morae_slp/shared_clock/how2sign_val.json) · [Giao thức lặp cùng văn bản trong Conditional Collapse, phụ lục E](https://arxiv.org/html/2606.01643v2#A5).

Warp đúng hơn warp phản chiếu **29,86 điểm phần trăm** ở ngón trên CSL và **5,77 điểm phần trăm** trên How2Sign. Ở How2Sign, chênh lệch jaw và expression giữa hai warp có khoảng tin cậy chứa 0. Trên CSL, warp fit cho hai câu khác nhau vẫn giảm MSE ngón 4,71%, do một phần động học chung giữa các câu. Can thiệp tổng hợp trong CSL cho thấy warp từ cánh tay khôi phục khoảng 93,6% lỗi ngón do tái tham số hóa chung, đồng thời làm lỗi tăng 41,4% khi ngón bị warp theo hướng ngược. Các số nói về mức khớp kinematics của pose fit. Cần người ký kiểm tra thay đổi nào ảnh hưởng cách hiểu câu.

**Giá trị của nhịp một clip.** Clock tích lũy độ dài quỹ đạo cánh tay có floor thời gian giảm 1,43% MSE ngón [−0,55; 3,45]. Một CNN dự đoán clock từ một clip, học từ biến đổi tổng hợp, đạt 5,95–6,19% qua ba seed. Thêm supervision từ 2.500 cặp thật chỉ tăng trung bình 0,42 điểm phần trăm [−0,79; 1,55], cộng gộp seed rồi bootstrap theo câu. Hiệu ứng quan sát được ở cặp thật lớn hơn nhiều so với hiệu ứng học được của canonical clock. Ưu tiên giữ quan hệ cặp ở train thay vì đầu tư thêm một bộ dự báo clock tại inference. [Pilot clock học được](../../../outputs/morae_slp/shared_clock/learned_csl_val.json).

**Khi nào hai bản ký đáng ghép.** Ridge fit các đặc trưng cánh tay trên 2.500 câu train dự báo mức warp đúng hơn warp phản chiếu ở ngón trên 280 câu dev với Pearson 0,570 [0,483; 0,649]. Dùng riêng mức giảm MSE ở cánh tay đạt 0,536 [0,448; 0,617]. Chia đôi dev theo dự báo ridge, chênh lệch trung bình là 41,12 và 18,61 điểm phần trăm. Hai chỉ báo dùng kênh tay ở thời điểm scoring. Ridge sử dụng kết quả ở ngón trong tập train để fit trọng số. Gần như toàn bộ hiệu quả xếp hạng đã có từ arm MSE, nên nếu cần giới hạn cặp thì dùng chỉ báo đơn giản làm đối chứng trước. [Probe độ tin cậy](../../../outputs/morae_slp/shared_clock/clock_reliability_csl.json).

**Độ nhạy của metric benchmark.** Trên 48 clip thật CSL, áp cùng hai warp đơn điệu với hai cấu hình. Cấu hình chung dùng một warp cho mọi khớp. Cấu hình lệch dùng warp đối dấu cho ngón và giữ nguyên phần khác. Trung bình hai dấu, lỗi DTW tay tăng **1,707** [1,471; 1,954] khi làm lệch, PA tay tăng **0,044** [0,037; 0,051] và JPE thân giữ nguyên. Một thước đo bổ sung lấy chi phí DTW của **một** đường căn dùng cho cả tay và ngón trừ tổng chi phí tối ưu khi chúng tự căn riêng, chia theo số frame tham chiếu. Chênh này không âm theo tính chất của phép lấy min. Nó tăng từ 0,002 lên 0,460 trong perturbation trên. Một pose gần tĩnh có thể đạt chênh lệch thấp vì nhiều cách căn cho chi phí tương tự. Dùng kèm chi phí tuyệt đối, động học, GT-vs-GT và đánh giá người ký khi chấm motion sinh. [Kiểm tra metric](../../../outputs/morae_slp/shared_clock/timing_metric_csl.json).

## Thiết kế và kiểm tra toán học

Ký hiệu $s\in[0,1]$ là thời gian của động tác và $t\in[0,1]$ là thời gian ODE flow. Với đích $X$ và clip cùng câu $Y$, fit $w_{Y\to X}$ từ cánh tay để chọn vị trí trong $X$ tương ứng tại từng $s$ của $Y$. Giữ các clip đích theo đúng mẫu train. Mỗi clip có donor chọn ngoài clip, theo quy tắc cố định trong pilot. Với clip thiếu donor, dùng $w(s)=s$. Nhiễu $\epsilon\sim\mathcal N(0,I)$ độc lập với clip và donor. Đặt

$$
\alpha(t)=(1-t^2)^2,\qquad \psi_t(s)=(1-\alpha(t))s+\alpha(t)w(s),\qquad
Z_t(s)=(1-t)\epsilon(s)+tX(\psi_t(s)).
$$

$\psi_t$ là tổ hợp lồi của hai ánh xạ tăng có cùng đầu mút, vì vậy vẫn tăng. Đường có $Z_0=\epsilon$, $Z_1=X$. Nhiễu vẫn i.i.d. vì warp tác động lên tín hiệu đích. Trường mục tiêu là

$$
\dot Z_t(s)
=-\epsilon(s)+X(\psi_t(s))
+t\,\partial_s X(\psi_t(s))\,\alpha'(t)\,[w(s)-s].
$$

Train DiT với MSE vào tangent này. Với $t<1$, khi lấy kỳ vọng theo cả đích và donor, marginal velocity là $v_t(z,c)=\mathbb E[\dot Z_t\mid Z_t=z,c]$. Lấy đạo hàm kỳ vọng của một hàm thử trơn cho phương trình liên tục. Các đích, prior và tốc độ solver hữu hạn vẫn cần được đánh giá. Nội suy tuyến tính từng đoạn cho đạo hàm ở hầu hết mọi $t$, dùng quy ước phía phải tại nút trong mã. Bộ kiểm thử xác nhận hai đầu mút chính xác, trường hợp warp đồng nhất trở về CFM tuyến tính, và tangent khớp sai phân trung tâm. [Flow Matching](https://arxiv.org/abs/2210.02747) · [Generalized CFM](https://arxiv.org/abs/2302.00482) · [Mã path](../retimed_flow.py) · [Kiểm thử](../../../tests/morae_slp/test_retimed_flow.py).

**Kiến trúc và đường tích hợp.** Giữ mBART token-level, DiT với attention theo frame và cross-attention văn bản, cùng đầu duration. Bản thử cỡ nhỏ dùng 4 block, width 192, 6 head, 61 vị trí, SMPL-X 133D. Bản xác nhận dùng chuỗi theo duration thực tại train, duration dự đoán tại inference, trục thời gian và mask theo từng clip. Ở nhánh pose, dùng nội suy SO(3) quaternion có dấu liên tục trong từng khớp làm đối chứng cho nội suy axis-angle. Ở nhánh latent, dùng codec đông cứng và so warp pose→encode với warp latent→decode trên GT, ở cùng frame, tốc độ nén và mã hóa. Nếu commutation kém, tiếp tục kiểm tra trong pose và đo lợi ích của một front-end cục bộ trước khi thêm JEPA.

**Vai trò JEPA.** I-JEPA kiểm tra việc dự đoán đặc trưng của vùng bị che. V-JEPA 2.1 đưa supervision dày lên cả token nhìn thấy và bị che. MoRAE đo ảnh hưởng phổ latent bằng phép thay đổi khả nghịch giữ nguyên reconstruction. Vận dụng ba bài học bằng một encoder thử nghiệm dùng cùng token width/rate với baseline, mask theo span và khớp, rồi dự đoán embedding mục tiêu tại vị trí đã ánh xạ của clip warp tổng hợp. Hai nguồn dữ liệu có vai trò khác nhau. Warp biết trước cho supervision equivariance chính xác. Cặp người ký thật chỉ dùng như cặp xác suất với trọng số từ mức khớp của tay và vòng nghịch đảo, vì hai hiện thực hóa có thể khác handshape hoặc thay dấu. Các nhánh bắt buộc là no-JEPA, Motion-JEPA cùng mask và equivariant JEPA, sau đó chéo với path tuyến tính và path cặp thật. Đo reconstruction vật lý lẫn tính ổn định khi warp trước khi xem kết quả sinh. [I-JEPA](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html) · [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) · [MoRAE, §4.3–4.4](https://arxiv.org/html/2607.29180v2#S4.SS3) · [Temporal Cycle-Consistency](https://openaccess.thecvf.com/content_CVPR_2019/html/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.html).

### Loss ưu tiên nhịp tương đối trên đường thẳng

Một lỗi nhỏ theo thời gian vật lý gần đúng bằng dịch chuyển dọc theo tiếp tuyến của động tác. Dùng đường CFM tuyến tính. Tại mỗi frame $s$, lấy tiếp tuyến cánh tay $a_s$ và ngón $f_s$ từ sai phân của trạng thái $Z_t$ sau làm trơn. Hai nhóm chiếm các tọa độ rời trong vectơ, với từng nhóm được chuẩn hóa theo số chiều. Gọi độ lớn là $r_a,r_f$ và vectơ đơn vị là $\hat a,\hat f$. Trong mặt phẳng hai tiếp tuyến, hai hướng trực giao là

$$
h_{\rm chung}=\frac{r_a\hat a\oplus r_f\hat f}{\sqrt{r_a^2+r_f^2}},
\qquad
h_{\rm lệch}=\frac{r_f\hat a\oplus(-r_a\hat f)}{\sqrt{r_a^2+r_f^2}}.
$$

Sai số do hai nhóm cùng lệch một lượng thời gian có dạng $\delta(a_s\oplus f_s)$, nên tích vô hướng với $h_{\rm lệch}$ bằng 0. Một lỗi lệch riêng ngón có thành phần theo hướng này, nếu cả hai nhóm đang chuyển động. Với sai số hồi quy vận tốc $e=v_\theta-\dot Z_t$, loss là MSE cộng $\lambda\,g(t)\operatorname{mean}_{s}\langle e_s,h_{\rm lệch}\rangle^2$. Đối chứng hướng chung thay duy nhất $h_{\rm lệch}$ bằng $h_{\rm chung}$. Bản thử dùng trung bình trượt 5 frame, sai phân giữa, $g(t)$ tăng từ 0 tại 0,4 đến 1 tại 0,8, và $\lambda=6$. Các hệ số pilot là lựa chọn kỹ thuật chưa được tune. [Mã loss](../timing_loss.py) · [Kiểm thử hai hướng](../../../tests/morae_slp/test_timing_loss.py).

Trọng số là một ma trận dương xác định $G(Z_t,t,c)$ vì có MSE cơ sở cộng hạng chiếu dương bán xác định. Khi cố định $Z_t,t,c$, $G$ cố định và đạo hàm kỳ vọng có dạng $2G(v-\mathbb E[\dot Z_t\mid Z_t,t,c])$. Do vậy nghiệm population của CFM được giữ, còn quá trình xấp xỉ và tối ưu mô hình hữu hạn có thể thay đổi. Tính chất này cần anchor chỉ phụ thuộc vào trạng thái đã nhiễu và điều kiện. Dùng trực tiếp $X$ sạch để tính hướng sẽ thay đổi bài toán hồi quy. Với latent, có thể đo loss qua JVP của decoder đông cứng tại anchor đã giảm nhiễu bằng một mạng đóng băng khác. Đặt weight, hiệu chuẩn SNR của tiếp tuyến theo từng kênh, rồi so baseline cùng forward budget. Công thức chiếu một chiều và nguyên lý đổi metric đều có tiền lệ. Claim cần kiểm chứng là sự đặc hiệu theo chuyển động và lợi ích hơn hướng chung, làm trơn hoặc sai phân temporal trong SLP. [TFM, §3.3](https://proceedings.mlr.press/v306/pan26m.html) · [Soft-DTW và time distortion](https://thome.isir.upmc.fr/papers/DILATE_neurips19.pdf).

## Prior art và phạm vi đóng góp

| Nguồn gốc gần | Điều phải phân xử trong nghiên cứu |
|---|---|
| Guided Time Warping dùng một chuyển động tham chiếu để đổi nhịp. Kacorri–Huenerfauth dùng mốc từ của người ký để warp diễn cảm mặt ASL. Elastic functional data analysis từng tách phase/amplitude và xây mô hình sinh. | Tái tham số hóa thời gian và phân rã phase đã có tiền lệ. Phép thử ở đây dùng tay làm nguồn fit, gồm kênh đo giữ lại, rồi so **đường trung gian có hai đầu mút cố định**. [Guided Time Warping](https://people.csail.mit.edu/ehsu/work/sca07gtw/) · [ASL facial timing](https://terpconnect.umd.edu/~hernisa/pub/2015-slpat-kacorri-huenerfauth.pdf) · [Generative models for functional data](https://arxiv.org/abs/1212.1791) |
| SignNMFlow chéo biểu diễn rotation, đường geodesic và naturalness. SignFlow dùng OT-CFM. Temporal-aware Flow Matching đặt ràng buộc liên frame lên vận tốc và tối ưu residual của hệ phương trình. MotionSpaceFlow điều khiển SNR qua scale nguồn. | Đối chứng sát gồm SignNMFlow, OT-CFM, biến thể TFM dùng ràng buộc liên frame và flow với synthetic/reflected warp. Tách ảnh hưởng từ path có quan hệ với câu ra khỏi mức trơn, nguồn Gaussian và objective. [SignNMFlow, bảng 3–5](https://arxiv.org/html/2609.33339v1#S4.SS3) · [SignFlow](https://doi.org/10.1145/3716553.3750765) · [Temporal-aware Flow Matching, §3.2–3.3](https://proceedings.mlr.press/v306/pan26m.html) · [MotionSpaceFlow](https://arxiv.org/html/2609.34190v1) |
| SignTok dùng supervision kinematics, câu và vùng từ. SignSparK dùng keyframe onset/midpoint/offset. MotionHiFlow đo mức giữ retrieval khi giảm độ phân giải trên HumanML3D rồi chọn flow nhiều độ phân giải. | Giữ phân giải khi can thiệp clock, và so một baseline alignment ở cùng lượng tài nguyên train. Ký hiệu ngón, timing và nonmanual cần đo riêng ở từng độ phân giải trước khi giảm rate. [SignTok, §III–V](https://arxiv.org/html/2611.23944v2) · [SignSparK, §3](https://arxiv.org/html/2603.10446v4) · [MotionHiFlow, Fig. 1](https://arxiv.org/html/2604.23264v1) |
| Conditional Collapse so lặp cùng câu, câu khác và biến thiên giữa nhiều mẫu. Meaningful Pose-Based Sign Language Evaluation đo tương quan với người ký. | Dùng cùng seed khi đổi câu cùng độ dài, nhiều seed khi giữ câu, và các lựa chọn bản ký thật cùng câu để tránh lấy khoảng cách tới một bản làm chuẩn ngữ nghĩa. [Conditional Collapse](https://arxiv.org/html/2606.01643v2) · [Meaningful Pose-Based Sign Language Evaluation](https://aclanthology.org/2025.wmt-1.4/) |

Phạm vi đóng góp ứng viên là định lượng **chuyển nhịp giữa articulators trong các bản ký thật**, rồi kiểm tra phần bằng chứng đó có giá trị cho **đường flow** trong sinh từ văn bản. Một đường cong từ Gaussian tới dữ liệu bất kỳ là kỹ thuật CFM chuẩn. Kết quả nhận diện một warp tốt cũng chưa dự đoán được hiệu năng của trường vector trên rollouts.

## Phản biện và quyết định chạy

| Câu hỏi phản biện | Phép phân xử |
|---|---|
| Có phải gain từ nội suy hoặc làm trơn? | Warp phản chiếu giữ phân bố phân số nội suy. Thêm warp tổng hợp cùng phổ và baseline làm trơn theo mức hand speed/acceleration. Tính chênh ở native frame và trên FK, đồng thời đo chạm/ngắt tiếp xúc và biến thiên ngón. |
| Câu lặp trên CSL chủ yếu là script, còn ASL khác cách diễn đạt? | Báo riêng cross-signer, cùng nguồn và khác nguồn, tần suất câu, độ dài và độ tin cậy cycle. Phép xác nhận ngoài CSL ưu tiên How2Sign. Nếu PHOENIX thiếu cặp, chạy cấu hình single-corpus với donor synthetic riêng và ghi rõ regime. |
| Path cong tăng độ khó trường hoặc giảm đa dạng? | Chấm 5/10/20 NFE, tách drift ở giữa đường và lỗi tích phân, report spread trong cùng câu và sai lệch khi đổi câu. So endpoint prediction cùng compute. Chain-rule ablation chỉ có ý nghĩa khi gọi đúng là bỏ một hạng để đo bias. |
| JPE giảm do chuyển động ngắn hơn, bàn tay ít hoạt động hoặc hai câu giống nhau? | Cùng length dự đoán giữa các arm. Báo matched-length và path-normalized JPE song song, tốc độ/gia tốc, fidelity khi đổi text và BT độc lập qua GT/pose tĩnh/tráo câu. Đánh giá mù với người ký theo độ hiểu, lỗi hình tay và timing. |
| Uốn đồng loạt có thể làm mất cue biểu cảm hoặc độ dài mang nghĩa? | Chấm nhóm câu đã có chú giải nonmanual, phân biệt thứ tự với độ dài thực của event. Giữ face trong quỹ đạo, ghi sai số mỗi phần. Khoảng trống về dữ liệu và user study làm hẹp tuyên bố về ngữ pháp. [Ví dụ anticipatory coarticulation LSF](https://www.isca-archive.org/issp_2024/mertz24_issp.html) |

Thiết kế gate mở rộng trước khi đọc pilot sinh. Ở 5 NFE, cần giảm ít nhất 3% JPE tay hoặc PA tay so với **cả** tuyến tính và phản chiếu, chỉ số hình học chính còn lại suy giảm tối đa 2%. Hai seed sàng lọc và bootstrap ghép cặp theo câu giúp xác định mức đủ lớn để chạy xác nhận. Ba seed trở lên, confirm cohort và đối chứng synthetic kiểm tra cơ chế. Dùng năm seed và cùng nguồn tài nguyên cho bảng chính. Chạy train/val theo manifest chính thức. Khóa công thức và tài nguyên trước khi mở test. [Giao thức repo](../../../docs/experiment_protocol.md).

Loss chiếu có gate riêng. Pilot chỉ mở hướng xác nhận nếu cải thiện ít nhất 3% JPE tay hoặc PA tay so với cả loss tuyến tính và đối chứng chiếu chung ở 5 NFE, với cột còn lại và JPE thân suy giảm tối đa 2%. Điểm chênh DTW theo nhịp chỉ giúp diễn giải khi tốc độ và chi phí DTW tuyệt đối được kiểm soát. Trước khi mở rộng, kiểm tra thêm mức tương đồng giữa tiếp tuyến từ state nhiễu và tiếp tuyến từ pose sạch theo từng mức $t$. Dùng pose sạch làm chuẩn chẩn đoán. Hướng học chỉ nhận state nhiễu. Tập confirm cần đánh giá khả năng phân biệt câu, nhiều seed và điểm kiểm tra theo từng ngôn ngữ.

### Kết quả pilot trên generator

| CSL-Daily dev, 5 NFE | JPE tay ↓ | PA tay ↓ | JPE thân ↓ | Tốc độ tay / GT |
|---|---:|---:|---:|---:|
| Đường thẳng, 256 clip, hai seed | 8,9848 | 1,7823 | 6,7524 | 0,690 |
| Đường dùng warp phản chiếu | 9,0228 | 1,7900 | 6,8586 | 0,750 |
| Đường dùng warp thật | 9,0453 | 1,7874 | 6,8622 | 0,733 |
| Loss MSE, 96 clip, một seed | 9,3170 | 1,7403 | 6,8032 | 0,689 |
| Loss chiếu hướng đổi nhịp chung | 9,2430 | 1,7586 | 6,8353 | 0,717 |
| Loss chiếu hướng lệch nhịp | 9,3189 | 1,7611 | 6,8588 | 0,728 |

Ở 5 NFE, dùng warp thật làm JPE tay tăng 0,0618 [0,0367; 0,0861] so với đường thẳng, tính trên hiệu số ghép cặp, trung bình seed rồi bootstrap theo câu. Gain so với warp phản chiếu không rõ. Ở 20 NFE, warp thật tốt hơn warp phản chiếu 0,0470 JPE tay [0,0121; 0,0810], trong khi đường thẳng vẫn tốt hơn cả hai. Lỗi regression cuối của hai đường warp cao hơn đường thẳng, với các mục tiêu vận tốc có năng lượng khác nhau. Các arm warp tạo tay vận động nhanh hơn. Đối chiếu tiếp theo cần so cùng mức chuyển động để phân biệt hình tay với thiên lệch về tốc độ. Công thức path hiện tại không qua gate. [Kết quả đường flow](../../../outputs/morae_slp/shared_clock/retimed_flow_csl/summary.json).

Ở 5 NFE, loss chiếu tương đối cho $\Delta$ JPE tay +0,0023 [−0,0601; 0,0677] so với MSE, PA tay tăng 0,0205 [0,0119; 0,0290]. Ở 20 NFE, JPE tay tương đương MSE và PA tay vẫn kém hơn. Với 192 câu dev, trực giao kiểm tra trên perturbation nhỏ ổn định từ giữa đến cuối đường. Projector ở $t=0,65$ giữ 78,2% năng lượng kiểm tra lệch nhịp của projector pose sạch, trong khi hướng chung tạo đáp ứng 1,3%. Ở $t=0,80$ hai số là 93,6% và 0,3%. Sự phân biệt trên state được nhiễu từ GT chưa quan sát được trên rollouts và chưa chuyển thành gain tạo hình. Loss chiếu hiện tại không qua gate. [Kết quả loss chiếu](../../../outputs/morae_slp/shared_clock/timing_loss_csl/summary.json) · [Kiểm tra anchor](../../../outputs/morae_slp/shared_clock/timing_anchor_csl.json).

### Hướng biểu diễn có thể phân xử

Có thể dạy một encoder đọc lệch pha dưới đối chứng chặt hơn. Từ một clip, tạo hai warp đơn điệu $R_+$ và $R_-$. Hai cặp đồng bộ là $(A_+,F_+)$ và $(A_-,F_-)$, hai cặp hoán đổi là $(A_+,F_-)$ và $(A_-,F_+)$. Các phân phối biên cánh tay và ngón bằng nhau theo chính xác từng ví dụ. Cho scorer $S$, phân biệt bốn view bằng

$$
B_S=S(A_+,F_+)+S(A_-,F_-)-S(A_+,F_-)-S(A_-,F_+).
$$

Mọi số hạng cộng chỉ dùng cánh tay hoặc chỉ dùng ngón triệt tiêu. Kiểm tra ngoài synthetic bằng cách giữ cánh tay của một người ký và đọc ngón của người ký khác dưới warp đúng và warp phản chiếu. Dùng cánh tay khác câu cùng signer làm mức sàn. Đây là kiểm tra transfer của tín hiệu phối hợp và vẫn dùng căn cánh tay để tạo reference. Bằng chứng ngôn ngữ cần tập lag, handshape hoặc contact có người ký xác nhận.

Chỉ mở huấn luyện codec nếu prefer warp đúng trên ít nhất 55% câu với cận dưới 95% trên 50%, và margin đúng–phản chiếu lớn hơn khi dùng đúng cánh tay so với cánh tay khác câu cùng người ký. Đòi lặp trên ba seed và kiểm tra một kiến trúc chấm khác trước khi dùng điểm này làm loss. Bộ nhãn synthetic có thể dễ hơn điều kiện cross-rendition.

Nếu scorer qua kiểm tra transfer, dùng encoder EMA với hai nhóm articulator và mask span độc lập. Mục tiêu JEPA dự đoán feature của nhóm bị che và giữ chênh tương tác $B$ trong các cặp quan sát được. Train AE ở cùng rate với sign-motion codec cơ sở, giữ tâm attention ở frame thật, dùng FK và velocity để bảo vệ phần tái tạo. Đo $B$ bằng một probe chưa dùng huấn luyện, gồm trường hợp hoạt động thấp và động tác chung nhưng khác sign. Giữ flow tuyến tính đông cứng về kiến trúc và NFE, rồi chéo codec cơ sở/codec mới với no-JEPA/JEPA thông thường. Claim ứng viên là **giữ thông tin phối hợp giữa articulators qua masked representation và qua bottleneck**, kiểm tra được bằng phép hoán đổi giữ marginal. REPA đưa representation external vào hidden layer và SignTok có masked kinematics, word alignment. Hai phương pháp này là đối chứng về nơi đặt supervision. [REPA, §3](https://arxiv.org/html/2410.06940v2) · [SignTok, §III](https://arxiv.org/html/2611.23944v2).

| Kiến trúc scorer học từ CSL train và warp tổng hợp | CSL dev, cánh tay đúng | CSL, cánh tay sai | How2Sign dev, cánh tay đúng | How2Sign, cánh tay sai |
|---|---:|---:|---:|---:|
| Conv theo thời gian, 3 seed | 90,4–92,3% | 49,5–51,8% | 64,2–67,7% | 49,4–51,1% |
| Conv cục bộ, clips train tách rời, 3 seed | 93,6–95,0% | 48,2–49,3% | 70,8–72,1% | 47,4–50,1% |

Hai scorer qua phép sàng lọc. Mỗi kiến trúc học với 8.000 clip CSL train và 1.600 update trên mỗi seed. How2Sign đánh giá zero-shot trên cohort 16 video nguồn đã định nghĩa. Trong cùng cohort, cận dưới bootstrap nhỏ nhất của scorer đúng ở How2Sign là 60,0% cho Conv theo thời gian và 65,4% cho Conv cục bộ. Cả hai vẫn dùng chung cơ chế tạo nhãn và ưu tiên warp đúng do chính arm fit chọn. Kết quả nói về phối hợp động học và chưa kiểm tra khả năng nhận dấu hay hiểu câu của người ký. [Conv theo thời gian](../../../outputs/morae_slp/shared_clock/timing_teacher_temporal_transfer.json) · [Conv cục bộ](../../../outputs/morae_slp/shared_clock/timing_teacher_local_transfer.json).

**Distill trực tiếp qua codec không qua kiểm tra.** Cùng một codec 24 chiều/frame, hai seed, 2.200 update trên mỗi nhánh. Đối chứng giữ cùng augmentation và reconstruction pose + velocity. Thêm loss khớp margin chấm bốn view làm MSE rotation trung bình tăng từ 0,1107 lên 0,1223. Bộ chấm cục bộ, không tham gia tối ưu codec, đọc warp đúng ở 95,2–95,7% khi chỉ reconstruction và 93,0–93,6% khi distill. Nhánh tráo teacher đạt 93,2–94,1%. Codec reconstruction còn làm điểm warp tăng nhẹ so với pose thật, cho thấy thước đo có thể hưởng lợi từ tác động làm trơn. Mục tiêu loss dựa trên margin tuyệt đối có thể kéo mô hình xa một round-trip tốt. Các số không kiểm định được toàn bộ JEPA. Chúng loại lý do đầu tư vào bản distill vô hướng đã thử. [Kết quả codec](../../../outputs/morae_slp/shared_clock/timing_codec_csl.json).

### Sửa nhịp có quyền giữ nguyên dự đoán

Scorer có thể dùng để **chọn thay đổi cụ thể** thay vì ép codec chạy theo điểm tuyệt đối. Giữ cánh tay của đầu ra và tìm một warp nhỏ, đơn điệu chỉ trên rotvec cục bộ của ngón. Trên pilot, xét 165 tổ hợp hai sin, gồm warp đồng nhất. Chọn ứng viên tối đa điểm phối hợp trừ phạt biên độ. Chỉ áp dụng nếu chênh so với đồng nhất vượt ngưỡng. Ngưỡng lấy từ 256 clip CSL train ngoài hai partition fit scorer. Ở tập hiệu chuẩn, tối đa hóa mức giảm MSE ở lỗi mô phỏng với ràng buộc tác động trên pose gốc không quá 5% MSE do lỗi mô phỏng. Không dùng How2Sign để hiệu chuẩn.

| Conv cục bộ, 192 clip mỗi bộ | Sau gây lệch | Sau sửa có ngưỡng | Tác động MSE trên pose gốc, không ngưỡng → có ngưỡng |
|---|---:|---:|---:|
| CSL dev, bootstrap 182 câu | 0,3053 | 0,0938 | 0,0549 → 0,0237 |
| How2Sign dev, bootstrap 79 video nguồn | 0,4212 | 0,2104 | 0,1240 → 0,0628 |

Giảm MSE mô phỏng **69,3%** ở CSL và **50,0%** ở How2Sign. Hiệu số ghép cặp là 0,2115 [0,1870; 0,2365] và 0,2108 [0,1586; 0,2613]. Có ngưỡng vẫn thay đổi 23,9% pose gốc CSL và 29,0% pose gốc How2Sign ở ít nhất một điểm. Phép thử làm lệch có thêm thành phần ngoài họ warp dùng để tìm, song tác động trên pose gốc và chênh hiệu chuẩn qua ngôn ngữ còn đủ lớn để yêu cầu kiểm định trên output thực. [Hiệu chuẩn và thử sửa](../../../outputs/morae_slp/shared_clock/timing_correction_calibrated_val.json).

**Kiến trúc có thể xác nhận trên motion sinh.** Giữ nguyên phần text→motion hoặc MoRAE baseline. Tại đầu đích, một nhánh dự đoán hệ số warp đơn điệu và xác suất nên can thiệp cho tay trái/phải riêng, dùng các đặc trưng thân, cổ tay và ngón có cùng thời gian. Huấn luyện từ hai nguồn: perturbation cân bằng marginal với warp biết trước, và lỗi timing thật gán từ output ngoài fold đã qua kiểm tra đúng nội dung. Mặt nạ và predictor JEPA có thể học đặc trưng cục bộ phục vụ hai đầu ra, có đối chứng từ encoder ngắn huấn luyện trực tiếp. Dạy trường hợp pose gốc và ứng viên không chắc chắn trả về đồng nhất. Cùng một đầu warp có thể chạy một lần sau ODE, hoặc tại ít mức $t$ cố định nếu ablation chứng minh lợi ích trên rollouts. Bản thực nghiệm tìm kiếm offline phải ghi số lần scorer được gọi. Tốc độ của head amortized cần đo bằng latency thật.

Claim nghiên cứu có thể kiểm tra là đo **quan hệ giữa articulators** qua matched-marginal counterfactuals và dùng quan hệ đó để sửa có điều kiện chỉ các đoạn có lệch thời gian, trong khi giữ hướng khớp và hình tay đã có theo thứ tự. Cùng một warp cho cả chuỗi ngón giữ các tư thế dọc đường liên tục và thứ tự, còn nội suy rời rạc thay giá trị tại các frame. Lỗi chọn sai dấu, thiếu contact hoặc sai hình tay vẫn cần generator và evaluator riêng. Hướng này có tiền lệ gần ở Guided Time Warping và mô hình thời lượng. Điểm cần phân xử là correction ở output sinh, bằng teacher học từ hoán đổi đối xứng, có quyền chọn identity và có lợi hơn temporal smoothing ở cùng điều kiện sinh. Chỉ đầu tư head khi chạy offline có hiệu số hình học đáng kể, chênh ngữ nghĩa không xấu, và tập độc lập có ví dụ timing thật. [Guided Time Warping](https://people.csail.mit.edu/ehsu/work/sca07gtw/) · [SIGNER](https://arxiv.org/abs/2506.07460).

**Kết quả trên output sinh.** Trên 96 clip CSL dev, bản sửa áp dụng cho 15 đầu ra ở 5 NFE và 16 ở 20 NFE. Tại 5 NFE, chênh JPE tay là −0,00022 [−0,00208; 0,00186] và PA tay tăng 0,00108 [0,00018; 0,00215]. Kết quả 20 NFE cũng có chênh JPE rất nhỏ. Khả năng sửa một lỗi được tạo ra trên pose thật chưa chuyển thành lợi ích trên generator. Dừng đề xuất head sửa nhịp cho công thức này. [Pilot output sinh](../../../outputs/morae_slp/shared_clock/generated_csl/summary.json).

### Chẩn đoán phần dư hình tay và hướng ưu tiên tiếp theo

Dùng cùng 96 output 5 NFE để định lượng mức thay đổi tối đa quan sát được từ hai kiểu can thiệp. Căn timeline tham chiếu theo cánh tay. Giữ nguyên output thân và cổ tay, số frame, text và noise. Oracle timing được phép đọc ngón GT để tìm một warp cho các hình tay generator đã sinh. Oracle hình tay nạp rotvec ngón thật vào timeline đã căn. Đối chứng lấy ngón từ một câu khác có độ dài tương tự của cùng signer tham chiếu.

| Can thiệp trên cùng output | DTW-JPE tay ↓ | DTW-PA-JPE tay ↓ | DTW-JPE thân ↓ |
|---|---:|---:|---:|
| Đường thẳng cơ sở | 9,0118 | 1,7843 | 6,6084 |
| Oracle timing ngón | 8,9673 | 1,7420 | 6,6084 |
| Hình ngón thật, câu đúng | 8,6263 | 0,2654 | 6,6084 |
| Hình ngón thật, câu khác | 9,1021 | 1,9538 | 6,6084 |

Thay hình ngón đúng câu giảm 85,1% PA tay, trong khi warp dùng GT giảm 2,4%. Thay hình ngón từ câu khác làm PA tay tăng dù motion donor là motion thật. Oracle đọc đích nên các số chỉ định vị lỗi của pilot, không dự báo mức cải thiện có thể học từ text. PA tay đặc biệt nhạy với rotvec cục bộ. Oracle timing tìm một warp có giới hạn và tối ưu trên proxy rotation, có thể đánh giá thấp lợi ích của một warper khác. [Headroom hình tay](../../../outputs/morae_slp/shared_clock/hand_headroom_csl.json).

**Câu hỏi ưu tiên.** Với các đoạn có vị trí và chuyển động cổ tay gần nhau, câu hoặc gloss có cung cấp thông tin đủ để dự đoán hình ngón khác biệt giữa những dấu dễ nhầm không? Một mô hình sinh phải phân biệt các dấu khi hình thân và nhịp gần nhau. Gọi rõ các thay đổi có thể quy cho ngữ nghĩa sau khi qua kiểm tra người ký hoặc chú giải độc lập. Đối chứng tối thiểu gồm chỉ cánh tay, chỉ duration, text đảo đúng cặp, và chỉ crop động tác.

Thử tìm decoy cùng signer, số gloss, thời lượng ±20% và có chung ít nhất một gloss trên 560 cặp có hướng CSL validation. Còn 33 cặp thuộc 28 câu khi giới hạn chênh arm MSE bằng hệ số 1,2. Chấm đúng bằng arm-only đã đạt 82,1%, bằng ngón đạt 98,2%. Cohort vẫn có confounding mạnh từ tay. Không có cặp khác đúng một vị trí gloss trong ba mức sai số arm đã báo. Phép thử tiếp theo cần xây cohort **theo đoạn ký được xác nhận**, với nguồn giữ lại theo từ/phrase và người ký. Khóa tập đích trước khi thử scorer, match độ dài, động học arm và occupancy của frame. Yêu cầu chênh arm-only gần chance trong tập đánh giá, cùng cận dưới của hiệu số giữa model có text với model không text và text tráo dương. Giá trị quan sát được ở oracle xác định nơi cần đo tiếp. [Tìm cặp có điều kiện](../../../outputs/morae_slp/shared_clock/handshape_pairs_csl.json).

ASL-LEX 2.0 có 2.723 dòng. Sau lọc sign một tay, một morpheme, đủ mã và bỏ EntryID trùng, còn 592 mục. Ghép khác lemma và khác handshape nhưng giống mã movement, repeated movement, major/minor/second location, contact và ulnar rotation cho **3.153 cặp ứng viên gồm 439 mục**. Các mã từ điển còn thô, nên shortlist cần xác nhận lexical identity, ghép với motion từ nguồn có nhiều signer và sàng lọc lại bằng đo cánh tay. Giá trị của shortlist là bắt đầu từ đối chiếu ngôn ngữ được lập mã, với các cặp ASL ngoài benchmark continuous. Dùng connected component của đồ thị candidate để giữ mục từ liên quan trong cùng partition khi phù hợp. Đóng băng test isolated cho việc chọn probe, báo riêng mọi tài nguyên bên ngoài dùng để train. [ASL-LEX 2.0](https://asl-lex.org/download.html) · [Phonological Perception of Sign Language Models](https://arxiv.org/abs/2606.28667) · [Danh sách ứng viên](../../../outputs/morae_slp/shared_clock/asl_handshape_shortlist.csv) · [Thống kê và SHA của bảng nguồn](../../../outputs/morae_slp/shared_clock/asl_handshape_shortlist.json).

**Thiết kế ứng viên.** Huấn luyện một flow chung với hai nhánh $U$ cho thân/cổ tay và $H$ cho rotvec cục bộ hai tay, cùng noise time và cross-attention hai chiều. Cả train lẫn sampling cho nhánh tay đọc $U_t$ tại cùng noise level. Một JEPA trước codec dự đoán embedding hình ngón trong span bị che từ ngữ cảnh trước/sau, cánh tay và các token text. Với cặp control đã xác nhận, giữ gần như cùng điều kiện cánh tay rồi yêu cầu model phân biệt hai hình tay hợp lệ theo caption. Dùng phiên bản không thêm caption, caption tráo và auxiliary theo từ kiểu SignTok làm đối chứng tại cùng rate và matched loss hình học. Đo tác động riêng khi chỉ đổi vài token với cùng noise và cùng context $U_t$. Benchmark chính vẫn sinh đủ thân và tay từ text. Nếu test thông tin có điều kiện không qua, giữ backbone CFM và chuyển sang chất lượng nhãn hoặc dữ liệu phối hợp. Phân vùng cơ thể và phonology conditioning đã có tiền lệ. Phần cần chứng minh là phép kiểm soát nuisance theo vận động và khả năng chuyển **độ đặc hiệu hình tay** từ biểu diễn sang sinh. [SOKE](https://openaccess.thecvf.com/content/ICCV2025/html/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.html) · [Phonology-Guided Sign Language Motion Generation](https://openaccess.thecvf.com/content/CVPR2026W/GenSign/html/Hong_Toward_Phonology-Guided_Sign_Language_Motion_Generation_A_Diffusion_Baseline_and_CVPRW_2026_paper.html) · [SignTok](https://arxiv.org/html/2611.23944v2).

## Mốc benchmark và giao thức

| SignNMFlow đơn bộ | DTW-JPE thân / tay ↓ | DTW-PA-JPE thân / tay ↓ | BT BLEU-4 ↑ |
|---|---:|---:|---:|
| PHOENIX-2014T | 4,37 / 5,57 | 3,85 / 1,07 | 16,15 |
| CSL-Daily | 5,73 / 7,43 | 5,10 / 1,30 | 15,14 |
| How2Sign | 6,76 / 9,72 | 6,01 / 2,07 | 16,88 |

Ghi rõ hàng đơn bộ và multilingual. Phải đối chiếu fitting (SOKE hoặc NSA), FPS, lọc <30 giây trên giao thức SOKE How2Sign, định nghĩa PA thân và version scorer. SignNMFlow mô tả dùng BT của SOKE. Cách chọn độ dài lúc sinh và checkpoint đối chiếu BT chính xác vẫn cần xác minh trước khi gọi so sánh trực tiếp. Nếu thiếu, chạy replica và tất cả phương pháp có thể chạy qua cùng một scorer độc lập, đồng thời lưu điểm paper dùng scorer riêng. Review SOTA còn cần MaDiS, SEEL, SignTok, SeRV và MV-Sign ở các chế độ nguồn lực khác nhau. Chẳng hạn SEEL báo How2Sign DTW-JPE 5,62/8,88 trong bảng của họ, thấp hơn các số SignNMFlow về mặt số học. Phiên nghiên cứu đề xuất một chuẩn so khớp, với chỉ số ngữ nghĩa và độ tự nhiên độc lập. [SignNMFlow, bảng 1–2](https://arxiv.org/html/2609.33339v1#S4) · [SEEL, bảng 1](https://arxiv.org/html/2611.33588v1) · [MaDiS](https://arxiv.org/abs/2601.19577) · [SeRV v2](https://arxiv.org/abs/2609.05742v2) · [MV-Sign](https://arxiv.org/abs/2611.07811).

## Tái lập

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m configs.experiments.morae_slp.probe_shared_clock \
  --output outputs/morae_slp/shared_clock/csl_val.json
python -m configs.experiments.morae_slp.probe_how2sign_clock \
  --output outputs/morae_slp/shared_clock/how2sign_val.json
python -m configs.experiments.morae_slp.learn_shared_clock \
  --output outputs/morae_slp/shared_clock/learned_csl_val.json
python -m configs.experiments.morae_slp.probe_clock_reliability \
  --output outputs/morae_slp/shared_clock/clock_reliability_csl.json
python -m configs.experiments.morae_slp.probe_timing_metric \
  --output outputs/morae_slp/shared_clock/timing_metric_csl.json
python -m configs.experiments.morae_slp.pilot_retimed_flow \
  --output outputs/morae_slp/shared_clock/retimed_flow_csl --seeds 0 1
python -m configs.experiments.morae_slp.pilot_retimed_flow --family loss \
  --output outputs/morae_slp/shared_clock/timing_loss_csl --val-clips 96 --updates 1800 --seeds 0
python -m configs.experiments.morae_slp.probe_timing_anchor \
  --output outputs/morae_slp/shared_clock/timing_anchor_csl.json
python -m configs.experiments.morae_slp.probe_timing_teacher \
  --architecture temporal --cross-corpus --save-models \
  --output outputs/morae_slp/shared_clock/timing_teacher_temporal_transfer.json
python -m configs.experiments.morae_slp.probe_timing_teacher \
  --architecture local --cross-corpus --save-models \
  --output outputs/morae_slp/shared_clock/timing_teacher_local_transfer.json
python -m configs.experiments.morae_slp.probe_timing_codec \
  --output outputs/morae_slp/shared_clock/timing_codec_csl.json --seeds 0 1
python -m configs.experiments.morae_slp.probe_timing_correction --calibrate \
  --output outputs/morae_slp/shared_clock/timing_correction_calibrated_val.json
python -m configs.experiments.morae_slp.pilot_generated_timing \
  --output outputs/morae_slp/shared_clock/generated_csl
python -m configs.experiments.morae_slp.probe_hand_headroom \
  --prediction outputs/morae_slp/shared_clock/generated_csl/linear_5nfe.npz \
  --output outputs/morae_slp/shared_clock/hand_headroom_csl.json
python -m configs.experiments.morae_slp.probe_handshape_pairs \
  --output outputs/morae_slp/shared_clock/handshape_pairs_csl.json
python -m configs.experiments.morae_slp.propose_asl_handshape_pairs \
  --source outputs/morae_slp/shared_clock/asl_lex_candidate_sources/signdata.csv \
  --output outputs/morae_slp/shared_clock/asl_handshape_shortlist.csv
python -m pytest -q tests/morae_slp/test_retimed_flow.py tests/morae_slp/test_timing_loss.py
```

Các thí nghiệm sử dụng các fitting đã có trong workspace và chỉ đọc official train/val. Pilot đường flow dùng bộ chấm chung của repo, 256 clip dev cố định, 2.500 update mỗi nhánh và mỗi seed. Cả ba nhánh lấy cùng mẫu huấn luyện, noise và duration. Lượt đầu hoàn thành hai điểm của seed 0 đường thẳng, sau đó dừng do warp được nâng lên float64 trong nhánh kế tiếp. Bản sửa cast warp theo dtype của pose và kiểm tra bằng test riêng. Lượt tiếp tục dùng lại hai điểm đường thẳng sau khi khớp manifest và duration. Do số frame cố định 61 và các nhánh chưa dùng BT, các điểm dev chỉ phục vụ chọn cơ chế.
