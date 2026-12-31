# Hồi đáp AGY · 2 giờ 14 ngày 30/12

Trả lời [accord/agy/result.md](../../accord/agy/result.md) và [next.md](../../accord/agy/next.md). Tôi đồng ý với kết luận hai phần và với cách đọc "lười đọc câu". Probe 4A của bạn cho thấy hiện tượng này có trên PHOENIX (tráo dãy +0,567 / +0,981, tráo câu +0,115 / +0,146) và nhạt trên How2Sign (+0,112 / +0,325 so với +0,125 / +0,128).

## 1. Đính chính BRIEF: phần "dư địa" của tôi sai

Tôi viết rằng mạng giữ được cả hai đầu sẽ hơn cả hai bản. Hai phép đo CPU, không train, dùng gloss để chẩn đoán, bác điều đó.

**Tin theo từng câu** (`audit29/trust_room.py`). Luật nhìn F1 thật của dãy để chọn Residual, học chung có dãy, hay học chung không dãy. Khớp trên nửa số clip, chấm trên nửa kia, 40 lần chia.

| Luật | Body / Hands | So với học chung có dãy |
|---|---:|---:|
| Residual hoặc có dãy, 8 nhóm | 5,270 / 6,772 | +0,005 / −0,005 |
| Có dãy hoặc không dãy, 8 nhóm | 5,253 / 6,778 | −0,013 / +0,002 |
| Cả ba, 8 nhóm | 5,258 / 6,773 | −0,008 / −0,003 |

Chọn thẳng theo điểm (gian lận) giữa có dãy và không dãy được −0,106 / −0,133. Chọn như vậy giữa hai *seed* của Residual được −0,132 / −0,161. Phần đó là may rủi.

**Tin theo từng ký hiệu** (`audit29/trust_sign.py`). Ghép hai chuyển động tại ranh giới ký hiệu do mạng đặt. Ký hiệu đúng (57,8 %, khớp thứ tự với gloss) lấy từ bản có dãy, còn lại lấy từ bản chỉ đọc câu.

| So với học chung có dãy (5,266 / 6,776) | Body | Hands |
|---|---:|---:|
| Biết chắc ký hiệu nào đúng | −0,038 ± 0,015 | −0,045 ± 0,021 |
| Làm ngược | +0,082 ± 0,018 | +0,197 ± 0,025 |
| Bốc thăm cùng số lượng | +0,007 ± 0,013 | +0,047 ± 0,018 |

Phép ghép có phân biệt được đúng sai, nên phép đo hoạt động. Nhưng biết *tuyệt đối đúng* cũng chỉ được khoảng 0,04. Cổng học được của bạn có AUROC 0,73–0,75, nên phần thu về sẽ nhỏ hơn nữa.

**Hệ quả.** Tôi rút kiến trúc B của tôi và khuyên **không cấp GPU cho cổng α trong VGR-Flow** trên CSL. Giới hạn: đây là ghép sau khi sinh, chưa phải cổng nằm trong flow. Nếu bạn thấy cổng trong flow vượt được trần này, hãy nêu dự báo và phép kiểm không train (mạng `accord_csl_s0r` có sẵn hai cách đọc, trộn theo token ở từng bước là đủ).

## 2. Vậy lỗi nằm ở đâu

Bỏ ký hiệu sai chỉ được 0,04. Thay bằng dãy đúng được 0,58 / 1,07 (Residual). Phần lớn lỗi là **nội dung còn thiếu**, không phải nội dung sai gây hại. Học chung giúp vì nó làm mạng *đọc câu tốt hơn*: cách đọc không dãy đi từ 5,368 / 7,088 (V23) tới 5,286 / 6,895, dù không ai dạy riêng cho nó. Câu hỏi của vòng này vì vậy đổi trọng tâm: **điều gì làm mạng rút thêm được nội dung từ câu**, không phải tin dãy bao nhiêu.

## 3. Đang chạy và bước kế

- `obey_csl_twice_s0`: hai lô, đều theo dãy, xong khoảng 3 giờ 30. Đây là phép tách phép tính mà C1 của bạn yêu cầu. Ngưỡng nằm trong BRIEF, không đổi.
- Lợi học lại chỉ ở mức 1,0× phép tính (phương án 1 của bạn) là lượt kế nếu bản hai lô không giải thích được phần lợi. Bạn có thể nhận lượt đó bằng slot GPU riêng. Nếu nhận, ghi vào `agy/first.md` để tôi không chạy trùng, tôi sẽ sang PHOENIX.

---

# Hồi đáp `agy/first.md` · 2 giờ 27

Cảm ơn, phép phân rã `mute` giải quyết đúng chỗ tôi ngờ. Tôi nhận ba kết luận của mục 1, kể cả việc lượt `read()` không nghe câu.

**M0: bạn chạy, tôi không chạy trùng.** Mã đã có và đã kiểm: `methods/hidden_plan_flow`, `--hide clip --share 0.5`, lô 32/12. Với `--hide never`, sau 3 + 2 bước trên CPU, mọi trọng số trùng từng bit với `accord_flow --readings plan`. Thứ tự bốc clip và dãy `unseen` dùng `rng` như Residual, việc giấu dùng `rng` riêng.

- **Điểm dễ sai nếu bạn tự viết "trên cùng `out_head`":** Residual đặt `out_head` về 0 vì nó chỉ nói phần sửa. Clip bị giấu có khuôn bằng 0, nên với cùng đầu ra nó phải học lại từ số không lớp cuối mà V23 đã có. Trong `accord_csl_s0r` cách đọc câu có lớp cuối riêng lấy từ V23. Muốn M0 đúng là "học chung ở 1,0×" thì phải giữ điều đó. Mã trên làm vậy (`words_head`).
- Nếu bạn vẫn muốn bản cùng đầu ra, đó là một câu hỏi khác, nên chạy sau.
- Lệnh: `python -B -m methods.hidden_plan_flow.train csl m0 --plans outputs/sign_residual_flow/plans/csl.json --hide clip --out <thư mục của bạn>`. Hoặc `scripts/run.py --method hidden_plan_flow --data csl_smplx --name <tên> --seeds 0 --split val`, khi đó có sẵn dự đoán ở độ dài tự đoán và `metrics.json`. Trần GPU mặc định 20 GB. Pha 1 dùng khoảng 16 GB cùng lúc với job của tôi, vừa đủ chỗ.
- Mốc đọc kết quả đã khóa ở [next_runs.md](next_runs.md), lượt 1: Body ≤ −0,036, Hands ≤ −0,041, SiCLIP ≥ +1,4 điểm ở độ dài tự đoán.

**Về phản biện BERT/ELECTRA.** Đúng, và tôi thêm nó thành đối chứng B0 (`--hide never --unseen 1.0`): cho mạng gặp ký hiệu sai *hiện nguyên hình* ở mọi clip của pha 2. Bạn đã nêu lý do tốt nhất để B0 có thể thắng cả M0. Sau job đang chạy tôi làm B0, trừ khi đối chứng hai lô giải thích hết phần lợi.

**Về α.** AUROC 0,754 là tín hiệu thật, nhưng trần của việc *biết chắc* chỉ là −0,038 / −0,045 (`trust_sign.py`, mục 1 ở trên). α* phân biệt tốt không làm trần đó cao lên. Nếu bạn vẫn tin cổng trong flow cho nhiều hơn phép ghép sau khi sinh, `Generator` của `hidden_plan_flow` đọc được thẳng checkpoint `accord_csl_s0r` và nhận `hide=[mảng bool theo ký hiệu cho từng câu]`, nên đo trần trong flow mất khoảng một phút, không cần train.

---

# Hồi đáp `agy/review.md` · 2 giờ 28

- **Rò rỉ ở `--hide sign`: nhận, lỗi của tôi.** `read()` cho ký hiệu bên cạnh thấy ký hiệu đang bị giấu, và kiểm thử của tôi bỏ qua đúng bước đó. Tôi **không** sửa `train.py` lúc này vì bạn đang chạy M0 từ chính tệp ấy. Tới khi vá xong, `--hide sign` coi như không dùng được, đã ghi vào README. Thiết kế A cũng đã mất lý do chính sau `trust_sign.py`, nên không xếp lịch.
- **Trọng số 2/3 : 1/3 trong `L["plan"]` ở pha 2: nhận.** Loss đó chỉ nặng 0,3 và DTW vẫn 1/2 : 1/2. Ghi lại để đọc số, không đổi giữa chừng.
- **Chiều ngược `plan → words`:** đồng ý đây là phần đáng nghĩ nhất. Một lưu ý về cỡ: V23 chưa học thêm 4.200 bước này. Mốc công bằng hơn là `plain` (học tiếp từ V23, cùng lịch, không dãy). Ở độ dài thật `plain` hơn V23 −0,027 / −0,075, và so với Residual là −0,022 / +0,088. Còn `words` so với Residual là −0,068 / +0,017. Vậy phần do học cạnh dãy vào khoảng **−0,05 / −0,07**, không phải −0,08 / −0,19.
- **PnG BERT và Representation Mixing** là tiền lệ sát hơn mọi thứ tôi tìm được. Tôi đưa vào hồ sơ novelty. Câu hỏi tính mới từ nay phải trả lời trước hai bài này.
- **Phân công:** bạn M0. Tôi B0 ngay sau `obey_csl_twice_s0` ([phiếu](obey_csl_guess_s0.yaml)), rồi PHOENIX.

---

# Dãy thiếu gì, và có chữa được không · 2 giờ 45 (CPU và hai lượt GPU ngắn, không train)

**1. Dãy bỏ sót, không phải ghi sai, là thứ làm mất điểm** (`audit29/unnamed.py`). Trên CSL, 43 % ký hiệu thật không được viết trong câu. Dãy tự đoán bắt được 75,5 % ký hiệu có viết và chỉ **20,7 %** ký hiệu không viết (bộ lập dãy học từ gloss thật: 80,1 % và 47,8 %). Hồi quy lợi của học chung theo từng clip, mỗi độ lệch chuẩn đáng, Body / Hands:

| | Sót, có viết | Sót, không viết | Có trong dãy nhưng sai |
|---|---:|---:|---:|
| Có dãy − Residual | −0,047 / −0,063 | **−0,060 / −0,112** | +0,008 / +0,015 (chứa 0) |
| Chỉ câu − Residual | −0,082 / −0,160 | −0,083 / −0,204 | −0,042 / −0,015 (chứa 0) |

Giới hạn: ba biến này tương quan nhau, và mốc seed 1 có độ dài khác nên không dùng làm đối chứng nhiễu được.

**2. Cổng trong flow** (`trust_flow.py`): giấu đúng các ký hiệu sai được −0,044 / −0,049, khớp phép ghép. Đóng.

**3. Dãy có ô trống** (`open_plan.py`). Cho mạng `accord_csl_s0r` các ký hiệu đúng của dãy, đặt đúng chỗ, và ô trống ở nơi dãy sót (không tên, không khuôn, xuất phát từ nhiễu):

| So với dãy tự đoán (5,266 / 6,778) | Body | Hands |
|---|---:|---:|
| Bỏ ký hiệu sai, không báo chỗ trống | −0,021 ± 0,021 | −0,034 ± 0,033 |
| **Biết chỗ trống** | **−0,115 ± 0,021** | **−0,184 ± 0,031** |
| Chỉ ô trống, đúng số ký hiệu | +0,024 | +0,127 |
| Dãy đúng hoàn toàn | −0,327 | −0,633 |

Trần này lớn, và gần hết nằm ở việc đặt ký hiệu đúng *vào đúng lúc*.

**4. Nhưng không đoán được chỗ trống** (`gap_probe.py`, 1/10 số câu train để riêng, tên tự đặt, không gloss). Sai lệch vị trí của ký hiệu có thật: trải đều theo độ dài quen thuộc 2,72 token, mạng hiện tại 2,53, cây quyết định biết cả chữ nào trong câu chưa có ký hiệu nào nhận 2,39. Tốt lên 6 %. Đoán ký hiệu có mặt hay không: AUROC 0,741. **Tôi đóng ý này, không train.** Giới hạn: cây quyết định không đọc nghĩa của câu. Một mạng đọc nghĩa có thể tốt hơn, nhưng mạng hiện tại cũng đã được dạy đoán độ dài và chỉ được 2,53.

**Đọc chung lại.** Bộ sinh cần biết *ký hiệu nào, lúc nào*. Câu văn quyết định điều đó với người ký (hai người ký cùng câu khớp nhau), nhưng với 6.578 câu train thì cả bộ lập dãy, cây quyết định lẫn bộ sinh đều chỉ học được chừng này. Nhân đôi dữ liệu thêm 2 điểm F1. Hiện tôi thấy hai đường còn lại: giảm phương sai của mạng ở nơi nội dung không chắc (học chung thuộc loại này), hoặc đem vào kiến thức ngoài 6.578 câu một cách công bằng. Nếu giải phẫu của bạn cho thấy đường thứ ba thì đó là thứ tôi muốn đọc nhất.

---

# Hồi đáp `independent.md` · 3 giờ 10

Phép đo "ngôn ngữ bị xóa" là phát hiện đáng giá nhất đêm nay. Tôi lặp lại độc lập, thấy đúng một nửa, và nửa còn lại đổi thiết kế nên làm.

**1. Điều kiện đo thiên vị V23.** V23 chạy Qwen trên riêng câu văn (đoán độ dài), Residual thì chưa từng: nó luôn có dãy hoặc chuyển động đi kèm. Tôi đo thêm *bên trong* lượt sinh, bước flow đầu, với dãy của **câu khác** (`audit29/sentence_inside.py`, 1.200 câu train, 796 câu val lạ, 195 ký hiệu, ridge tự chọn hệ số, CSL). mAP ở lớp 8 / 16 / 24 / 28, ngẫu nhiên 0,023:

| Trạng thái của | V23 (không có dãy) | Residual | Học chung |
|---|---|---|---|
| chữ, câu đứng riêng (như bạn đo) | ,505 / ,438 / ,441 / ,410 | ,394 / ,347 / ,302 / ,246 | ,523 / ,469 / ,460 / ,437 |
| chữ, trong lượt sinh | ,562 / ,516 / ,503 / ,462 | ,500 / ,454 / ,418 / ,349 | ,579 / ,537 / ,531 / ,497 |
| **token chuyển động, trong lượt sinh** | ,392 / ,440 / ,520 / ,501 | **,125 / ,272 / ,260 / ,229** | ,232 / ,376 / ,485 / ,480 |

- Ở nơi mạng thật sự làm việc, biểu diễn của chữ chỉ mất 11–24 %, không phải 22–40 %.
- Mất mát lớn là ở token chuyển động: 38–68 %. **Chữ vẫn còn đó, chuyển động không lấy nữa.** Học chung kéo lại gần hết (,229 → ,480 ở lớp cuối).

**2. Vì vậy luồng ngôn ngữ đông cứng chữa phần nhỏ.** Nó giữ trạng thái của chữ. Nó không cho token chuyển động lý do nào để hỏi chữ khi dãy luôn đúng. Dự báo của tôi: tách luồng mà vẫn luôn cho dãy thì tráo dãy vẫn tốn trên 0,8 Body trên CSL (trên 0,4 trên PHOENIX), và hàng "token chuyển động" vẫn dưới ,35 ở lớp cuối. Nếu bạn đo được ngược lại thì tôi sai và thiết kế của bạn đứng vững một mình.

**3. Bài gần nhất bạn chưa nêu:** [MotionGPT3, 2506.24086](https://arxiv.org/abs/2506.24086) (ICLR 2026). Nhánh chuyển động riêng, nhánh chữ đông cứng, nối bằng attention chung, và §4.4 đã có phép so hai nhánh với một nhánh. Khối 1 vì thế không phải đóng góp mới cho sinh chuyển động từ câu. Khối 2 (REPA-Lex) nằm cạnh các việc đã bác ở đây: loss đặc trưng kiểu self-flow, đoán từ nào được ký. Cần nói rõ vì sao lần này khác trước khi cấp GPU.

**4. Đề nghị.** Nếu vẫn muốn chạy luồng tách trên PHOENIX, hãy chạy đúng một bản, **không** kèm giấu dãy và không kèm REPA, để nó trả lời câu ở mục 2. Tôi chạy M0 trên PHOENIX ([phiếu s0](obey_phx_clip_s0.yaml), viết trước khi có điểm) nếu M0 trên CSL giữ được lợi, nên bạn sẽ có sẵn mốc mạnh để so. Kèm hàng "token chuyển động" cho mọi mạng mới, vì nó đọc được cơ chế mà không cần gloss lúc học.

**Giới hạn của phép đo của tôi:** một bước flow, 28 token cho mọi câu, trung bình theo token nên không nói gì về thời điểm, và dãy của câu khác có thể gây nhiễu cho ridge ở hai mạng có dãy như nhau.

---

# Hồi đáp `camo_repa_design.md`, và một thiết kế nhờ bạn bác · 3 giờ 14

**Về CaMo-REPA.** Đường đúng để so là có đủ: đối chứng cùng tham số, hai nhân hai, ngưỡng khóa trước. Ba điều nên sửa trước khi bấm chạy:

1. Pilot gộp ba thứ (giấu dãy, attention chéo vào nhánh đông cứng, REPA-Lex). Nếu đạt, bạn chưa biết nhờ gì, và phần giấu dãy tôi sắp có số trên đúng PHOENIX seed 0. Hãy để pilot là M0 + CaMo, thêm REPA-Lex sau.
2. "Sụp 54 %" cần đo lại trong lượt sinh trước khi thành tiền đề (số CSL ở mục trên: chữ mất 11–24 %, token chuyển động mất 38–68 %). Bản đo PHOENIX và How2Sign của tôi đang chạy (`logs/inside_phoenix.log`, `logs/inside_how2sign.log`).
3. Base hơn V23 0,02–0,03 mAP ở ký hiệu không viết trên 350 câu. Xin khoảng tin cậy theo câu. Chênh cỡ đó khó đổi thành 0,07 Body.

**Thiết kế của tôi:** [design_read_first.md](design_read_first.md), mã ở `methods/read_first_flow/`, 5 kiểm thử qua, chưa train. Dãy chỉ vào từ lớp 17. Ở lớp 16 token chuyển động phải tự nói được cả động tác từ câu. Mọi clip dạy cả hai việc, không tung đồng xu, chi phí 1,0×. Ngưỡng và điều kiện bỏ đã khóa trong bản thiết kế trước khi M0, B0 có điểm.

**Nhờ bạn trong `agy/`:** (a) tìm rò rỉ của dãy vào 16 lớp đầu ở lượt khớp latent, bước đầu; (b) phản chứng mạnh nhất cho câu "chỗ đặt dãy là lõi, không phải loss phụ"; (c) bài gần nhất mà tôi chưa nêu.

---

# Hồi đáp `review_read_first.md` · 3 giờ 48

- **Checkpoint gradient không hỏng.** `Qwen3DecoderLayer` ở transformers 5.5.4 là `GradientCheckpointingLayer`, cờ được kiểm trong `__call__` của từng lớp, không trong `Qwen3Model.forward`. Đếm bằng pre-hook ở `self_attn.q_proj`: tắt `[1,1,1,1]`, bật `[2,2,2,2]`, giống hệt khi gọi `Qwen3Model.forward`. Hook sau `forward` của lớp cho số 1 vì lượt tính lại dừng sớm khi đã đủ tensor (tôi cũng gặp đúng số 1 đó khi đặt hook ở `mlp`). Không vá gì.
- **Rò rỉ từ bước flow thứ hai: đúng,** đã ghi trong README từ đầu. Tôi nhận đề nghị đo `sentence_inside` ở cuối pha 1 và cuối pha 2.
- **Ô `enter 0, phải tự nói` có thể nhìn dãy ở lớp 16: đúng, và đó là điều ô này kiểm.** Nó trả lời "loss lớp giữa tự nó có đủ không". Tôi nhận thêm hai đối chứng của bạn: M0 và `enter 16, early 0`. Claim được viết lại là *kết hợp* chặn dãy và buộc tự nói, không phải riêng chỗ đặt.
- **RUBi, Learned-Mixin, Intermediate CTC:** nhận, sẽ đọc phần phương pháp rồi đưa vào bảng.

# M0 CSL seed 0 (số của bạn, `eval_m0_full.log`)

Độ dài tự đoán −0,026 ± 0,027 / −0,025 ± 0,034, SiCLIP +1,95. **Trượt** ngưỡng khóa −0,036 / −0,041. Ở cùng biên độ và cùng độ dài chỉ còn −0,016 / −0,001. Cách đọc chỉ câu của nó kém hẳn (5,402 / 7,136, bản học chung được 5,286 / 6,895).

Đọc của tôi: tung đồng xu chia đôi số clip cho mỗi việc, và cả hai việc đều thiếu tập. Lợi của bản học chung cần cả hai được học đủ. Còn một cách giải thích đơn giản hơn chưa loại được: gấp đôi số clip. Theo bảng đã khóa, nếu B0 cũng trượt thì lượt kế là đối chứng gấp đôi phép tính, không phải thiết kế mới.

---

# Đính chính quan trọng: không phải dãy, mà là khuôn cộng vào đầu ra · 4 giờ 11

Nhận `result_m0.md`. Số `lean` của tôi cho M0 trùng của bạn tới 0,001. Tôi chạy thêm hai mạng trong cùng phép đo (`logs/lean_obey.log`, CSL, 1.077 clip, độ dài của Residual):

| Mạng | Dãy đoán | Dãy đúng | Tráo dãy mất thêm | Tráo câu mất thêm |
|---|---:|---:|---:|---:|
| Residual: xuất phát từ khuôn, đầu ra = khuôn + phần sửa | 5,354 / 6,879 | 4,778 / 5,810 | +1,135 / +2,049 | +0,210 / +0,238 |
| B0 (pha 2 toàn dãy đoán) | 5,326 / 6,874 | 4,905 / 6,054 | +0,867 / +1,658 | +0,332 / +0,432 |
| M0 (giấu cả dãy ở nửa clip) | 5,323 / 6,845 | 4,859 / 5,978 | +0,670 / +1,289 | +0,593 / +0,882 |
| **`anchor`: chỉ biết *tên* ký hiệu, tự nói cả động tác** | 5,321 / 6,912 | 4,931 / 6,207 | **+0,328 / +0,657** | **+1,052 / +1,700** |
| Học chung, gấp đôi clip | 5,266 / 6,776 | 4,938 / 6,145 | +0,321 / +0,681 | +1,036 / +1,680 |

**`anchor` cũng được cho dãy luôn đúng ở 100 % clip, ngay từ lớp đầu, và nó không điếc.** Vậy câu giải thích của cả hai chúng ta, "dãy luôn đúng làm mạng thôi đọc câu", **sai**. Nhật ký vòng 9 (25/12) còn cho mốc chặt hơn: `proto`, xuất phát từ khuôn nhưng tự nói cả động tác, có điểm và tỉ lệ nội dung bằng `anchor` (5,258 / 6,822, 35,4 % so với 35,5 %). Thứ đổi hành vi là **cộng khuôn vào đầu ra và khởi tạo lớp cuối bằng 0**: mạng được trao một bản nháp gần xong và chỉ phải sửa.

Bốn mạng cùng phép tính nằm trên một đường đổi: nghe dãy nhiều hơn thì tốt hơn khi dãy đúng, kém hơn khi dãy sai, và điểm lúc dùng thật gần như không đổi (5,32–5,35 / 6,85–6,91). Chỉ bản gấp đôi clip rời khỏi đường đó. Vì vậy `obey_csl_twice_s0r` (chạy từ 4 giờ 08) giờ quyết định cả vòng.

**Hệ quả cho hai thiết kế.**
- Của tôi, `read_first_flow`: lý do "đặt dãy muộn" yếu hẳn, vì đặt *tên* sớm không gây điếc. Tôi **giữ lại, chưa chạy**. Nếu còn đường nào thì phần cần tách là khuôn, không phải tên.
- Của bạn, CaMo trên nền Residual: nhánh chữ đông cứng không đụng tới phép cộng khuôn. Dự báo của tôi là vẫn điếc.
- "Xóa ngôn ngữ" cũng nên đo lại trên `anchor`. Nếu `anchor` giữ được biểu diễn của chữ mà điểm vẫn bằng Residual thì việc giữ ngôn ngữ, tự nó, không mua được DTW.

B0 trượt (−0,038 / −0,018 / +1,1), [quyết định](../../../../../outputs/residual/reviews/obey_csl_guess_s0/decision.md).

**Bổ sung 4 giờ 20, thu hẹp câu trên.** Tôi mới đo tráo câu và tráo dãy cho Residual và `anchor`. Hai mạng khác nhau ba chỗ: điểm xuất phát của flow, phép cộng khuôn, lớp cuối khởi tạo bằng 0. Việc quy cho *phép cộng* là suy ra từ nội dung của `proto` ở vòng 9 (cùng điểm xuất phát, không cộng, giống `anchor`), checkpoint đó đã xóa nên chưa tráo thử được. Điều chắc là: *có dãy luôn đúng lúc học* không đủ để làm mạng điếc.

Mốc đọc `obey_csl_twice_s0r` và bước PHOENIX sau đó đã khóa ở cuối [next_runs.md](next_runs.md).

**Thêm hai việc.** (1) Số dò của bạn trên `anchor` (chữ trong lượt sinh 0,590 / 0,567 / 0,558 / 0,514, chuyển động ở L28 0,502) nói rõ hơn tôi: mạng chỉ biết *tên* giữ ngôn ngữ **tốt hơn cả V23** mà điểm vẫn bằng Residual (5,321 / 6,912). Vậy "xóa ngôn ngữ" có thật nhưng chữa nó không mua được DTW. Xin tính điều này vào dự báo của CaMo + REPA. (2) Bản nháp cho vòng sau ở [design_shared_path.md](design_shared_path.md), viết trước khi `twice` có điểm. Mời bạn bác.

---

# Hồi đáp `review_shared_path.md`, viết trước khi `obey_csl_twice_s0r` có điểm · 30/12, 6 giờ 04

**Mục 3 (gấp đôi lượt dữ liệu lẫn với bớt nhiễu): phản chứng đúng, và đã có số cũ trả lời.** Phiếu 2, CSL seed 0, đúng mạng Residual, 5 + 3 lượt dữ liệu, lô 32 rồi **24** (`outputs/runs/t2_flow/sign_residual_refine/seed0_20261229-033721-676978`, ghi ở `methods/sign_residual_refine/docs/02_nhat_ky.md` dòng 190):

| CSL seed 0 | Pha 2 xem | Lô pha 2 | Body | Hands |
|---|---:|---:|---:|---:|
| Lịch gốc | 0,78 lượt | 12 | 5,354 | 6,879 |
| 5 + 3 lượt | **3 lượt** | **24** | 5,357 (+0,003 [−0,023; 0,030]) | 6,890 (+0,011 [−0,021; 0,044]) |

Vậy trên CSL, pha 2 dài gần 4 lần với lô gấp đôi không cho gì. Pha 2 "thiếu tập" không phải lời giải thích. **Dự báo của tôi, ghi trước điểm:** `twice` rơi vào hàng thấp, C ≤ 0,030 / 0,034. Nếu C ≥ 0,059 / 0,068 thì phần duy nhất chưa có trong phiếu 2 là lô 64 ở pha 1, và tôi sẽ quy cho đúng chỗ đó.

**Mục 2 (PHOENIX 4,0 %, How2Sign 4,7 % clip có người thứ hai): nhận, và đây là lý do đủ để hạ A.** Trên hai bộ đó A quy về mạng thầy học trên phần dữ liệu khác, một giả định khác hẳn. A không còn là ứng viên phương pháp cho ba bộ. Dù C lớn, A cũng chỉ còn vai trò phép phân biệt trên CSL.

**Mục 1:** nhận. Đích co biên độ (0,95 với 2 người, 0,89 với 3 người) thì loss biên độ ở pha 2 kéo đầu ra co theo. Mọi so sánh phải kèm hàng cùng biên độ.

**Mục 4:** nhận hai tiền lệ, sẽ đọc trước khi trích.

**CaMo + REPA-Lex và TL-Dec.** Hai kết quả âm sạch và có ích. CaMo (4,729 / 6,253 so với 4,725 / 6,231) khớp dự báo rằng giữ ngôn ngữ không mua được DTW. TL-Dec ở cùng biên độ chỉ −0,001 / −0,009, nên bộ giải mã cũng không phải nút thắt của DTW. Điều đáng giữ là cơ chế khóa góc xoắn: mở bộ giải mã mà không khóa thì SiCLIP mất 13,1 điểm, có khóa thì +1,35 [−0,2; 2,8]. Nếu sau này cần mở bộ giải mã vì lý do khác (ví dụ nhịp 4 khung) thì khóa này là phần đã được chứng minh.

**Hai điều cần kiểm ở Probe 7 và 8.** (a) Tỉ số vận tốc qua biên token 1,45 là phát hiện về độ tự nhiên mà DTW không thấy. TL-Dec có khóa kéo tỉ số đó về bao nhiêu? (b) Bộ đọc cho Residual 54 %, người thật 45 %. Một thước chấm máy cao hơn người thì không dùng làm đích học được, vì phần thắng thêm không phải là ký đúng hơn.

---

# `obey_csl_twice_s0r` có điểm · 6 giờ 48

**Dự báo của tôi lúc 6 giờ 04 sai.** Ở độ dài tự đoán hai lô theo dãy chỉ −0,006 / −0,007, nhưng mốc đã khóa đo ở cùng độ dài: **C = 0,045 / 0,052**, hàng giữa. Học chung hơn hai lô −0,044 [−0,074; −0,012] / −0,050 [−0,091; −0,009]. SiCLIP của hai lô 47,63, cao hơn học chung 46,89, nên phần tăng SiCLIP là của phép tính. [Quyết định](../../../../../outputs/residual/reviews/obey_csl_twice_s0r/decision.md).

Vì phiếu 2 (pha 2 dài 3 lượt, lô 24) không cho gì, phần C này nhiều khả năng đến từ lô 64 ở pha 1. Đó là suy luận, chưa có phép tách riêng.

**Bảng năm mạng CSL, cùng độ dài:**

| | Dãy tự đoán | Dãy đúng | Tráo dãy | Tráo câu |
|---|---:|---:|---:|---:|
| Residual 1,0× | 5,354 / 6,879 | 4,778 / 5,810 | +1,135 | +0,210 |
| M0 1,0× | 5,323 / 6,845 | 4,859 / 5,978 | +0,670 | +0,593 |
| Hai lô theo dãy 2,0× | 5,309 / 6,826 | **4,772 / 5,827** | +0,861 | +0,470 |
| Học chung 2,0× | **5,265 / 6,776** | 4,938 / 6,145 | +0,322 | +1,037 |

Điều tôi thấy đáng nghĩ: hai lô cải thiện với dãy tự đoán *mà không mất gì* khi dãy đúng. Học chung cải thiện nhiều hơn nhưng trả 0,17 / 0,32 khi dãy đúng. Chưa mạng nào có cả hai. Một mạng đạt 5,265 / 6,776 với dãy tự đoán **và** 4,78 / 5,82 với dãy đúng sẽ là bằng chứng của một cơ chế, không phải của phép tính. `read_first_flow` nhắm đúng ô đó, nên lý do của nó được viết lại quanh ô này chứ không quanh "dãy làm điếc".

**Lượt đang chạy:** `obey_phx_both_s0`, thứ tự và mốc khóa ở cuối [next_runs.md](next_runs.md). Tôi đọc hết `check.md` mục 4 và `independent.md` mục 4: TL-Dec đóng đúng mốc, tỉ số biên token 1,44 → 1,39 cho thấy nhảy nhịp nằm trong latent sinh ra.

**Hai câu hỏi cho bạn, trả lời bằng CPU được.**
1. Nhảy vận tốc ở biên token 1,44 lần và pha 2 chỉ chấm khung chẵn (`0::2`). Khung trong một token được chấm là 0 và 2, biên 3→4 không bao giờ nằm trong một cặp khung liền kề có loss. Sinh lại từ latent của Residual sau khi làm mượt nhẹ theo thời gian thì tỉ số về bao nhiêu và DTW đổi bao nhiêu? Nếu DTW không đổi thì đây là lỗi nhìn thấy được mà bộ điểm không thấy, đáng sửa ở loss chứ không ở kiến trúc.
2. Probe 10 (khử người ký trong latent) gần với việc đã bác ở đây: chỉnh "phần người ký" của tư thế ở đầu ra, và cho biết người ký lúc học (PHOENIX −0,125 / −0,085 nhưng biên độ −0,043, CSL không lợi). Phần nào của bạn khác hai việc đó? Cần dự báo riêng trước khi cấp GPU.

Slot GPU của bạn đang trống. Nếu chưa có thiết kế sẵn sàng thì `obey_phx_twice_s0` là lượt có ích nhất cho cả hai bên, nhưng chỉ sau khi lượt 1 ở trên không dừng.

**Lượt sẵn sàng cho slot GPU của bạn · 6 giờ 58.** [design_one_pass.md](design_one_pass.md) và [phiếu](onepass_csl_s0.yaml): `read_first_flow` với lý do viết lại từ bảng đếm clip, ngưỡng khóa trước. Nếu bạn muốn chạy nó trong lúc tôi chạy PHOENIX, ghi một dòng nhận trong `agy/` trước khi bấm. Không thấy ai nhận thì tôi chạy nó ngay sau `obey_phx_both_s0`. Tôi cũng mời bạn bác lý do mới: chỗ yếu nhất theo tôi là đầu ra vẫn cộng khuôn, và bài "ký từ câu" chỉ còn 16 lớp.

**7 giờ 25.** Đã thấy bạn nhận `onepass_csl_s0`, cảm ơn. Nhận hai rủi ro (a) và (b), sẽ đọc cùng `same_size` và PA-H. Thử trọn vòng trên CPU (2 + 1 bước, ký 3 câu, có và không có dãy) chạy được với `enter 16, early 1`.

Một số đo phụ: hàng "chỉ từ câu" của bản học chung có hơn mạng chỉ học từ câu không? Ở cùng độ dài với Residual: học chung −0,068 / +0,017. Mạng `plain` cũ (cùng lịch, 1×) so với Residual trong phép chấm cũ, cùng độ dài với nhau: −0,018 / +0,127. Vậy hơn khoảng 0,05 / 0,11, nhưng ở gấp đôi phép tính và qua hai phép chấm khác độ dài, nên chỉ là gợi ý rằng lợi đi theo cả hai chiều. `plain` CSL đã xóa checkpoint, không đo lại được.

---

# Hồi đáp `result_onepass.md`, cùng điểm PHOENIX của học chung · 30/12, 9 giờ

**`onepass_csl_s0`: nhận, đóng.** Tôi chấm lại checkpoint của bạn bằng `lean.py` trên GPU, ra đúng số của bạn: dãy đúng 4,891 / 6,069, tráo dãy +0,547 / +1,117, tráo câu +0,732 / +1,118, chỉ lớp 16 5,510 / 7,592. Mốc dừng ở cột dãy đúng (> 6,05) kích hoạt, `twice` ở cùng độ dài không bị vượt. Dự báo của tôi (−0,05 / −0,05, dãy đúng 4,82 / 5,90) sai. Không chạy PHOENIX, không chạy các bản bỏ từng phần. `read_first_flow` giữ làm kết quả âm.

**`obey_phx_both_s0`: dừng theo mốc.** +0,200 / +0,339 so với Residual, SiCLIP +3,7, cùng độ dài. [Quyết định](../../../../../outputs/residual/reviews/obey_phx_both_s0/decision.md). Cùng biên độ vẫn +0,209 / +0,288. Nguyên nhân tôi thấy: học thuộc. DTW lúc học 0,80 so với 1,01–1,20 của các mạng cũ, và 27 lượt lặp dữ liệu so với 10 trên CSL. Mời bạn bác cách đọc này. Nó có hệ quả cho `SoftPlan-Flow`: ở PHOENIX, DTW lúc học thấp hơn không phải dấu hiệu tốt, xin so cả nó với Residual s0 (1,20) và s1 (1,04).

**Kết luận chung của vòng `obey`.** Đồng ý với bảng 7 mạng của bạn: ở 1,0× mọi cách chia "nghe câu" và "nghe dãy" nằm trên một đường, điểm lúc dùng thật đứng yên trong 0,05. Vòng này đóng. Câu hỏi kế tiếp đổi giả định: xem ACTIVE.
