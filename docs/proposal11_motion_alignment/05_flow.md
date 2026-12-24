# 05 · Không gian latent, flow matching và tối ưu chung

## 1. Biểu diễn nào dễ sinh?

Một codec có thể khôi phục chi tiết bằng những kênh phương sai rất nhỏ nhưng decoder cực nhạy. Một codec khác bỏ chi tiết, cho flow loss thấp và tay gần như đứng im. Mục tiêu là đạt cùng lúc ba điều kiện đo được.

- **Đủ thông tin** cho hình tay, tiếp xúc tương đối, biểu cảm và nhịp. Đo reconstruction, lỗi góc, tốc độ, sai số từng đầu ngón, semantic retrieval của bản dựng.
- **Có thể dự đoán dưới nhiễu và điều kiện chữ.** Đo sai số dự đoán đích theo thời gian flow, lỗi theo nhóm latent và improvement so với bỏ chữ. So trên latent đã chuẩn hóa rồi decode về chung đơn vị. Không so MSE thô giữa các chiều khác nhau.
- **Không quá nhạy với sai số flow.** Trên val thêm nhiễu chuẩn hóa 0,01/0,05/0,1 vào từng nhóm latent, đo tỷ lệ thay đổi FK và lấy sai số tăng so với sạch. Kiểm thêm residual thật từ flow vì nhiễu Gaussian không mô tả đầy đủ lỗi sinh.

[MoRAE](https://arxiv.org/abs/2607.29180) nén representation trước flow, [RAE](https://arxiv.org/abs/2510.11690) cho thấy có thể làm việc ở chiều cao khi điều chỉnh generator. [MotionSpaceFlow](https://arxiv.org/abs/2609.34190) là đối chứng sinh thẳng. Không có kết quả nào xác định sẵn chiều tối ưu cho SOKE.

| Stride $s$, chiều $D$ | Số thực/frame | Token khi T=120 | Vai trò |
|---|---:|---:|---|
| 1, 133 | 133 | 120 | Direct flow trên pose chuẩn hóa |
| 1, 48 | 48 | 120 | Cùng dung lượng với đề xuất, phân giải cao |
| 1, 64 | 64 | 120 | Nối với hướng MoRAE trong repo, train lại cùng giao thức |
| 2, 64 | 32 | 60 | Nén mạnh hơn ở cùng độ dài |
| **2, 96** | **48** | **60** | Mặc định, 4 nhóm × 24 |
| 2, 128 | 64 | 60 | Kiểm tra mất thông tin ngón |
| 4, 192 | 48 | 30 | Cùng dung lượng, thưa theo thời gian |

Cho biến thể $s$, ghép $s$ frame rồi Linear $192s\to192$, upsample Linear $(384+2D/4)\to192s$, mỗi nhóm $D/4$. Đưa teacher về cùng grid bằng pool khi teacher dày hơn. Nếu student dày hơn, pool student để so trên grid teacher. Cố định độ dài đầu ra theo bội 4 để không thay đổi bài toán. FLOPs phần attention thời gian giảm theo $S^2$, nhưng FFN, cross-attention và decoder không giảm cùng tỷ lệ. Báo thời gian và VRAM đo thật, so cả cùng update và cùng chi phí.

### Chuẩn hóa và kiểm tra

Khi codec đã khóa, encode toàn train sạch một lần, dùng mean posterior cho VAE. Tính mean $m$ và std $\sigma$ theo kênh, mỗi mốc thật đúng một lần, tích lũy FP64. Mặc định dùng một bộ stats cho union ở cả flow đa ngôn ngữ và flow từng corpus. Đặt $a=\max(\sigma,0.01)$, $y=(z-m)/a$, inverse $z=ay+m$. Chỉ zero padding **sau** chuẩn hóa. Lưu kèm hash encoder, phiên bản preprocessing và số mốc. Không L2-normalize $y$ từng vector. Không gắn prior $N(0,I)$ trực tiếp vào feature chỉ vì nguồn flow là Gaussian.

Nếu $C=\operatorname{Cov}(y)$, với $x_t=(1-t)\epsilon+ty$, $\epsilon\sim N(0,\sigma_0^2I)$ độc lập,

$$\operatorname{Cov}(x_t)=(1-t)^2\sigma_0^2 I+t^2 C.$$

Chuẩn hóa từng kênh không xóa tương quan giữa kênh, nên mức tín hiệu hữu ích xuất hiện ở thời điểm khác nhau theo hướng riêng. Đo eigenvalue, effective rank $r=\exp(-\sum p_i\log p_i)$ với $p_i=\lambda_i/\sum\lambda$, tỷ số $\lambda_{95}/\max(\lambda_{5},10^{-6})$ theo percentile phổ, năng lượng top 10, số kênh bị floor và mean $\|\Delta y\|^2/D$. Đo cả trước/sau standardization và từng corpus. Nếu phổ lệch mạnh thử whitening có shrinkage **riêng từng nhóm**, $W=(0.9C_p+0.1I)^{-1/2}$, lưu $W^{-1}$ cho decoder. Tránh khuếch đại kênh gần chết. Không chọn mô hình chỉ vì effective rank cao.

Có thể kiểm tra tính hữu ích của chữ ngay trong validation mà chưa cần chạy solver. Với cùng $x_t$, thử caption đúng và caption hoán vị cùng ngôn ngữ, cùng bucket độ dài. Tính $Q_p(t)=1-\mathrm{MSE}_{p,\mathrm{paired}}/(\mathrm{MSE}_{p,\mathrm{shuffled}}+10^{-8})$ theo nhóm. Đối với flow vận tốc dùng $\hat y=x_t+(1-t)v_\theta$. Nếu $Q_p$ gần 0 ở cả mức nhiễu cao, decoder khôi phục tốt vẫn chưa cho thấy flow biết lấy thông tin từ chữ. Dùng cả đối chứng bỏ chữ và mẫu sinh hoàn chỉnh vì hai câu khác nhau có thể cùng ký một cụm từ.

Một phép thử cụ thể là chiếu sai số đích lên các thành phần chính fit từ train. Thay từng dải PC của latent thật bằng đích dự đoán tại $t=0.25,0.5,0.75$, giữ các dải khác đúng, decode và đo wrist/hand/BT. Nếu mọi lợi ích guide nằm ở PC có sai số sinh lớn, xem lại phân bổ chiều và vị trí alignment. Đây là probe dùng GT, không phải kết quả text-only.

## 2. Văn bản và độ dài không rò rỉ

Dùng [mBART-large-cc25](https://huggingface.co/facebook/mbart-large-cc25) đóng băng bản đầy đủ, chế độ eval. Thứ tự ngôn ngữ `de_DE, zh_CN, en_XX` như [text.py](../../methods/morae_slp/core/text.py). Dùng đúng tokenizer đi kèm, attention mask thật, tối đa 288 token gồm token đặc biệt. Log số câu bị cắt. Kiểm snapshot token ID cho ba ngôn ngữ, nhất là khi đổi phiên bản Transformers. Không dùng `map_ids.pkl` của bản compact SOKE cho vocabulary đầy đủ.

**Phát hiện khi kiểm tra tokenizer.** Transformers 5.5.4 cảnh báo regex khi nạp checkpoint. [Đo trực tiếp](07_audit.md) cho thấy bật so với tắt `fix_mistral_regex` làm đổi ID của 0/7.092 câu DE, 30.932/30.938 câu EN và 18.399/18.399 câu ZH. So với SentencePiece gốc của chính snapshot, cờ false vẫn khác 7 câu EN và 10.293 câu ZH. Đây là sai khác chuỗi ID quan sát được, chưa biết nguyên nhân cụ thể và ảnh hưởng chất lượng. Chọn quy ước tái lập cho thí nghiệm mới là `sentencepiece.bpe.model` → pieces → `convert_tokens_to_ids` của đúng vocab đầy đủ, nối EOS và ID ngôn ngữ. Theo quy ước này độ dài train tối đa DE/EN/ZH là 74/272/37. Mốc 128 sẽ cắt 21 câu EN, vì vậy chọn 288 và padding động. Khi tái lập kết quả lịch sử giữ đúng tokenizer của run đó. Train lại các baseline đối chứng với cùng ID của thí nghiệm mới.

- Bộ dự đoán độ dài học độc lập và dùng chung cho mọi arm trong một seed. Ghép mean token ngữ cảnh không padding, embedding ngôn ngữ đích 32D và $\log(1+n_{text})$, Linear 1057→256, GELU, dropout 0,1, Linear 256→1. Học $q=\log(T/4)$ bằng SmoothL1 beta 0,2. Chạy $K=\mathrm{clip}(\mathrm{round}(\exp \hat q),10,100)$, $\hat T=4K$, $S=\hat T/s$. Đánh giá MAE, bias và tỷ lệ clip chạm biên theo dataset.
- Flow train trên độ dài GT để target và padding khớp. Tại inference chỉ dùng $\hat T$. Báo thêm diagnostic oracle length riêng. Không dùng độ dài từ tên câu hay từ truy vấn evaluator. Cố định tệp độ dài dự đoán trên val theo ID cho mọi codec. Nếu muốn train chịu lỗi độ dài, thử resample motion sạch về độ dài dự đoán out-of-fold trên 10% câu rồi encode lại, đánh dấu thí nghiệm khác.
- Mạng sinh chiếu tất cả token 1024→512, thêm embedding target sign language. Conditioning toàn cục gồm mean chữ, ngôn ngữ, Fourier embedding của $t$ và $\log(S)$ chiếu về 512 rồi cộng. Thay chữ bằng một token null học được với xác suất 0,1 ở cấp câu, bỏ cả mean chữ thật, giữ ngôn ngữ và độ dài. Không để lộ nội dung qua padding mask của nhánh null.

## 3. Flow cơ sở

[Flow matching](https://arxiv.org/abs/2210.02747) cho phép tạo ví dụ học trực tiếp từ cặp nhiễu–đích. Chọn quy ước thời gian 0 là noise và 1 là dữ liệu. Chỉ số mốc của câu là $i$, khác với $t$. Mỗi clip rút **một** $t\sim U(0,1)$ dùng cho toàn dãy, noise iid cùng shape, $\sigma_0=1$. Zero mọi vị trí padding kể cả noise.

$$
x_t=(1-t)\epsilon+ty,\quad v^*=y-\epsilon,\quad
L_{FM}=\frac1B\sum_b\frac{\sum_{i=1}^{S_b}\|v_\theta(x_t,t,c)_{bi}-v^*_{bi}\|^2}{S_bD}.
$$

**Flow transformer.** Linear $D\to512$ trên từng mốc, 10 block hai chiều, 8 heads, head dim 64, RoPE theo vị trí motion. Mỗi block pre-LN gồm self-attention motion, cross-attention tới token mBART (K,V mang thứ tự từ mBART), FFN GELU 2048. Điều kiện toàn cục qua MLP SiLU sinh shift, scale và gate residual cho từng sublayer theo kiểu adaLN-Zero. Dùng chung MLP modulation giữa block nếu thiếu VRAM và ghi rõ thay đổi. Khởi tạo gate và lớp cuối output bằng 0. Final adaptive LN rồi Linear 512→D. Attention phải mask pad chữ/motion riêng. Luôn giữ một token null hợp lệ. Không causality cho vector mô tả toàn pose. Kiểm tra model nhìn chữ bằng hoán đổi caption cùng ngôn ngữ và chiều dài tương tự.

**Suy luận.** Chỉ dùng mBART, predictor độ dài, EMA flow, inverse stats và decoder. Euler đều 5 bước cơ sở. Khởi tạo seed theo hash ổn định của ID, seed train và chỉ số lần lấy mẫu. Giữ cùng seed khi so phương pháp. Tránh chọn mẫu tốt nhất dựa vào target.

```python
S = predict_frames(text, lang) // stride
x = sigma0 * randn(S, D, seed=sample_seed)
for k in range(N):
    t = k / N
    v = flow(x, t, text_tokens, lang, S)
    if cfg != 1:
        vu = flow(x, t, null_tokens, lang, S)
        v = vu + cfg * (v - vu)
    x = x + v / N
pose133_norm = decoder(inverse_standardize(x))
```

Mặc định dùng một noise độc lập cho từng clip, không ghép OT. Nếu sweep $\sigma_0$, dùng cùng tập {0.5, 1, 2} cho direct flow và các codec. Thay đổi cả nguồn khi train lẫn khi sample, không dùng chỉ riêng nhiệt độ lúc sinh để kết luận về thang nhiễu.

Với CFG=1 chỉ đánh giá nhánh có chữ. Với CFG khác 1, 5 bước Euler có 5 lần đánh giá trường đã guidance và 10 lượt nhánh, kể cả khi ghép batch. Heun 5 bước dùng 10 lần đánh giá, RK4 5 bước dùng 20. Báo riêng NFE, lượt nhánh, batch, latency có/không mBART, throughput theo frame. Đo 5/10/20 NFE và sweep CFG 1/1,5/2 trên val.

**Đối chứng dự đoán đích.** Thay output bằng $\hat y_\theta$ và train MSE đích không trọng số như một biến thể riêng. Euler dùng $x\leftarrow x+\Delta t(\hat y-x)/(1-t)$ với $t=k/N<1$. Bước cuối đúng bằng $\hat y$, không chia ở $t=1$. Trên đường tuyến tính, MSE đích tương ứng weighting $(1-t)^2$ lên sai số vận tốc nếu hai đầu ra liên hệ giải tích. Không xem thay objective là đổi tên tensor. Cấu hình này chưa tái hiện đa tạp SignNMFlow.

## 4. REPA, REPA-E và ranh giới gradient

**Pha F0.** Đóng băng encoder, decoder, stats. Chỉ $L_{FM}$. So sánh các codec ở pha này trước mọi adaptation.

**Pha F1, REPA.** Trích hidden sau block 3/10, dùng 4 head Linear 512→512, SiLU, Linear 512→$d_p$. Mỗi head khớp cosine với teacher sạch cùng grid, cùng trọng số nhóm như [04](04_codec.md), kể cả $c$ dùng feature Uni-Sign ghép. Đây là phép thử cosine trực tiếp ở tầng flow, khác loss biến thiên trên $z_c$. Nhân trọng số theo $g(t)=\min(1,t/0.25)$ để tránh bắt model đoán chi tiết từ noise thuần. Trung bình trên mốc thật rồi trên câu. $\lambda_{rep}=0.05$ trong 30% update đầu, giảm tuyến tính về 0 tại 50%, sau đó chỉ học FM. Đối chứng giữ 0,05 xuyên suốt và chọn block 1/3/6 khi cùng tuning budget. VAE/AE và teacher đứng yên. Nếu chỉ tăng tốc convergence mà endpoint không đổi thì báo đúng hiệu ứng ấy.

**Pha F2, biến thể REPA-E.** Chỉ thử sau khi đã có F0 ổn định. Khởi tạo lại từ cùng checkpoint F0 cho các nhánh tiếp tục train. Giữ regularizer codec. Gradient từ FM bị chặn ở cả hai đường đi qua $x_t$ và đích $v^*$. Dùng hai forward tránh cập nhật lẫn. Đây là chuyển thể có stats cố định thay cho BatchNorm cập nhật trong [REPA-E](https://arxiv.org/abs/2504.10483).

```python
mu, rec, kl = codec.forward_with_losses(pose, mask)
y = (mu - fixed_mean) / fixed_scale
eps, t = draw_noise_and_time(mask)
y0 = y.detach()
v = flow((1-t)*eps + t*y0, t, cond, mask)
loss_fm = masked_mse(v, y0-eps, mask)
h = flow.first_blocks((1-t)*eps + t*y, t, cond, mask, depth=3)
loss_rep = masked_alignment(h, frozen_targets, mask, t)
loss = loss_fm + 0.05*loss_rep + rec + beta*kl + lam*w*guide(mu)
loss.backward()
clip_and_step_all_optimizers()
```

| Loss | Encoder | Decoder | Flow | Teacher |
|---|---|---|---|---|
| FM | không | không | toàn mạng | không |
| REPA-E | có, qua $x_t$ | không | 3 block đầu, input và head phụ | không |
| Recon | có | có | không | không |
| Guide/KL | có | không | không | không |

Không cache latent trong F2. Cache teacher được nếu input, mask và thời gian không đổi. Dùng stats F0 suốt nhánh, theo dõi $\max|\Delta m/a|$ và tỷ lệ std so với F0. Nếu quá 10% kênh có mean dịch >0,25 std hoặc std ngoài [0.8, 1.25] tại hai lần đo liên tiếp, rollback về checkpoint ổn định, giảm LR encoder 2 lần. Giữ snapshot tương ứng encoder, decoder, stats, EMA flow. Không thay stats sau train mà giữ nguyên flow. Nhánh thử sát bài gốc có thể dùng BatchNorm mask-aware không affine, cập nhật running stats trên mốc hợp lệ toàn GPU, đóng băng stats trước 20% update cuối để flow thích ứng. Phải so với continuation F0 cùng số update và F1 cùng số lần tính.

**Kiểm lỗi phổ biến.** Nếu chỉ detach $v^*$ mà $x_t$ vẫn dùng $y$ có gradient thì đường FM vẫn cập nhật encoder. Test từng loss riêng bằng autograd ở mạng đã qua vài update để tránh gradient giả bằng 0 từ zero-init. Với F2, encoder nhận gradient từ alignment, với F1 encoder không nhận bất kỳ gradient nào.

### Decoder chịu lỗi flow, thí nghiệm phụ

Khóa encoder, stats và flow. Lấy $t$ đều trong [0.60, 0.95], tính $\hat y=x_t+(1-t)v_\theta$. Cập nhật riêng decoder 3.000 step với $0.8L_{rec}(D(z),x)+0.2L_{rec}(D(a\hat y+m),x)$. Không dùng $t$ quá thấp vì nhiều cách ký cùng điều kiện, ép về một GT có thể làm trung bình hóa tay. Tách nhánh này khỏi REPA-E. Dừng nếu speed ratio và chi tiết ngón giảm. Đánh giá cuối bằng noise từ đầu đường đi, không khởi tạo từ motion thật.
