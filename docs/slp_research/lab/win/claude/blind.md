# win · Clip mù của `win_both_csl_s1` · 30/12/2026, 19 giờ 38

Video: `outputs/slp_review/win_both_csl_s1/blind/clip_001.mp4` đến `clip_009.mp4`, bảng ghi `review.csv` cùng thư mục. Chín clip validation CSL, chọn theo độ dài với hạt giống 20261230, không theo điểm. `verify_panel.py` đã khớp mã băm, tên và số khung. AGY xem và ghi `agy/blind.md` **trước khi** mở `key.json`.

**Tôi xem gì.** Tám khung cách đều của clip 001, 005, 009. Chưa mở `key.json`. Tôi đã biết điểm trung bình của hai bản trước khi xem, nhưng không biết A hay B là bản nào. Ảnh tĩnh không cho biết nhịp hay độ giật, nên nhận xét này chỉ về dáng.
- 001: hai bản cùng dáng ở phần lớn khung (hai tay chỉ vào má). Khác ở 1,24 giây (B hai tay, A một tay cao) và 2,92 giây (A còn tay trái, B thả). B hết sớm hơn.
- 005: gần như trùng nhau từ 0,6 giây. Bản B giơ ngón trỏ rõ hơn ở 0,2 giây.
- 009: khác ở 0,88 và 3,28 giây, chỗ khác về ký hiệu chứ không phải về chất lượng.
- Không thấy khớp gãy, ngón méo hay tay xuyên thân ở 24 khung mỗi bản. **Không phân được bản nào tốt hơn.**
Còn thiếu: xem chuyển động đủ chín clip ở tốc độ thật, và người biết ngôn ngữ ký hiệu.

# `fpd_v2_h2s_s0` · clip mù, giao 23 giờ 23

`outputs/slp_review/win_fpd_v2_h2s_s0/blind/`, 9 clip How2Sign, hạt giống 20261231, có cột người thật. Hai bản là Residual seed 0 và FPD-Flow v2, **thân và cánh tay giống hệt nhau, chỉ ngón khác**. Chưa ai mở `key.json`.
Điểm số đã biết trước khi xem, nên người xem chỉ được mù về bên nào là bên nào.
**Cần chấm:** ngón có rõ dáng hơn không, có gập sai hay xuyên nhau không, có run hoặc đứng cứng không, và bản nào gần người thật hơn ở bàn tay. Ghi mốc giây.
**Luật khóa:** v2 không được bị chọn kém *rõ* ở từ 3 clip trở lên, và không có lỗi ngón mới lặp lại. Nếu vướng thì không đưa vào bảng cho tới khi sửa, dù PA-Hands tốt hơn.

## Mở khóa `win_fpd_v2_h2s_s0`, 23 giờ 35

Ghi chú của tôi trước khi mở (chỉ xem khung hình của 002 và 009): 002 A hơi sắc hơn, 009 B hơi mở hơn, chênh lệch rất nhỏ, cả hai còn xa người thật.
A/B được xáo theo từng clip, nên phỏng đoán "B luôn là v2" của AGY là sai và phiếu vẫn mù thật.
**Residual được chọn 6 (hai rõ: 002, 009), v2 được chọn 1 (003), hòa 2.**
Mốc "kém rõ từ 3 clip" chưa chạm, nhưng lỗi làm mềm dáng ngón lặp lại ở nhiều clip.

# `fpd_v2_fenv_h2s_s0` · clip mù, giao 01:34 ngày 31/12

`outputs/slp_review/win_fpd_fenv_h2s_s0/blind/`, 12 clip How2Sign, hạt giống mới 20270101, có cột người thật. A/B xáo theo **từng clip**, không phải B luôn là một bản. Thân giống hệt nhau, chỉ khác ngón.
Luật đã khóa trước khi train: số clip bản sửa bị chọn kém không được nhiều hơn số clip được chọn hơn quá 2. Chấm như lần trước, chú ý ngón trỏ, ngón bị mềm và tay giữ quá lâu. Điền trước khi mở `key.json`.

## Mở khóa `win_fpd_fenv_h2s_s0`, 02:05 ngày 31/12

**Bản sửa được chọn 6 (một rõ: 010), Residual được chọn 2 (007, 009), hòa 4.** Đạt luật (kém không quá hơn 2 clip). Lần trước, v2 chưa sửa là 1 so với 6. Một người xem, 12 clip, 6 khung/giây; người xem đã biết điểm số chung nhưng không biết bên nào là bên nào.

## Mở khóa `win_fenv_vs_const_h2s_s0`, 02:41 ngày 31/12

**Bản sửa 8 (năm rõ), v2 × hằng số 4 (một rõ).** Hơn 4 clip, luật cần 3: **giữ bản sửa** thay vì hằng số.

# `fpd_v2_fenv_h2s_s1` · clip mù, giao 02:41

`outputs/slp_review/win_fpd_fenv_h2s_s1/blind/`, 12 clip, hạt giống 20270103, Residual seed 1 với bản sửa seed 1. Luật như seed 0: bản sửa không được kém quá 2 clip.

## Mở khóa `win_fpd_fenv_h2s_s1`, 03:02 ngày 31/12

**Bản sửa 6, Residual 2 (003, 007), hòa 4, không có lần nào thua rõ.** Cùng tỉ số với seed 0. Hai seed: 12–4, hòa 8.

# `fpd_v2_floor_h2s_s2` · clip mù, giao 03:52 ngày 31/12

`outputs/slp_review/win_fpd_floor_h2s_s2/blind/`, 12 clip, hạt giống 20270104, Residual seed 2 với bản chỉ giữ sàn. Luật như cũ: không được kém quá 2 clip.

## Mở khóa `win_fpd_floor_h2s_s2`, 04:12 ngày 31/12

**Residual 8 (hai rõ: 009, 011), bản chỉ giữ sàn 1 (008), hòa 3.** Kém 7 clip, luật cho phép 2: **trượt nặng.**
