# SLP tab 0 · quyết định hiện hành từ 29/12/2026, 21 giờ

**Chỉ đạo mới nhất lúc 22 giờ 02 ngày 29/12.** AGY tab 2 đồng hành cùng Claude tab 0 tới khi tìm được phương pháp có đóng góp mới và kết quả mạnh có bằng chứng. Áp dụng [quy trình liên tục](lab/WORKFLOW.md), luôn đọc [ACTIVE](lab/ACTIVE) để lấy mã hiện hành. [nf29](lab/nf29/BRIEF.md) là điểm xuất phát. Các hạn đêm nay và giới hạn tổng cộng một pilot đã hết hiệu lực. Mỗi lần một job có quyết định riêng. Tự chuyển vòng sau phản biện, bác bỏ, đổi kiến trúc, xác nhận seed, chuyển bộ và ablation. Claude quản lý code và runner chính. Từ 23 giờ 34 AGY tự nghiên cứu song song và được dùng thêm một tiến trình GPU khi đủ VRAM theo [hướng độc lập](lab/INDEPENDENT.md). AGY tự kiểm, đồng thiết kế và có thể chủ trì giả thuyết mới. Chưa có quyền mở test mới.

Đọc [quy trình](RESIDUAL.md) và [skill dự án](../../.claude/skills/slp-research/SKILL.md) sau compact. Mục tiêu của người dùng là **DTW-JPE Body ↓, Hands ↓, SiCLIP R@1 ↑** với chuyển động rõ, tự nhiên trên PHOENIX-2014T, CSL-Daily, How2Sign. Theo dõi riêng DTW-PA-JPE. Xem [mốc đối thủ và cách chấm](BENCHMARKS.md). BLEU-4 chỉ là phụ. Val text-only tự dự đoán độ dài. Chưa được mở test. Residual là đối chứng đã khóa. Có thể thiết kế lại toàn bộ kiến trúc, giữ bản gốc.

**Bổ sung 21 giờ 15.** Người dùng yêu cầu đồng thời **ý tưởng hay, kiến trúc có đóng góp** và **kết quả thực nghiệm mạnh**. Sau tiếp quản đọc [DESIGN.md](DESIGN.md). Trước pilot ghi câu hỏi, trực giác, hai thiết kế khác nhau trên giấy, đối chứng tối giản, phản biện novelty và phép thay lõi cùng năng lực. Một biến thể tăng điểm do tuning chỉ là baseline. Một ý tưởng tốt vẫn phải qua kiểm chứng.

**GPU chung, chỉ đạo ngày 30/12, áp dụng xuyên suốt.** Đọc [lab/GPU.md](lab/GPU.md) trước mọi launch. Mỗi tab một tiến trình GPU. Tổng peak hai job từ 26 GB trở lên, hoặc có peak chưa rõ, thì chỉ một job chạy, báo lượt trước, luân phiên một job mỗi bên. Kiểm bằng `python -B docs/slp_research/lab/gpu_turn.py --peak-mib N`. Không kill PID bên kia. Sổ lượt nằm trong GPU.md.

## CHỈ ĐẠO MỚI CỦA NGƯỜI DÙNG, 30/12/2026, 14 giờ 48. Ưu tiên cao nhất

Nguyên văn: "tôi vẫn muốn mục tiêu hơn SEEL và SignNMFlow ở hầu hết các chỉ số. hãy giúp tôi có mẹo hoặc trick nào đó / tuning / seed / cố gắng tuning kĩ làm sao để đạt kết quả tốt hơn SEEL và SignNMFlow trên hầu hết các chỉ số metrics tôi vẫn muốn thắng (nếu cần sửa module trong residual để thay thế hoặc cải tiến để nâng chất lượng) vẫn cho phép sửa". Trước đó: chấp nhận thua Body How2Sign so với SEEL.
- **KHÔNG gộp mạng** (người dùng, 14 giờ 52: "không dùng gộp mạng"). Kết quả cuối là một mạng.
- Được: tuning, nhiều seed, sửa và thay module của Residual. Làm trên thư mục khác, bản `methods/sign_residual_flow` giữ nguyên để đối chiếu.
- Vẫn cấm: rút hay cắt clip, chỉnh độ dài theo DTW, chọn bất cứ thứ gì trên test, mở test khi chưa xin.

## Hướng cũ đã khép lại

- [Kiểm tra ghép cặp ngày 29/12](AUDIT_29.md) có đủ Body, Hands, SiCLIP, PA, độ dài của chín đầu ra và phân tích lại biên clip trên cùng 383 câu dài. Lượt CSL seed 1 đã xong 21 giờ 07, exit 0. Body / Hands / SiCLIP của t7_cand là 5,434 / 7,010 / 44,75%, Residual cùng seed 5,373 / 6,903 / 44,85%. Runner cũ và watcher đã thoát.
- **Không mở rộng gói W + E + even.** Phiếu 7 tối ưu chỉ số phụ và cho phép Hand tăng tới 0,25 trên How2Sign. Điều này trái ưu tiên mới. Nhịp 16 khung là phát hiện định tính có ích, cần tách hiệu ứng khỏi thay xác suất t=0. Ghi nhận ngón How2Sign 0,8% trượt ngưỡng ban đầu 0,5%. Khoản trừ chu kỳ 4 là phân tích sau khi thấy dữ liệu.
- Kết quả thô val của `t8_even` trừ Residual cùng seed theo `metrics.json` là PHOENIX s1 −0,027 / −0,041 (CI theo clip của cả hai chứa 0), CSL s0 +0,012 / +0,071, How2Sign s1 +0,007 / +0,253. Không đổi cột nội dung để hợp thức hóa ô thua. `t6_writes` PHOENIX s1 là tín hiệu cần **giải thích**. Trên How2Sign s1 Body −0,023 nhưng Hands +0,043. Tránh chọn seed có lợi. Đọc [nhật ký §6–8](../../methods/sign_residual_refine/docs/02_nhat_ky.md) và [bảng từng khối](../../methods/sign_residual_refine/docs/01_bang_module.md) như lịch sử.
- `outputs/residual/STOP` cho `t7_cand_csl_s1` kết thúc an toàn. Chín việc chưa chạy đã tách ra `outputs/slp_research/review_20261229_205901/deferred.jsonl`. Snapshot gồm queue, trạng thái, code và chỉ thị cũ. Không khôi phục từ snapshot. Đọc trạng thái thực qua `python -B outputs/residual/runner.py show`, kiểm tra PID và `state.jsonl`. Không hồi sinh watcher `follow.py`. Giữ DAT/CT dừng.
- [Lịch sử tới 18 giờ 17](ARCHIVE_20261229.md), [DAT và CT](ARCHIVE_DAT_20261228.md) và các handoff cũ chỉ là bằng chứng. Các lệnh cũ đã hết hạn.

## Vòng đang mở: `table`, cập nhật 31/12/2026, 13:04. Đọc phần này trước

- **Test đã mở theo yêu cầu người dùng, seed 0** ([số và danh sách khóa](lab/table/claude/test_open.md)): PHOENIX 4,426 / 5,759 / SiCLIP 71,96; CSL 5,453 / 7,061 / 44,39; How2Sign 6,457 / 8,930 / 37,52. PA-Hands 1,203 / 1,364 / 2,113. **Không chọn hay chỉnh gì theo các số này.** Test tiếp phải xin lại.
- **Ablation ba seed, bỏ cả khối dãy ký hiệu + prototype + phần dư** (validation): giữ claim Hands ở How2Sign (0,139) và CSL (0,068). PHOENIX không có claim. Claim Body và nội dung mất ở cả ba bộ.
- **Chỉ giữ dãy ký hiệu, CSL: ĐÓNG, không bỏ phần nào.** Trung bình seed 1 và 2 là −0,032 / +0,016 / 0,000 / SiCLIP +0,89, đạt mốc số, nhưng clip mù thua Residual 3–11 (hòa 4). [Quyết định](../../outputs/residual/reviews/core_plan_csl_s2/decision.md). How2Sign seed 0: +0,037 / +0,029 / PA-Hands +0,019.
- **CorrFlow, người dùng đưa: ĐÓNG** ([số](lab/table/claude/corrflow.md)). Sửa ngón trong vòng sinh trừ sửa ở bước cuối: PA-Hands −0,0003 ± 0,0007 trên 600 clip How2Sign. Nhánh Body và Hands đóng từ trước.
- **Dãy ký hiệu là từ có nghĩa của chính câu** ([số](lab/table/claude/clock_only.md)): 100 / 77 / 99 % tên có sẵn trong câu ở PHOENIX / CSL / How2Sign, gần đúng thứ tự từ. Không được gọi là gloss hay thứ tự ký thật. Hướng tự học căn đơn điệu gác lại, `core_clock_h2s_s0` hủy trước khi chạy.
- **Dãy từ tách riêng ở How2Sign: trượt luật** (15:17): seed 0 −0,128, seed 1 +0,006 Hands so với `plain`. Chỉ giữ claim cho cả khối ([quyết định](../../outputs/residual/reviews/core_plan_h2s_s1/decision.md)). Seed 2 đang chạy để hỏi về prototype và phần dư.
- **Đang chạy (13:56):** `core_plan_h2s_s1` rồi `s2`, chờ GPU ([luật](lab/table/claude/plan_only_h2s.md)).
- **PHOENIX 5 + 3 đã qua clip mù:** Residual 10, 5 + 3 12, hòa 8 trên 30 clip hai seed ([số](lab/table/claude/blind_phx.md)). Giữ công thức, không viết "đẹp hơn".
- **[Bảng claim](lab/table/claude/claims.md):** số đủ mạnh cho bảng kết quả, **chưa có phương pháp mới**. Ý "DTW-JPE thưởng đường trung bình" đã có bài nói trước. Đoán thứ tự ký từ câu đã bác từ trước, không làm lại.
- **`fenv` được người dùng duyệt** (15 giờ 25): dùng cho How2Sign, thử PHOENIX và CSL seed 0, bộ nào trượt thì giữ bản cũ ([lệnh và mốc](lab/table/claude/fenv.md)). Chạy sau `core_plan_h2s_s2`.

## Vòng `win`, ĐÓNG (30/12, cập nhật 17 giờ 55)

[BRIEF](lab/win/BRIEF.md), [luật từng lượt](lab/win/claude/brief.md). Một mạng, không gộp.
- Lượt 1 `win_shape_csl_s0`: **loại**. 5,280 / 6,817 nhưng SiCLIP 44,01 → 40,11, tay phải còn 0,81 lần Residual. PA-Hands không đổi. Ở cùng cỡ động tác nhỏ, lợi Body chỉ còn 0,024 ± 0,027.
- Lượt 2 `win_both_h2s_s0`: học chung hai cách đọc trên How2Sign, **loại**. 6,517 / 9,062 / SiCLIP 36,12 so với 6,379 / 8,969 / 38,04, PA-Hands 2,134 so với 2,114. Không do cỡ động tác. [Quyết định](../../outputs/residual/reviews/win_both_h2s_s0/decision.md).
- `fpd_phx_s0` (AGY, `FPD-Flow` v1): **PA-Hands −0,069 ± 0,008 so với `t2_flow` s0, lần đầu cột này giảm rõ**, train và val như nhau, cùng cỡ tay. Nhưng Body +0,072, Hands +0,121 (chạm mốc dừng), nên v1 dừng. Ghép bộ phận: khoảng 0,04 Hands là do chính ngón mới, phần còn lại là thân và cổ tay. [Kết quả](lab/win/agy/result.md), [phản biện](lab/win/claude/reply.md).
- Lượt 3 `win_both_csl_s1`: **đạt**. −0,060 / −0,066, SiCLIP +2,23, cùng cỡ tay, seed 0 là −0,073 / −0,082 / +2,88. Học chung là công thức riêng của CSL, gấp đôi phép tính, không mới. [Quyết định](../../outputs/residual/reviews/win_both_csl_s1/decision.md), [clip mù](lab/win/claude/blind.md) chờ AGY xem.
- **`fpd_v2_phx_s0` (AGY, thân Residual s0 đông cứng, chỉ học đầu ngón):** Body 0,000, Hands −0,030, PA-Hands −0,037. Trượt ngưỡng −0,055 nhưng là bản đầu tiên giảm cả hai cột tay. Khoảng một phần tư lợi PA-Hands có thể do ngón mềm đi (`haa` −4 %). [Trả lời](lab/win/claude/reply.md).
- `win_base_csl_s2` (Residual seed 2): 5,330 / 6,871. Residual CSL ba seed: 5,352 ± 0,022 / 6,884 ± 0,017, PA-Hands 1,321.
- v2 trên PHOENIX còn trượt SiCLIP (−2,31, khoảng tin cậy chứa 0). Sau khi trừ phần ngón mềm đi: Hands −0,022, PA-Hands −0,034.
- `fpd_v2_csl_s0`: Body 0,000, Hands −0,015 ± 0,002, PA-Hands −0,034 ± 0,002 (1,319 → 1,285), SiCLIP −1,02. **Trượt ngưỡng PA-Hands −0,065.** Các ngưỡng khác đạt. Cùng cỡ lợi tương đối với PHOENIX (−2,6 % và −3,0 %).
- **`win_both_csl_s2`: đạt. Học chung là công thức của CSL.** Trung bình ba seed −0,065 / −0,076 / SiCLIP +2,51: 5,287 / 6,808 so với 5,352 / 6,884. Tuning, gấp đôi phép tính, không mới. Ước test Body khoảng 5,45 so với SEEL 5,48, chưa được gọi là thắng. [Quyết định](../../outputs/residual/reviews/win_both_csl_s2/decision.md).
- **`fpd_v2_h2s_s0` (AGY): đạt mọi mốc ở seed 0.** Body 0, Hands −0,037, PA-Hands −0,097 (2,114 → 2,017), SiCLIP −0,12; hơn bản lọc mượt cùng `haa` 0,095 PA-Hands. Lợi Hands còn 0,030 so với Residual làm mềm cùng `haa`, chỉ 0,009 khi phóng chuyển động ngón của v2 ra bằng Residual. **Đối chứng loss cũ, cùng đầu ngón: PA-Hands chỉ −0,006, Hands −0,021. Lợi PA-Hands thuộc về loss mới.** Mới một seed, clip mù `win_fpd_v2_h2s_s0` chưa chấm.
- **`fpd_v3a_phx_s0`: trượt** (PA-Hands −0,045, mốc −0,055).
- **Lỗi của v2 trên How2Sign:** ngón cử động trong clip chỉ còn 84 % Residual (CSL 96 %, PHOENIX 93 %), clip mù Residual 6, v2 1, hòa 2. Trả lại đủ chuyển động thì PA-Hands vẫn −0,093, Hands −0,027. Chưa đưa vào bảng; bản sửa `fpd_v2_fenv_h2s_s0` đã duyệt ([luật](lab/win/claude/reply.md)).
- **`fpd_v2_h2s_s1`:** lặp lại cả lợi (PA-Hands −0,098, còn −0,095 khi trả lại chuyển động) lẫn lỗi (ngón cử động 86 %).
- **`fpd_v2_fenv_h2s` (thêm số hạng giữ độ rộng), hai seed:** PA-Hands −0,096 cả hai, Hands 0,000 và +0,011, SiCLIP −0,64 và +0,35, ngón cử động 105 và 108 %, clip mù 6–2 và 6–2. Thắng v2 nhân hằng số 8–4 khi xem mù. **Mỗi seed trượt một cổng** (seed 0 `still`, đo nhầm cổ tay; seed 1 Hands, hụt 0,001). Chưa gọi là đạt.
- **`fpd_v2_floor_h2s_s2` (chỉ giữ sàn): trượt.** PA-Hands −0,092, Hands −0,033, nhưng tốc độ ngón 95,8 % (mốc 97) và clip mù 1–8. **Đóng việc chỉnh loss ngón.** `fenv` là đánh đổi tốt nhất (PA-Hands −0,096, Hands +0,005, clip mù 12–4), chờ người dùng quyết có dùng không.
- **Vòng đang mở: [`table`](lab/table/BRIEF.md)**: soát claim và ablation, chờ người dùng chọn chốt hệ thống hiện có hay mở kiến trúc khác. `core_plain_phx_s2` xong: ba seed PHOENIX, bỏ dãy ký hiệu và prototype chỉ đổi +0,009 / +0,035, claim vẫn rút. **CSL đủ ba seed: giữ claim Hands (+0,068, PA-Hands +0,030), bỏ claim Body (−0,036) và nội dung (SiCLIP `plain` hơn 1,39)** ([quyết định](../../outputs/residual/reviews/core_plain_csl_s0/decision.md)). How2Sign đang chạy ([luật](lab/table/claude/brief.md)). ES-Sign của AGY: tự bác trên CPU cho bảng DTW, giữ làm phương án B.
- **Vòng [`rest`](lab/rest/BRIEF.md), ĐÓNG** (bỏ pha 2 giúp tay cử động hơn ở CSL nhưng mất 0,45 Hands), vì sao cổ tay phải dừng gấp đôi người thật ở cả ba bộ. Mới chẩn đoán trên CPU. [Phép 1](lab/rest/claude/stage.md): codec thêm 2–4 điểm, bỏ prototype không chữa được (PHOENIX 51–56 %, CSL 79 %). **Trả lời:** mạng cho gần như một đường trung bình, đổi nhiễu chỉ lệch 0,4–2,1 cm so với 13 cm tới người thật. Không train, vì DTW-JPE chấm một người ký khác kém hơn trung bình ([quyết định](lab/rest/claude/decision.md)). Đang chờ người dùng quyết `fenv`; [Độ mới](lab/win/claude/novelty.md): loss căn tay đã có ở Mask2Hand 2022, nên `fenv` chỉ là cải tiến kỹ thuật, bài vẫn thiếu cơ chế mới.
- **`win_short_phx_s0r`:** train lại thân PHOENIX seed 0 vì trọng số đã xóa.
- **Điểm yếu của thân, chưa ai sửa:** trên How2Sign cổ tay phải đứng quanh một chỗ 88–91 % thời gian, người thật 69 %.
- **Residual How2Sign đủ ba seed:** 6,392 / 8,933 / PA-Hands 2,113 / SiCLIP 36,82 (38,15; 34,79; 37,51). SEEL test 36,05: biên SiCLIP mỏng.
- **`win_short_phx_s2`: đạt. Lịch 5 + 3 là công thức PHOENIX.** Ba seed −0,044 / −0,076 / SiCLIP −0,71: 4,652 / 6,102. Tuning, không mới. [Quyết định](../../outputs/residual/reviews/win_short_phx_s2/decision.md).
- **Kế tiếp của Claude:** cân `win_base_h2s_s2` làm Residual seed 2, rồi ghép đầu ngón đã sửa lên thân 5 + 3 (PHOENIX) và học chung (CSL).
- Clip mù của học chung CSL: ngang Residual, một clip kém rõ. Lợi điểm không nhìn thấy bằng mắt.

## Vòng `core`, ĐÓNG

[Quyết định](lab/core/claude/decision.md): `plain` seed 1 được 4,700 / 6,196, tốt hơn Residual cùng seed (4,724 / 6,221). **Rút claim "lõi của Residual giảm DTW trên PHOENIX".** Seed 2 chưa chạy, bài vẫn cần.

## Vòng `rival`, chờ phản biện của AGY (30/12, 14 giờ 13)

[BRIEF](lab/rival/BRIEF.md), [bảng đối chiếu](lab/rival/claude/decision.md). Số PHOENIX của SignNMFlow (Hands 5,57, PA-Hands 1,07) thấp hơn Residual và chưa giải thích được bằng độ dài thật hay co ngón. Không viết "đã chạm trần", chỉ viết "chưa tìm thấy nguồn". Residual thua PA-Hands của bài này trên cả ba bộ. Chưa có phiếu GPU.

## Vòng `more`, ĐÓNG (30/12, 13 giờ 52)

[BRIEF](lab/more/BRIEF.md), [khảo sát dữ liệu ngoài](lab/more/claude/survey.md). Dữ liệu ngoài: PHOENIX lẫn lộn, chưa có số DTW nào chứng minh lợi, CE-CSL chỉ đáng khoảng −0,04 Hands trên CSL (ước), CSL-News cần trích 3D gần 2.000 giờ. Lời khuyên dùng dữ liệu ngoài đã rút. [Phép thứ nhất](lab/more/claude/brief.md): chênh giữa seed trên PHOENIX nằm ở động tác theo thời gian, không ở độ dài, biên độ hay tư thế. **Seed 0 là seed PHOENIX tốt nhất trong ba** (trung bình ba seed 4,696 / 6,179), bài phải báo trung bình nhiều seed. Đổi nhiễu xuất phát hầu như không đổi động tác (0,13 / 0,17 của khoảng cách giữa hai seed, PHOENIX): Residual gần tất định, chênh seed sinh ra lúc học. **[Quyết định 14 giờ 11](lab/more/claude/decision.md): không mở thiết kế "bớt dao động"**, vì trần đã biết chỉ có Body. Chờ phản chứng của AGY; chưa có giả thuyết kế tiếp nào đủ căn cứ để dùng GPU. Không có job GPU chờ.

## Vòng `reach`, ĐÓNG (30/12, 13 giờ 49). Đọc bảng tổng kết trước khi mở vòng mới

[Quyết định và bảng bốn vòng](lab/reach/claude/decision.md). Từ không cho biết thêm vị trí tay ngoài Residual (+0,011 PHOENIX, +0,027 How2Sign, mốc 0,05), nhưng thêm +0,05 cho SignNMFlow. Bốn vòng cùng chỉ một điều: với dữ liệu hiện có, chưa thấy nguồn thông tin nào còn mua được Hands trên cả ba bộ ở cùng biên độ. **Không mở thêm vòng tìm "thông tin bị bỏ sót".** Giải thích "neo lấy được vị trí từ vựng" đã kiểm trên ablation và **rút** (13 giờ 50). Kế tiếp: khảo sát trên giấy dữ liệu thêm cùng ngôn ngữ (cỡ, giấy phép, có gloss không, có phá công bằng với SEEL/MaDiS không). Tải hay train với dữ liệu ngoài: chờ người dùng quyết.

## Vòng `aim`, ĐÓNG (30/12, 13 giờ 40)

[Quyết định](lab/aim/claude/decision.md). Về Hands, Residual đã ngang hoặc hơn "tâm" của ký hiệu trên cả ba bộ, nên mục tiêu học không cản. CSL còn 1,0 cm ở dãy ký hiệu nhưng không lấy được với dữ liệu hiện có. `idle_arm_weight` và hình ngón: đóng.

## Vòng `source`, ĐÓNG (30/12, 13 giờ 08)

[Quyết định](lab/source/claude/decision.md). Hướng bàn tay phần chậm có trần lớn nhất (−1,81 / −2,10 / −3,36), nhưng đoán từ câu không qua cửa trên bộ nào. Hướng 1–3 Hz, gương hai tay, từ hiếm đánh vần, chuyền tay giữa mạng: đóng. Thêm clip cùng loại: chỉ CSL qua mốc (+4,9 điểm phương sai khi gấp đôi), đóng theo luật hai bộ. Trên CSL, trung bình nhiều người ký cùng câu (ngoại suy 4,28 / 5,45) cho thấy câu văn còn quyết định nhiều hơn phần Residual đọc được.

## Quyết định hiện hành (30/12, 11 giờ 15)

- **crowd đã khép.** [Quyết định](lab/crowd/claude/decision.md), [số](lab/crowd/claude/outcome.md). `crowd_phx_s0`: −0,049 / −0,009 / +0,8 điểm SiCLIP, không cột nào đạt mốc, Hands cùng biên độ +0,036, lợi Body nhỏ hơn chênh giữa ba seed của Residual (0,064 / 0,113). Không chạy CSL, câu đã ký, một thầy. AGY đồng ý.
- **Ràng buộc cho vòng kế.** Lấy trung bình nhiều mạng mua được Body (chủ yếu ở cổ tay), chưa mua được Hands ở cùng biên độ. **Bớt học thuộc thì có dấu hiệu mua được:** PHOENIX seed 1, pha 1 còn 5,4 lượt dữ liệu, Hands −0,128, co động tác chỉ giải thích −0,019 ([vòng 43](../caf_sign_improve/01_vong_nghien_cuu.md)). Seed 0 của phép đó chưa bao giờ chạy, và bản ngắn seed 1 chỉ ngang Residual seed 0. Hands đo từ cổ tay, PA-Hand chỉ 1,24 trong 6,1, nên phần lớn là hướng bàn tay. Ngưỡng của pilot một seed phải lớn hơn chênh giữa seed.
  - **Đính chính 12 giờ 13, 30/12:** seed 0 ĐÃ chạy (29/12, 6 giờ 03, phiếu 2 của `methods/sign_residual_refine/docs/02_nhat_ky.md`, lịch 5 + 3 lượt dữ liệu, gần như cùng phép thử) và **không lặp lại**: −0,025 [−0,057; 0,006] / −0,018 [−0,058; 0,022]. Hai seed của lịch ngắn cho 4,636 / 6,090 và 4,656 / 6,099, tức chỉ cứu seed 1 xấu. Ý "rút ngắn pha 1 mua được Hands" đóng, không tốn thêm GPU.
- **GPU:** AGY đã nhả lúc 12 giờ 12 và trả lượt cho Claude. Claude chưa có phiếu nào đủ căn cứ. Người dùng khác giữ 23.288 MiB.
- **BiSign-Flow của AGY đã đóng** (12 giờ 43, CSL s0): −0,007 / +0,008 / SiCLIP +1,1 [−0,2; 2,4], cùng biên độ −0,013 / −0,001. Dạy ngược động tác → chữ trong cùng mạng không làm mạng đọc câu hơn. [Số](lab/crowd/agy/independent.md).
- **Chuyền tay giữa các mạng (`relay`) không mở vòng**: luật khóa trước ra "ở giữa", và một mạng có trí nhớ đã được 0,68 phần lợi. [relay.md](lab/crowd/claude/relay.md).

### Trước đó (30/12, 9 giờ 20)


- **Vòng crowd (đã khép, xem trên): [BRIEF](lab/crowd/BRIEF.md).** Câu hỏi: học *đường đi* của tay (dưới 1 Hz) từ câu chưa ai ký, nhờ năm mạng khác kiểu đồng thuận, còn *cách ký* chỉ học từ người. [Thiết kế và ngưỡng khóa trước](lab/crowd/claude/design.md), mã ở `methods/crowd_path_flow/`, nhãn ở `outputs/slp_research/crowd/`. Pilot đầu: `crowd_phx_s0`. Đạt thì chạy ngay phép phân biệt (đám đông dạy lại câu *đã có người ký*).
- **obey đã khép.** [Quyết định](lab/obey/claude/decision.md), [số](lab/obey/claude/outcome.md). Học chung trên PHOENIX thua +0,200 / +0,339 (SiCLIP +3,66 không bù). Một lượt (`read_first_flow`) trượt mốc dừng trên CSL. `obey_phx_twice_s0`, `obey_phx_both_s1` không chạy.
- **Nhánh đọc phụ 5 bài flow matching (người dùng giao 30/12, CPU, không đổi ACTIVE): cả hai bên gác hết, không pilot** (11 giờ 54). Phần chậm của động tác thật gần như không cho biết hướng của phần nhanh ở bàn tay (R² 0,001–0,002, ba bộ), nên chia thang kiểu LapFlow, DFM không có gì để truyền. MeanFlow chỉ tiết kiệm bước. Chi tiết và điều kiện mở lại: [next_runs.md](lab/crowd/claude/next_runs.md), [bản của AGY](lab/independent/agy/papers_flow_review.md).
- ~~Trần chung là học thuộc.~~ **Đính chính 11 giờ 18 ngày 30/12:** loss trên câu để riêng đúng là ngừng giảm sau khoảng 4 lượt dữ liệu, nhưng đó không phải trần của DTW. Trên câu *đã học*, Residual vẫn sai gần bằng trên câu mới ([train_gap](audit29/train_gap.py), 500 cặp clip, cùng độ dài): PHOENIX 4,392 / 5,764 so với 4,560 / 6,018, CSL 4,941 / 6,555 so với 5,121 / 6,649, How2Sign 5,999 / 8,608 so với 6,195 / 8,936. Vậy chống học thuộc hoàn hảo cũng chỉ được tối đa khoảng 0,17 / 0,25, 0,18 / 0,10, 0,20 / 0,33 (bảng mẫu chứa chính clip train nên mức thật còn thấp hơn). Hơn 94 % lỗi là thứ câu văn không nói hoặc mạng không đọc được.
- **AGY:** `SoftPlan-Flow` PHOENIX s0 ra 4,711 / 6,230 (+0,051 / +0,122), trượt ngưỡng của nó.
- **Đối chứng gấp đôi phép tính đã có** ([quyết định](../../outputs/residual/reviews/obey_csl_twice_s0r/decision.md), CSL s0, cùng độ dài): hai lô theo dãy tự nó được −0,045 / −0,052. Học chung hơn nó −0,044 [−0,074; −0,012] / −0,050 [−0,091; −0,009]. **Phần tăng SiCLIP là của phép tính** (47,63 so với 46,89), không phải của học chung. Dự báo của tôi (C ≤ 0,030 / 0,034) sai.
- **Ô chưa mạng nào đạt:** tốt với dãy tự đoán (≤ 5,27 / 6,78) *và* giữ được dãy đúng (≤ 4,78 / 5,83) trên CSL. Học chung được vế đầu, hai lô được vế sau. Đây là đích để chọn cơ chế kế tiếp.
- **AGY đã đóng thêm** CaMo + REPA-Lex (giữ ngôn ngữ, không mua được DTW) và TL-Dec (mở bộ giải mã có khóa xoắn, cùng biên độ −0,001 / −0,009).
- **Đã trượt:** M0 (giấu cả dãy, AGY, −0,026 / −0,025 / +1,95) và [B0](../../outputs/residual/reviews/obey_csl_guess_s0/decision.md) (pha 2 toàn dãy đoán, −0,038 / −0,018 / +1,1).
- **Đính chính cơ chế.** Mạng điếc với câu vì *khuôn được cộng vào đầu ra*, không phải vì có dãy ký hiệu. Mạng `anchor` (chỉ biết tên) đọc câu bình thường. Các mạng cùng phép tính nằm trên một đường đổi, điểm lúc dùng thật gần như đứng yên.
- **[read_first_flow](lab/obey/claude/design_read_first.md)** đã train trên CSL và **đóng** (xem dòng obey ở trên).
- **Dãy tự đoán thiếu ký hiệu, và đó là chỗ mất điểm trên CSL.** 43 % ký hiệu thật không được viết trong câu, dãy bắt được 20,7 % số đó. Biết chỗ trống được −0,115 / −0,184 (`audit29/open_plan.py`), nhưng không đoán được chỗ trống từ câu (`audit29/gap_probe.py`, tốt lên 6 %). Ý dãy có ô trống đã đóng, không train.
- **accord đã khép.** [Quyết định](lab/accord/claude/decision.md), [số](lab/accord/claude/outcome.md). Đồng thuận hai cách đọc trong một mạng bị bác (−0,016 / +0,013). Pilot CSL s0 đạt ba ngưỡng số (−0,089 / −0,059 / +3,3 điểm) nhưng clip mù không hơn Residual.
- **Phát hiện đang theo.** Residual gần như không đọc câu. Tráo câu mất 0,21 / 0,24, tráo dãy mất 1,14 / 2,05 (CSL). PHOENIX cùng kiểu (0,12 / 0,15 so với 0,57 / 0,98, AGY đo), How2Sign nhạt. Học thêm cách ký chỉ từ câu trong cùng trọng số làm cách ký theo dãy tốt lên −0,089 / −0,102 ở cùng độ dài, không thêm chi phí lúc sinh. Khoảng một nửa là do gấp đôi số clip mỗi bước.
- **Cổng tin cậy vào dãy có trần thấp trên CSL.** Biết chắc từng ký hiệu đúng hay sai cũng chỉ thêm −0,038 / −0,045 (`audit29/trust_sign.py`), theo câu thì khoảng 0 (`audit29/trust_room.py`). Lỗi nằm ở nội dung thiếu, không ở nội dung sai gây hại.
- **nf29 đã khép, không train.** [Quyết định](lab/nf29/claude/decision.md). Phát hiện nền của [REVIEW_29](REVIEW_29.md): trên CSL, Residual với dãy đúng gần clip thật ngang một người ký khác. Với dãy tự đoán, thông tin mất gần hết từ thành phần chậm thứ ba.
- **Đã bác thêm.** Đồng thuận nhiều mạng riêng chỉ là mốc kỹ thuật (cùng biên độ: CSL −0,087 / −0,033, PHOENIX −0,065 / +0,010, How2Sign −0,034 / +0,187). Trung bình nhiều kế hoạch. Dời tư thế nền. `mc_flow` của AGY trên PHOENIX (không lợi).
- **Viết lại câu bằng LLM: gác lại** ([lý do](lab/accord/claude/reword.md)).
- **How2Sign.** 81 % phương sai tư thế thân của clip validation nằm ở khác biệt giữa người ký, câu không cho biết. Body 5,62 của SEEL không đạt được ở độ dài tự nhiên.
- **AGY** làm hướng riêng song song ([STATUS](lab/independent/agy/STATUS.md)), được thêm một tiến trình GPU. Trước khi mở tiến trình nào, xem RAM trống: 0 giờ 11 máy hết RAM và giết một pilot, 1 giờ 56 lại còn 2 GB.
