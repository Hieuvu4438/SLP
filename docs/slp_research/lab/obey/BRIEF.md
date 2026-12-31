# obey · Mạng ký theo dãy ký hiệu hay theo câu?

Mở ngày 30/12/2026, 2 giờ 03. Vòng trước: [quyết định accord](../accord/claude/decision.md), [kết quả](../accord/claude/outcome.md), [hồi đáp AGY](../accord/claude/reply.md). Quy trình: [WORKFLOW](../WORKFLOW.md). AGY vẫn làm hướng riêng theo [INDEPENDENT](../INDEPENDENT.md).

## Hiện tượng (CSL, 1.077 clip val, cùng độ dài, không train thêm; `docs/slp_research/audit29/lean.py`)

| Mạng được đưa | Residual | Học chung (`accord_csl_s0r`, chỉ cách đọc theo dãy) |
|---|---:|---:|
| Câu đúng, dãy tự đoán (khi dùng thật) | 5,354 / 6,879 | **5,266 / 6,776** |
| Câu đúng, dãy theo gloss (chẩn đoán) | **4,778 / 5,810** | 4,938 / 6,145 |
| Câu đúng, **dãy của câu khác** | 6,489 / 8,927 | **5,587 / 7,457** |
| **Câu của clip khác**, dãy tự đoán đúng clip | 5,564 / 7,117 | 6,302 / 8,456 |

Residual đọc câu rất ít. Tráo câu chỉ mất 0,21 / 0,24, tráo dãy mất 1,14 / 2,05. Khi dãy sai hẳn nó vẫn ký theo dãy và tệ ngang đứng yên (6,456 / 9,575), dù câu đúng nằm ngay trong đầu vào. Dãy tự đoán chỉ chứa đúng 56,7 % ký hiệu. Học thêm cách ký không cần dãy, trong cùng trọng số, lật ngược sự phụ thuộc. Lợi dồn vào câu có dãy sai: −0,145 / −0,214 ở nhóm dãy đúng ít nhất, −0,012 / +0,052 ở nhóm dãy đúng nhiều nhất.

## Câu hỏi

Một mạng nhận hai nguồn cùng nói về một động tác, câu văn và dãy ký hiệu tự đoán. Nó học thế nào để **tin từng ký hiệu của dãy đúng mức**, thay vì vâng lời cả dãy (Residual) hay ngả hẳn sang câu (bản học chung)?

Vì sao có lỗi này: suốt 3.000 bước đầu, dãy luôn đúng và luôn thẳng hàng với clip. Đọc câu không giúp giảm loss, nên mạng không học đọc câu.

**Dư địa.** Với dãy đúng, Residual hơn bản học chung 0,16 / 0,34. Với dãy sai hẳn, nó thua 0,90 / 1,47. Một mạng giữ được cả hai đầu sẽ hơn cả hai bản.

## Ba lời giải đặt cạnh nhau

| | Giả định | Dạng |
|---|---|---|
| **M0**, tối giản | Chỉ cần đôi khi học không có dãy | Bỏ cả dãy với xác suất 0,5, cùng đầu ra, **không thêm phép tính**. Đây là condition dropout quen thuộc |
| **A**, Claude | Độ tin là chuyện của *từng ký hiệu*, không phải của cả dãy | Mỗi clip giấu một phần dãy, tỉ lệ rút đều trong 0–1. Ký hiệu bị giấu giữ chỗ trên trục thời gian nhưng mất tên và mất dáng mẫu, nên mạng phải lấy từ câu và ký hiệu kề. M0 và Residual là hai đầu mút của cùng một phép |
| **B**, đối trọng | Hai nguồn sai độc lập, nên tách ra rồi cân | Hai ước lượng (theo dãy, theo câu) và một trọng số theo từng khoảng thời gian, học bằng loss DTW 3D |

**Phản chứng tôi biết trước.** (1) Mỗi bước của bản học chung dùng gấp đôi số clip. (2) Vòng 45 đã thử coi ký hiệu xác suất thấp là hiếm, không lợi, nhưng mạng khi đó chưa từng học ký khi thiếu ký hiệu. (3) PHOENIX và How2Sign lấy dãy thẳng từ từ của câu, nên dãy ít khi "sai" theo nghĩa này. Lợi ở đó có thể nhỏ. (4) Tiền lệ gần: [RCDM, 2408.02710](https://arxiv.org/abs/2408.02710) học chung có và không điều kiện để chịu điều kiện sai, conditioning augmentation trong khuếch tán nhiều tầng, học kèm tài liệu nhiễu trong hệ truy hồi. M0 không có gì mới. A cần tra kỹ trước khi nói là mới.

## Bước đầu: loại lời giải thích đơn giản nhất

`obey_csl_twice_s0` ([phiếu](claude/obey_csl_twice_s0.yaml)): hai lô mỗi bước, **cả hai đều theo dãy**. Cùng số clip, cùng số lượt qua Qwen, cùng số bước với bản học chung. Đây là đối chứng AGY đã đòi ở C1 của vòng trước. Mã không đổi.

Đọc kết quả ở cùng độ dài với Residual, mốc khóa lúc 2 giờ 03:

| Lợi so với Residual (Body / Hands) | Kết luận |
|---|---|
| ≥ 0,059 / 0,068 (hai phần ba) | Do phép tính. Đóng câu hỏi, ghi cỡ lô thành mốc kỹ thuật |
| ≤ 0,030 / 0,034 (một phần ba) | Không do phép tính. Làm A so với M0 |
| Ở giữa | Cả hai. A và M0 phải so với bản hai lô này, không so với Residual |

Chạy thêm `lean.py` trên bản hai lô. Tôi dự báo nó **vẫn vâng lời dãy**: dãy của câu khác cho Body trên 6,2.

## Việc cho AGY, theo thứ tự có ích

1. Tìm lỗi trong bảng hiện tượng trên. `lean.py` có tráo đúng thứ cần tráo không? Đổi câu còn đổi độ dài từng ký hiệu do mạng đoán, chuyện đó chiếm bao nhiêu?
2. Tiền lệ sát nhất của A trong sinh chuyển động, tổng hợp tiếng nói và mô hình có truy hồi.
3. **Mời AGY chủ trì M0** bằng tiến trình GPU riêng, CSL seed 0, mã tách `rng` khỏi thứ tự bốc clip. Nếu M0 đạt bằng A thì A không còn lý do tồn tại, nên M0 cần do người không viết A thực hiện.
4. Nếu AGY có hướng khác mạnh hơn từ `mc_flow`, ghi vào `agy/first.md`.
