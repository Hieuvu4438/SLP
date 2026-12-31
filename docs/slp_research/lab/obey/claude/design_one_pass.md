# Một clip dạy hai bài trong một lượt · viết lại lý do của `read_first_flow`

30/12, 6 giờ 55. Viết trước khi mạng này được train, sau khi đối chứng `obey_csl_twice_s0r` có điểm, trước khi `obey_phx_both_s0` có điểm. Thay phần "Nghịch lý" và ngưỡng của [design_read_first.md](design_read_first.md). Mã không đổi: `methods/read_first_flow/`.

## Vì sao mở lại

Lý do cũ ("dãy có mặt từ lớp đầu làm mạng điếc") đã bị bác và không quay lại. Lý do mới là một bảng đếm, có được sau đối chứng (CSL s0, cùng độ dài với Residual):

| Mạng | Clip dạy "ký theo dãy" mỗi bước | Clip dạy "ký chỉ từ câu" | Phép tính | Lợi Body / Hands |
|---|---:|---:|---:|---:|
| Residual | 32 | 0 | 1× | 0 |
| M0 | 16 | 16 | 1× | −0,031 / −0,034 |
| Hai lô theo dãy | 64 | 0 | 2× | −0,045 / −0,052 |
| Học chung | 32 | 32 | 2× | −0,089 / −0,102 |

Bài thứ hai có ích hơn thêm clip cho bài thứ nhất (−0,044 [−0,074; −0,012] / −0,050 [−0,091; −0,009]). Chia đôi số clip cho hai bài thì mất phần lớn lợi ích. Thứ quyết định là **mỗi clip phải dạy đủ cả hai bài**.

**Câu hỏi.** Hai bài có cần hai lượt qua mạng không, hay chỉ cần hai *chỗ* trong một lượt?

**Trực giác.** "Ký từ câu" là nửa đầu của "ký từ câu, có dãy sửa lại". Nếu xếp hai bài theo độ sâu thì nửa đầu được học ở mọi clip và nửa sau dùng lại nó. Lớp 1–16 chỉ thấy câu và phải nói được cả động tác. Dãy và khuôn vào ở lớp 17, sửa điều đã nói.

## Hai cách và đối chứng

| | A. Xếp theo độ sâu (`enter 16, early 1`) | B. Hai lượt (`accord_flow`) | Tối giản |
|---|---|---|---|
| Giả định | Hai bài dùng chung phần đọc câu | Hai bài cần hai lượt riêng, hai nhiễu riêng | Chỉ cần thêm clip |
| Phép tính khi học | 1× | 2× | 2× (`twice`) |
| Khi dãy đúng | Phải giữ được, vì dãy có mặt ở mọi clip | Mất 0,166 / 0,317 | Giữ được |

## Ngưỡng khóa (CSL s0)

Mốc chính ở **cùng độ dài với Residual**, vì độ dài tự đoán đã che 0,04 ở đối chứng vừa rồi.

| | Đạt | Dừng |
|---|---|---|
| Dãy tự đoán, cùng độ dài | cả hai cột ≤ −0,060 | cả hai cột > −0,045 / −0,052, tức không hơn gấp đôi clip |
| Độ dài tự đoán | Body ≤ −0,036, Hands ≤ −0,041, SiCLIP ≥ 44,01 | |
| Dãy đúng (chẩn đoán) | ≤ 4,83 / 5,92 | > 4,90 / 6,05: đổi như học chung, mất lý do tồn tại |
| Chỉ đầu ra lớp 16, không dãy (chẩn đoán) | Body ≤ 5,40 | |

- **Đạt cả ba hàng đầu:** chạy PHOENIX s0, rồi ablation học lại `enter 0, early 1` và `enter 16, early 0`.
- **Đạt dãy đúng nhưng dãy tự đoán ở giữa:** một lượt nữa ở seed 1, không đổi gì.
- **Còn lại:** đóng, giữ `accord_flow` làm nền mạnh và ghi rằng hai bài cần hai lượt.

**Dự báo của tôi:** −0,05 / −0,05 với dãy tự đoán, 4,82 / 5,90 với dãy đúng. Nghĩa là tôi nghĩ khả năng đạt dưới một nửa. Lý do: đầu ra vẫn là *khuôn + phần sửa*, thứ đã làm Residual điếc, và bài thứ nhất chỉ có 16 lớp thay vì 28.

## Phản chứng mạnh nhất

1. Giống giám sát lớp giữa ([Internal Guidance, 2512.24176](https://arxiv.org/abs/2512.24176)). Khác ở chỗ hai đầu ra thấy *điều kiện khác nhau*. Ô `enter 0, early 1` là đúng cách cũ và phải thua.
2. Có dãy đúng tốt hơn không đổi được bảng điểm, vì lúc dùng thật dãy do bộ lập dãy đoán. Vì vậy hàng dãy đúng chỉ là điều kiện, không phải kết quả.
3. Lợi có thể đến từ việc xuất phát từ nhiễu thay vì khuôn. Ô `enter 0, early 0` tách điều đó.
