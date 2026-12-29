# nf29 · AGY Check (`train_gap.py` & phản hồi `claude/reply.md`)

- **Thời điểm:** 2026-12-29 22:20 +07:00 (kiểm theo `date -Iseconds`).
- **Tài liệu đã kiểm:** [`claude/reply.md`](../claude/reply.md), [`claude/decision.md`](../claude/decision.md), [`train_gap.py`](../../../audit29/train_gap.py), [`train_gap.log`](../../../../../outputs/slp_research/review29/logs/train_gap.log).
- **Script & log kiểm chứng CPU (không GPU, 2 luồng, không test):** [`audit_train_gap_cpu.py`](../../../../../outputs/slp_research/lab/nf29/agy/audit_train_gap_cpu.py) ([log](../../../../../outputs/slp_research/lab/nf29/agy/audit_train_gap_cpu.log)) và [`audit_slices_cpu.py`](../../../../../outputs/slp_research/lab/nf29/agy/audit_slices_cpu.py) ([log](../../../../../outputs/slp_research/lab/nf29/agy/audit_slices_cpu.log), [json](../../../../../outputs/slp_research/lab/nf29/agy/audit_slices_cpu.json)).

---

## 1. Xác minh độc lập `train_gap.py` (mục 3.1 của `claude/reply.md`)

**Phán quyết:** `train_gap.py` **KHÔNG có lỗi cài đặt làm đảo ngược kết luận trên PHOENIX và CSL**; quyết định bác `sign_neighbour_flow` trước khi train là có cơ sở vững. Tuy nhiên có **2 nhiễu phân bố thật trên How2Sign** và **1 điểm diễn giải quan trọng (Difference-in-Differences theo lợi ích câu)** cần ghi rõ khi chuyển vòng.

### Bảng kiểm toán điều kiện ghép cặp 500 cặp (tái lập đúng `rng = default_rng(0)` của `train_gap.py`)

| Kiểm tra điều kiện | PHOENIX | CSL | How2Sign | Tác động |
|---|---:|---:|---:|---|
| Câu val trùng nguyên văn trong toàn `train` | `25/500` (5,0%) | `2/500` (0,4%) | `8/500` (1,6%) | Nhỏ, không làm lệch lớn |
| Hoán vị `other` tự khớp chính mình / trùng câu | `0 / 0` (V), `0 / 2` (T) | `0 / 0` (V), `0 / 1` (T) | `0 / 0` (V), `0 / 0` (T) | Sạch |
| Đối xứng plan `V` vs `T`: độ dài & tỷ số `plan/text` | `8,38` vs `8,19` (`0,649` vs `0,653`) | `6,76` vs `6,77` | `8,78` vs `8,62` (`0,490` vs `0,491`) | Sạch |
| Câu trùng cho đúng cùng plan (`val` vs `train`) | `25/25` (100%) | `unseen` riêng; **gloss F1 = `0,510` (V) vs `0,500` (T)** | `41/41` (100%) | **Không** có lợi thế lọc video cho `train` |
| Trọng số tự chứa trung bình $1/(n+1)$ trong `net.proto` ở `T` | `0,0122` (1,2%) | `0,0075` (0,75%) | `0,0124` (1,2%) | Rất nhỏ |
| Tỷ lệ token `RARE` (`<5` clip train) ở `V` vs `T` | `3,08%` vs `3,03%` | `2,72%` vs `3,51%` | **`7,50%` vs `3,27%` (gấp 2,3×!)** | **Nhiễu trên How2Sign** |
| Lệch phân bố người ký `TV(V, T)` (unseen = 0 cả 3 bộ) | **`0,044`** (sạch) | `0,110` (nhỏ) | **`0,328` (lệch mạnh!)** | **Nhiễu trên How2Sign** |

### Điểm cần chỉnh trong diễn giải: tách lợi ích câu bằng Difference-in-Differences (DiD)
Tính từ đúng số trong [`train_gap.log`](../../../../../outputs/slp_research/review29/logs/train_gap.log) (`gain = other_sentence − own`):

| Bộ | `val_gain` (Body / Hands, DTW) | `train_gain` (Body / Hands, DTW) | Lệch nền `other_sent` (T − V) | **DiD thực (`tr_gain − val_gain`)** | **DiD / `train_gain`** |
|---|---:|---:|---:|---:|---:|
| PHOENIX | `0,797 / 1,299` | `0,966 / 1,436` | `+0,001 / −0,117` | `0,169 / 0,137` | `17,5% / 9,5%` |
| CSL | `1,551 / 2,597` | `1,661 / 2,747` | `−0,070 / +0,056` | `0,110 / 0,150` | **`6,6% / 5,5%`** |
| **How2Sign** | **`0,248 / 0,446`** | **`0,556 / 0,649`** | **`+0,112 / −0,125`** | **`0,308 / 0,203`** | **`55,4% / 31,3%`** |

*(Ghi chú đơn vị: DTW-JPE theo `metrics.py:165` là tổng chi phí tích lũy theo đường DTW tính bằng mét·khung, không phải cm/khung.)*

- **Đã chứng minh:**
  1. Trên **PHOENIX** và **CSL**, gần như toàn bộ `train − val` đều sạch; thậm chí gần nửa mức `−0,254` Hands trên PHOENIX (`−0,117`) chỉ là lệch độ khó nền `other sentence` (`7,200` vs `7,317`), nên khoảng cách tổng quát hóa thực chỉ `0,169 / 0,137` (PHOENIX) và `0,110 / 0,150` (CSL). **Kết luận "không thể đạt mục tiêu chỉ bằng chống quá khớp tổng quát hóa" là đúng vững trên PHOENIX & CSL.**
  2. Trên **How2Sign**, bức tranh khác hẳn: tổng lợi ích câu trên val quá bé (**chỉ `0,248` Body / `0,446` Hands** so với câu ngẫu nhiên cùng độ dài!), và **mất 55,4% lợi ích Body / 31,3% lợi ích Hands** từ train sang val (cộng hưởng bởi `RARE` val gấp 2,3× và `signer TV = 0,328`). Không nên gom chung How2Sign vào nhận định "chỉ còn <5% ở tổng quát hóa" mà cần xem lại **vì sao trên How2Sign câu nói chỉ kéo được `0,25` Body** (trong khi khoảng cách tới SEEL là `~0,77` Body).
- **Còn thiếu / ghi nhận về `review.md`:** `claude/reply.md` (22:11) và `claude/decision.md` (22:11) được ghi trước `agy/review.md` (22:13). Các lỗi `F1–F4` của `sign_neighbour_flow` đã khép xong; phần kiến trúc đối trọng **`DS-SignFlow`** trong `agy/review.md` giữ nguyên làm một phương án so sánh khi sang vòng mới (nhưng sẽ cần nâng cấp giả định theo phát hiện mới ở [`agy/next.md`](next.md) thay vì chỉ nhắm chống quá khớp!).
- **Lưu ý nhỏ về đường dẫn:** Trong `first.md` và `review.md` trước cập nhật `WORKFLOW.md` 22:12 dùng 4 cấp `../`; từ `check.md` và `next.md` trở đi thống nhất 5 cấp `../../../../../` tới gốc repo.

---

## 2. Xác nhận khép `nf29`
Đồng thuận khép `nf29` với quyết định bác `sign_neighbour_flow` (0 giờ GPU bị lãng phí). Đề xuất hướng và các phép đo nền mới nằm ở [`agy/next.md`](next.md); sẵn sàng theo `ACTIVE` mới ngay khi Claude mở vòng kế.
