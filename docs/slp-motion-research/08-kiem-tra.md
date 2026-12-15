# 8 · Kiểm tra dữ liệu và phản ví dụ có thể chạy lại

[Đọc từ đầu](README.md) · [Phép đo](03-do-luong.md) · [Đề xuất chính](05-de-xuat-chinh.md)

Có ba loại kết quả ở đây. Hai mục đầu là thống kê trực tiếp trên tệp **công khai của tác giả bên ngoài**. Mục 8.4 là ví dụ toán học được tính lại. [Phụ lục thuật toán](11-kiem-tra-thuat-toan.md) kiểm tra riêng một đầu ra xác suất đề xuất. Tất cả dùng dữ liệu mô tả hoặc đầu vào nhân tạo. Không chạy mô hình SLP, không sử dụng thí nghiệm, dữ liệu hay phương pháp từ repo làm bằng chứng.

## 8.1 Quy tắc “hai tay phải giống nhau” hỏng ở đâu?

**Nguồn và ghi công.** Sevcikova Sehyr, Caselli, Cohen-Goldberg và Emmorey (2021), [ASL-LEX 2.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685/), [trang phân phối và điều kiện](https://asl-lex.org/download.html), [OSF](https://osf.io/zpha4/). Phân tích lại các cột thuộc tính, không dùng video. Kiểm tra SHA-256 khớp metadata OSF của [signdata.csv](https://osf.io/download/9nygd/), [khóa cột](https://osf.io/download/ygq4v/) và [mô tả quy tắc mã hóa](https://osf.io/download/kchs8/). Phần 2.1 của tài liệu mã hóa xếp nhiều biến đổi hình học và cả luân phiên vào lớp đối xứng. [Napoli và Wu](https://www.benjamins.com/catalog/sll.6.2.03nap) cũng phân tích nhiều phép đối xứng trong ASL. Do đó không đồng nhất đối xứng với hai tay soi gương trong từng khung.

**Cách đếm.** Có 2.723 dòng, 2.719 EntryID phân biệt. Để tránh coi tay được giữ từ hình vị trước là thuộc tính của hình vị sau, chỉ giữ dòng có đúng một hình vị, rồi phân tích các dòng hai tay. Đơn vị là dòng từ vựng, không phải tần suất trong hội thoại. Bảng là kết quả tính lại, không sao chép bảng công bố.

| Loại mục theo SignType.2.0 | Tất cả | Một hình vị |
|---|---:|---:|
| Một tay | 1.067 | 901 |
| Đối xứng hoặc luân phiên | 939 | 883 |
| Bất đối xứng, hình tay khác nhau | 476 | 446 |
| Bất đối xứng, hình tay giống nhau | 162 | 159 |
| Ngoại lệ điều kiện ưu thế | 63 | 56 |
| Ngoại lệ điều kiện đối xứng | 16 | 16 |
| Tổng hai tay | 1.656 | 1.560 |

**Hai kiểm tra không hiển nhiên.**

1. Gom 1.560 dòng theo bộ ba vị trí chính, đường chuyển động và cờ tiếp xúc cho 53 nhóm. Trong 91.272 cặp dòng khác nhau, không có thứ tự và nằm trong cùng nhóm, **29.651 cặp (32,49%) khác loại SignType**. Nếu bỏ mọi LemmaID lặp trong tập con này, còn 26.741 / 84.486 (31,65%). Đây là tỷ lệ theo cặp, vì vậy nhóm lớn có trọng số lớn. Biết vị trí, đường đi và có tiếp xúc vẫn chưa đủ ấn định quan hệ hai tay. Cờ tiếp xúc trong từ điển có thể chỉ tiếp xúc với vùng trên cơ thể hoặc tay đối diện tùy loại. Không dùng làm nhãn chạm giữa hai tay theo khung.
2. So sánh chuỗi nhãn hình tay thuận và không thuận, giữ nguyên chữ hoa, chữ thường và nhãn ngoại lệ. Có **1.025** cặp nhãn trùng chính xác. Nếu hoán vị ngẫu nhiên cột tay không thuận trong mỗi nhóm, cho phép phần tử giữ nguyên chỗ, kỳ vọng số trùng là **101,614**. Tính giải tích bằng $\sum_g\sum_h n^D_{gh} n^N_{gh}/n_g$. Phép này giữ tần suất nhãn của từng tay. Nó minh họa vì sao ghép đúng quan trọng ở mức ký hiệu từ điển.

**Phản biện quan trọng.** Hai cột không dùng hoàn toàn cùng quy ước mã hóa. Một phần sự phụ thuộc đến từ cách định nghĩa, gán nhãn và chọn từ. Trùng chuỗi không phải phép đo đối xứng thực, kiểm tra 2 không phải một kiểm định giả thuyết trên người ký. Không có phân bố có điều kiện theo text và lịch sử, không có lỗi mô hình, cũng không có mốc thời gian. Các đếm này chỉ ủng hộ việc thử **nhiều** kiểu phối hợp, bao gồm ngoại lệ. Chúng không ước lượng lợi ích còn dư trên một LM đã biết văn bản.

## 8.2 Có bao nhiêu phép thử phân biệt độc lập trong ASL-MTP?

**Nguồn.** [Karabüklü và cộng sự, v4, §3 và phụ lục A](https://arxiv.org/abs/2604.27232v4), [CSV của nhóm tác giả](https://github.com/serpilkarabuklu/SL-Models-Analysis/blob/55054020dfe61263360cab703d59282406031817/data/asl-mtp.csv) và [hướng dẫn](https://github.com/serpilkarabuklu/SL-Models-Analysis/blob/55054020dfe61263360cab703d59282406031817/data/asl-mtp-readme.md). Đối chiếu bằng hai bộ đọc CSV, khớp cả 5 trường ở mọi dòng. Xác minh blob Git bằng SHA-1 của tiền tố định dạng Git và 2.022.520 byte gốc. Blob là **ee61d9fbe57b6d53d544ad07ead4455fe56af0e8**. Không tải hay phân phối lại video ASLLRP.

| Nhóm câu | Dòng gốc | Dòng lặp hoàn toàn vượt bản thứ nhất | Hai câu y hệt |
|---|---:|---:|---:|
| Classifiers | 150 | 0 | 0 |
| Conditional | 205 | 8 | 0 |
| Fingerspelling | 170 | 0 | 0 |
| Negation / đảo chiều | 104 / 104 | 1 / 0 | 0 / 0 |
| Numbers | 119 | 0 | 0 |
| Wh-question | 123 | 3 | 0 |
| Yes/no / đảo chiều | 150 / 150 | 0 / 1 | 0 / 1 |
| Tổng | 1.275 | 13 | 1 |

- Bản gốc có 1.262 dòng phân biệt, 957 khóa (file, video_id) và 951 câu khớp nguyên văn phân biệt. **Không đồng nhất 957 khóa với 957 video.** Một liên kết có thể trả nhiều bản quay. Phải tra đúng phát ngôn trước khi so với video.
- Khi bỏ dòng lặp hoàn toàn và cặp có hai phía giống sau NFKC, casefold và chuẩn hóa khoảng trắng, còn 1.261 dòng. Nếu tiếp tục bỏ dấu câu, 5 cặp nữa không thể phân biệt từ chuỗi đã chuẩn hóa. Không xóa dấu câu mặc định. Kiểm tra sau tokenizer thực tế, đặc biệt ở nghi vấn.
- Để tránh tái dùng cùng câu qua hai tập, nối các dòng trùng khóa nguồn hoặc có chung bất kỳ câu nào sau chuẩn hóa, không phân biệt vai khớp/sai. Lấy thành phần liên thông được **908 nhóm** cả trước và sau lọc. Đây là một quy tắc gộp thận trọng, không chứng minh 908 quan sát độc lập. Nếu có ID người ký hoặc buổi quay tin cậy, cần mô hình hóa thêm những cụm ấy.

**Cách dùng đúng.** Bản gốc đo ASL→Anh. Một clip cùng hai câu đối lập không cung cấp hai clip đúng cho chiều sinh. Không gán clip gốc cho câu bị sửa. Nếu sinh cả hai câu, nhờ người ký duyệt câu sửa có nghĩa độc lập, có cách thể hiện phân biệt được trong ASL và không cần thêm ngữ cảnh. Chấm từng đầu ra theo nghĩa cần truyền. Tên báo cáo là thử nghiệm **chuyển giao từ prompt ASL-MTP**, không gọi đây là điểm benchmark gốc. Giữ bản đầy đủ để đối chiếu công trình nguồn. Khóa quy tắc loại trừ riêng cho phép thử mới trước khi xem hệ nào thắng.

## 8.3 Mã tính lại hai bảng

Python chuẩn. Lưu bản CSV gốc đúng hai tên như trong code, không mở rồi lưu lại bằng Excel. Mã dưới đây đã được chạy với hai tệp có hash đã ghi. Việc dùng latin-1 chỉ nhằm đọc không mất byte, các cột dùng trong phân tích thuộc tính chính đều được kiểm tra là ASCII.

```python
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize
import csv
import re

def load_csv(path, checksum, encoding):
    assert sha256(Path(path).read_bytes()).hexdigest() == checksum
    with open(path, encoding=encoding, newline="") as f:
        return list(csv.reader(f))

def lexical(rows):
    typ, dom, other = "SignType", "Handshape", "NonDominantHandshape"
    keys = ("MajorLocation", "Movement", "Contact")
    def value(row, key):
        s = row[key + ".2.0"]
        assert s.isascii()
        return s
    r = [x for x in rows if value(x,"NumberOfMorphemes") == "1"
         and value(x,typ) != "OneHanded"]
    groups = defaultdict(list)
    for x in r:
        groups[tuple(value(x,k) for k in keys)].append(x)
    observed, expected, pairs, different = 0, 0., 0, 0
    for g in groups.values():
        n = len(g)
        a = Counter(value(x,dom) for x in g)
        b = Counter(value(x,other) for x in g)
        observed += sum(value(x,dom) == value(x,other) for x in g)
        expected += sum(a[k]*b[k] for k in a) / n
        sizes = Counter(value(x,typ) for x in g)
        pairs += n*(n-1)//2
        different += n*(n-1)//2 - sum(v*(v-1)//2 for v in sizes.values())
    print(len(r), len(groups), observed, round(expected,3), different, pairs)
    return r

L = load_csv("signdata.csv",
    "080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3",
    "latin-1")
lexicon = [dict(zip(L[0], x)) for x in L[1:]]
assert len(lexicon) == 2723
print(Counter(x["SignType.2.0"] for x in lexicon))
main = lexical(lexicon)
print(Counter(x["SignType.2.0"] for x in main))
counts = Counter(x["LemmaID"] for x in main)
lexical([x for x in main if counts[x["LemmaID"]] == 1])

def norm(x):
    return " ".join(normalize("NFKC",x).casefold().split())

def drop_punct(x):
    return " ".join(re.sub(r"[^\w\s]", " ", norm(x)).split())

def count_groups(rows):
    parent = list(range(len(rows)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, (f,v,_,t,u) in enumerate(rows):
        for k in ((f,v), norm(t), norm(u)):
            j = seen.setdefault(k,i)
            parent[root(i)] = root(j)
    return len({root(i) for i in range(len(rows))})

M = load_csv("asl-mtp.csv",
    "d9718c89f71754d83c03f8cc6bccb0d040e7527e08b1480c30314c985c1557f1",
    "utf-8-sig")
assert M[0][1:3] == ["video_id","phenomenon"]
raw = list(map(tuple, M[1:]))
unique = list(dict.fromkeys(raw))
for r in (raw, [x for x in unique if norm(x[3]) != norm(x[4])]):
    print(len(r), len(set(r)), len({x[:2] for x in r}), count_groups(r),
          sum(x[3] == x[4] for x in r),
          sum(drop_punct(x[3]) == drop_punct(x[4]) for x in r))
print(Counter(x[2] for x in raw))
```

## 8.4 Bốn phản ví dụ cho bộ chấm

Các phép dưới đây kiểm tra tính chất công thức được phân tích ở [phần 3](03-do-luong.md). Mã viết lại tối thiểu, không import triển khai của tác giả.

| Đầu vào giả lập | Kết quả đã kiểm tra | Cách dùng |
|---|---|---|
| ID 1,2,3,4,5 so với thứ tự ngược | Trùng unigram có phạt độ dài bằng 100, không có 4-gram chung. | Bắt lỗi gán tên điểm, bổ sung metric có thứ tự. |
| Hai kênh thật cùng có một đỉnh ở khung 2. Đầu ra dời đỉnh kênh hai sang khung 4. | DTW từng kênh bằng 0, DTW chung với chi phí trung bình hai sai số tuyệt đối bằng 1. | Bắt lỗi phối hợp bị che bởi hai đường căn độc lập. |
| Lỗi khung cố định 0,01, lặp 10 rồi 20 khung | Tổng DTW 0,10 rồi 0,20, lỗi khung không đổi. | Kiểm tra tác động độ dài và đơn vị. |
| Ma trận tương đồng 3 × 3 bất đối xứng, đối tượng đúng trên đường chéo | R@1 theo hàng 2/3, theo cột 1/3. | Không đổi tên hướng truy vấn mà giữ nguyên tensor. |

Các chuỗi 1D minh họa phép cộng và căn thời gian sau bước xử lý tọa độ. Chúng không đại diện cho độ lớn lỗi thật của hệ SLP.

```python
from collections import Counter
from math import exp, inf, isclose

def overlap(a,b):
    return 100 * min(1,exp(1-len(b)/len(a))) * sum((Counter(a)&Counter(b)).values())/len(a)

def dtw(a,b):
    d = [[inf]*(len(b)+1) for _ in range(len(a)+1)]
    d[0][0] = 0
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            cost = sum(abs(u-v) for u,v in zip(x,y))/len(x)
            d[i][j] = cost + min(d[i-1][j],d[i][j-1],d[i-1][j-1])
    return d[-1][-1]

x = (1,2,3,4,5)
assert overlap(x,x[::-1]) == 100
def grams(a):
    return {a[i:i+4] for i in range(len(a)-3)}
assert not grams(x).intersection(grams(x[::-1]))
a, b = [0,1,0,0,0], [0,0,0,1,0]
assert dtw(list(zip(a)),list(zip(b))) == 0
assert dtw(list(zip(a,a)),list(zip(a,b))) == 1
for n in (10,20):
    assert isclose(dtw([(0,)]*n,[(.01,)]*n),n*.01)
s = [[.9,.8,.75],[.5,.65,.2],[.0,.6,.55]]
def hits(matrix):
    return sum(i == row.index(max(row)) for i,row in enumerate(matrix))
assert (hits(s),hits(zip(*s))) == (2,1)
print("OK")
```
