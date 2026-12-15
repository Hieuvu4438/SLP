# 11 · Thử các mệnh đề của đề xuất trên phân bố nhỏ

[Đề xuất và ký hiệu](05-de-xuat-chinh.md) · [Kiểm tra từ vựng và chỉ số](08-kiem-tra.md) · [Đọc từ đầu](README.md)

Các con số dưới đây được tính từ **phân bố dựng sẵn** và mô phỏng CPU. Mục đích là phát hiện sai toán, hỏng khi cài đặt và cách diễn giải quá mạnh **trước** khi chi GPU cho SLP. Không xem bất kỳ dòng nào như accuracy, BLEU hoặc kết quả trên ký hiệu thật.

## 11.1 Ba phản ví dụ quyết định cách thiết kế phép đo

**A. Đoán từng mã tốt nhất có thể cho bộ mã ít phù hợp.** Cho thân chỉ có một mã. Phân bố thật của tay trái × phải là

| | Phải 0 | Phải 1 | Tổng |
|---|---:|---:|---:|
| Trái 0 | 0,12 | 0,44 | 0,56 |
| Trái 1 | 0,40 | 0,04 | 0,44 |
| Tổng | 0,52 | 0,48 | 1 |

Lấy hai cực đại riêng sẽ chọn (0,0), có xác suất thật 0,12. Lấy cực đại chung chọn (0,1), xác suất thật 0,44. Nhưng kỳ vọng số tay sai **tăng** từ 0,92 lên 0,96. Đây là lý do không hứa cải thiện mọi JPE từ tối ưu khớp đồng thời. Phải đo hiểu đúng ý và mức hại theo từng kênh. Ví dụ dùng phân bố thật làm đích kiểm thử, không giả định mô hình có sẵn nó.

**B. Chỉ có tương tác ba chiều.** Với ba mã nhị phân, gán xác suất 0,225 cho mỗi bộ có tổng lẻ, 0,025 cho mỗi bộ có tổng chẵn. Mọi phân bố từng cặp đều bằng $1/4$. Với thân 0, hai tay thiên về khác nhãn, còn thân 1 thì thiên về cùng nhãn. Chênh lệch hai log odds ratio bằng $-4\ln 9=-8{,}788898$. Phân bố thật tiết kiệm 0,531004 bit/bộ so với tích biên. Một mô hình chỉ có thế năng từng cặp không thể biểu diễn chính xác bảng này. Đây là **kiểm tra năng lực biểu diễn**, không phải bằng chứng chuyển động tay người tuân theo quy tắc chẵn lẻ. Cơ sở của phép kiểm log tuyến tính nằm ở [ghi chú về homogeneous association của Stanford](https://web.stanford.edu/class/stats305b/notes/Loglinear.html).

**C. Lợi log-likelihood có thể đến từ xác suất biên sai.** Hai biến thật độc lập với biên $(0{,}9,0{,}1)$. Hệ nền đoán đều $0{,}25$ cho bốn ô. Bảng mới có hai ô chéo chính 0,41 và hai ô kia 0,09, vẫn giữ biên 0,5 của hệ nền. Dù độc lập thật sự, kỳ vọng $\log_2(q/p_0)$ tăng **0,319923 bit**. Vậy lợi điểm không đồng nghĩa thông tin tương hỗ. Cần hiệu chỉnh và thử đối chứng mô phỏng độc lập có sai lệch biên trước khi tuyên bố phát hiện tương tác.

## 11.2 Kiểm tra số đã thực hiện

| Kiểm tra | Cấu hình | Kết quả chạy |
|---|---|---|
| D. Chỉ đổi xác suất trong khối top-3 | 300 bảng 5 × 7 × 8. Đối chiếu MAP nhanh với duyệt mọi ô, phần ngoài khối, tổng, biên, bất biến với năng lượng cộng từng phần, tương tác bậc ba bằng 0 nếu chỉ có cặp. | Khớp 300/300, sai số L1 biên lớn nhất $9{,}47 \times 10^{-12}$. 39 trường hợp đủ điều kiện bất biến MAP đều không đổi. 160 lần đổi trong mô phỏng không dự báo tần suất đổi khi sinh thật. |
| E. Nhóm đuôi | 300 bảng mới, top-3 và một nhóm còn lại, năng lượng ba chiều. Kiểm cả năng lượng bằng 0. | MAP nhanh khớp vét cạn 300/300, sai số L1 biên tối đa $9{,}95 \times 10^{-12}$. |
| F. Khả vi khi unroll | 25 vòng trong log-space, CPU float64, PyTorch 2.11.0. So gradient theo hướng ngẫu nhiên bằng sai phân trung tâm và autograd. | Sai khác tuyệt đối $4{,}35 \times 10^{-11}$, thành phần gradient cộng đơn biến dưới $10^{-15}$. Chỉ là kiểm tra tại một điểm. |
| G. Độ nhạy độ lớn score | 384 bộ biên nhân tạo ở kích thước 96/192/192, khối 6³, chuẩn L1 $10^{-6}$, tối đa 64 vòng, biên độ của tanh lần lượt 1, 2, 4, 8. | Số lần không hội tụ đúng hạn 0, 0, 0, 6. Trung vị số vòng trên các ca hội tụ là 5, 7, 12, 21. Chọn biên độ khởi đầu 2, luôn báo số fallback. |

**Kết quả G thay đổi thiết kế.** Với Dirichlet đối xứng có tham số mỗi chiều 0,05 / 0,2 / 1,0, tích ba khối lượng top-6 trung bình tương ứng 0,33407 / 0,05077 / 0,00428. Một khối top-k thuần có thể bỏ mặc gần hết khối lượng, dù vẫn bao trùm cực đại của từng phần. Do đó **nhóm đuôi là phiên bản đề xuất mặc định**. Duy trì bản chỉ đổi trong khối như đối chứng, không ngoại suy các tần suất giả lập này sang MaDiS. Khi thử tiếp với nhóm đuôi (7³), cùng 384 bộ biên và score mới, số lần không hội tụ đúng hạn là 0, 0, 0, 31 tương ứng bốn biên độ. Với biên độ 2, số vòng trung vị là 8 và tối đa 16. Đây là hai dãy score ngẫu nhiên khác nhau nên không quy chênh lệch chỉ cho nhóm đuôi. Phải đo lại với logits thật, batch thật và dtype thực tế.

## 11.3 Mã tái lập

Các khối dùng NumPy 2.2.6, riêng F dùng PyTorch. Lưu theo tên đề mục trong cùng thư mục. Chạy bằng Python với kiểm tra assert được bật. Hai file nhập joint_test nên có in lại A–D. Việc dựng bảng đầy đủ chỉ dùng để đối chiếu trên ví dụ nhỏ.

### joint_test.py

```python
import numpy as np

def marg(q, i):
    return q.sum(axis=tuple(j for j in range(q.ndim) if j != i))

def err(q, ps):
    return max(np.abs(marg(q,i)-p).sum() for i,p in enumerate(ps))

def joint(ps):
    return np.einsum("i,j,k->ijk", *ps)

def project(ps, score, tol=1e-11, cap=256):
    q = joint(ps)*np.exp(score-score.max())
    assert np.all(q>0)
    for step in range(1,cap+1):
        for i,p in enumerate(ps):
            shape = [1,1,1]
            shape[i] = len(p)
            q *= (p/marg(q,i)).reshape(shape)
        if err(q,ps) <= tol:
            return q, step
    raise ArithmeticError("IPF did not converge")

def small_block(ps, k, score):
    ids = [np.argsort(-p,kind="stable")[:k] for p in ps]
    ijk = np.ix_(*ids)
    m = [p[ix].sum() for p, ix in zip(ps,ids)]
    r = [p[ix]/mass for p,ix,mass in zip(ps,ids,m)]
    qt, it = project(r, score[ijk])
    q0 = joint(ps)
    q = q0.copy()  # materialize only in this small test
    q[ijk] = np.prod(m)*qt
    return q0,q,ids,it

def mode(q):
    return np.unravel_index(q.argmax(),q.shape)

def candidate_max(ps,ids,inside):
    ids_max = mode(inside)
    c = [(inside[ids_max], tuple(int(ix[j]) for ix,j in zip(ids,ids_max)))]
    for i,p in enumerate(ps):
        out = sorted(set(range(len(p)))-set(ids[i]))
        if not out:
            continue
        x = [int(a.argmax()) for a in ps]
        x[i] = max(out,key=lambda j:p[j])
        c.append((np.prod([a[j] for a,j in zip(ps,x)]),tuple(x)))
    return max(c, key=lambda t:t[0])

def odds_delta(q):
    a = np.log(q[:2,:2,:2])
    odds = a[:,0,0]+a[:,1,1]-a[:,0,1]-a[:,1,0]
    return odds[0]-odds[1]

def gain(truth,q,p):
    return np.sum(truth*np.log2(q/p))

# A. The independent modes can be worse as a tuple.
truth = np.array([[[.12,.44],[.40,.04]]])
ps = [marg(truth,i) for i in range(3)]
p = joint(ps)
q,_ = project(ps,np.log(truth/p))
assert np.allclose(q,truth)
assert mode(p)==(0,0,0) and mode(q)==(0,0,1)
print("A",round(truth[mode(p)],3),round(truth[mode(q)],3),
      [round(sum(1-v[j] for v,j in zip(ps,t)),3) for t in [mode(p),mode(q)]])

# B. All pair marginals of this distribution are independent.
uniform = [np.array([.5,.5]) for _ in range(3)]
u = joint(uniform)
parity = np.indices((2,2,2)).sum(axis=0)%2
r = np.where(parity, .225,.025)
q,_ = project(uniform,np.log(r/u))
assert all(np.allclose(q.sum(axis=i),u.sum(axis=i)) for i in range(3))
print("B",round(odds_delta(q),6),round(gain(r,q,u),6))

# C. True law independent, but marginals of reference model are wrong.
v = np.array([.9,.1])
t = np.outer(v,v)
q = np.array([[.41,.09],[.09,.41]])
p = np.full_like(t,.25)
print("C",round(gain(t,q,p),6))

# D. Randomized invariants on a small vocabulary.
rng = np.random.default_rng(2603)
mx = md = 0.0
itmax = nsw = certified = 0
for z in range(300):
    shape = (5,7,8)
    ps = [rng.dirichlet(np.full(n,[.12,1.,5.][z%3])) for n in shape]
    pair = (rng.normal(size=(5,7,1))+rng.normal(size=(5,1,8))
            +rng.normal(size=(1,7,8)))
    additive = sum(rng.normal(size=tuple(n if j==i else 1
                       for j,n in enumerate(shape))) for i in range(3))
    p,q,ids,it = small_block(ps,3,pair)
    ix = np.ix_(*ids)
    _,q2,_,_ = small_block(ps,3,pair+additive)
    mx = max(mx,err(q,ps))
    md = max(md,abs(odds_delta(q[ix])),np.max(np.abs(q2-q)))
    assert abs(q.sum()-1) < 1e-10
    outside = np.ones(shape,bool)
    outside[ix] = False
    assert np.array_equal(p[outside],q[outside])
    assert np.allclose(q,q2,atol=1e-9,rtol=0)
    assert abs(odds_delta(q[ix]))<1e-9
    val,tup = candidate_max(ps,ids,q[ix])
    assert abs(val-q.max())<1e-12 and tup == mode(q)
    itmax = max(itmax,it)
    nsw += int(mode(p)!=mode(q))
    # Fréchet lower bound for the simultaneous occurrence of the three modes.
    if sum(v.max() for v in ps)-2 > max(np.sort(v)[-2] for v in ps)+1e-9:
        certified+=1
        assert mode(p)==mode(q)
print("D",f"{mx:.2e}",f"{md:.2e}",itmax,nsw,certified)
print(np.__version__)
```

### bins.py

```python
import numpy as np
from joint_test import project,err,joint,mode

def bin_joint(ps, k, score):
    # k singleton bins + 1 tail per stream, when n > k
    ids,pm,ratio,best = [],[],[],[]
    for p in ps:
        assert 0<k<len(p)
        order = np.argsort(-p,kind="stable")
        g = np.full(len(p),k,dtype=int)
        g[order[:k]] = np.arange(k)
        c = np.bincount(g,weights=p)
        ids.append(g)
        pm.append(c)
        ratio.append(p/c[g])
        best.append(order[:k+1])  # first tail item wins inside the tail
    Q,it = project(pm,score)
    full = Q[np.ix_(*ids)]*joint(ratio)  # small-case test only
    ranked = Q*joint([w[j] for w,j in zip(ratio,best)])
    index = mode(ranked)
    result = tuple(int(v[i]) for v,i in zip(best,index))
    return full,result,it

rng = np.random.default_rng(691)
worst = 0.
for i in range(300):
    ps=[rng.dirichlet(np.full(n,[.12,1.,5.][i%3])) for n in (5,7,8)]
    k=3
    q,x,_=bin_joint(ps,k,2*np.tanh(rng.normal(size=[k+1]*3)))
    worst=max(worst,err(q,ps))
    assert x==mode(q)
    assert abs(q.sum()-1)<1e-10
    assert err(q,ps)<1e-10
    q0,_,_=bin_joint(ps,k,np.zeros([k+1]*3))
    assert np.allclose(q0,joint(ps),rtol=1e-9,atol=1e-12)
print("E",f"{worst:.2e}")
```

### grad.py

```python
import torch
torch.set_num_threads(1)
T=torch.float64
gen=torch.Generator().manual_seed(701)
p=[torch.softmax(torch.randn(3,dtype=T,generator=gen),0) for _ in range(3)]
shape = (3,3,3)
base=torch.einsum("i,j,k->ijk",*p)
target=torch.softmax(torch.randn(27,dtype=T,generator=gen),0).reshape(shape)
def ipf(x):
    z = base.log()+x
    for _ in range(25):
        for a in range(3):
            axes=tuple(i for i in range(3) if i!=a)
            wanted=p[a].log().reshape([3 if i==a else 1 for i in range(3)])
            z=z+wanted-z.logsumexp(axes,keepdim=True)
    return z
def nll(x):
    return -(target*ipf(x)).sum()
s=torch.randn(shape,dtype=T,generator=gen).requires_grad_()
direction=torch.randn(shape,dtype=T,generator=gen)
eps=1.e-5
fd=((nll(s.detach()+eps*direction)-nll(s.detach()-eps*direction))/(2*eps)).item()
g,=torch.autograd.grad(nll(s),s)
ad=(direction*g).sum().item()
drift=max(abs(g.sum(tuple(i for i in range(3) if i!=a))).max().item() for a in range(3))
print("F",torch.__version__,"abs_err",abs(fd-ad),"gradient_unary",drift)
assert abs(fd-ad)<1.e-8 and drift<1.e-8
```

### scalecheck.py

```python
import numpy as np
from joint_test import project,err
rng=np.random.default_rng(1867)
k=6
pops=[np.array([rng.dirichlet(np.full(n,v)) for v in [.05,.2,1.] for _ in range(128)]) for n in [96,192,192]]
small=[-np.sort(-a,axis=1)[:,:k] for a in pops]
mass=np.stack([a.sum(1) for a in small]).prod(axis=0)
for i in (0,1,2):
    print('mean retained',round(mass[128*i:128*(i+1)].mean(),5))
r=[v/v.sum(1,keepdims=True) for v in small]
g=rng.normal(size=(len(mass),k,k,k))
for bound in (1.0,2.,4.,8.):
    f=bound*np.tanh(g)
    steps,failed=[],0
    for i,s in enumerate(f):
        try:
            q,n=project([v[i] for v in r],s,1e-6,64)
            steps.append(n)
        except ArithmeticError:failed+=1
    print('bound',bound, 'N',len(g), 'median,95,max',np.percentile(steps,[50,95,100]),'failed',failed)
# Add a bin carrying all remaining mass. Clip individual pair/triple
# contributions before summation in real experiments.
pm = [np.column_stack((a,1-a.sum(axis=1))) for a in small]
gg = rng.normal(size=(len(mass),k+1,k+1,k+1))
for bound in (1.,2.,4.,8.):
    steps=[]
    errors=[]
    for i,s in enumerate(gg):
        row = [v[i] for v in pm]
        try:
            q,n = project(row,bound*np.tanh(s),1e-6,64)
            steps.append(n)
            errors.append(err(q,row))
        except ArithmeticError:
            continue
    print('tail',bound,'failed',len(gg)-len(steps),
          'median/p95/max',np.percentile(steps,[50,95,100]),
          'max_err_success',max(errors))
```
