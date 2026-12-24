# 07 · Phụ lục tái lập các kiểm tra đã chạy

Mốc 16/12/2026. Thư mục gốc SLP ở commit `6b22ca6`, MaDiS `071828e`, SOKE `5cbc55d`, MotionBERT `705d3a9`, Uni-Sign `eed438bcb49e30405cd6ccdfcccca330c134e830`. Trong lần kiểm tra, MotionBERT đã có sẵn ở thư mục untracked. Không thay đổi bản checkout đó. Các script dưới đây đã chạy bằng CPU, Python 3.13, PyTorch 2.11.0+cu128, NumPy 2.2.6, smplx 0.1.28, Transformers 5.5.4, sentencepiece 0.2.1, PyYAML 6.0.3. Bước 1–6 chỉ sử dụng train hoặc câu chào tự tạo. Bước 7 sử dụng val của CSL-Daily. Không mở test.

### Cách chạy trên cùng workspace

Dùng tệp [đúng hash và đường dẫn](02_teachers.md) của MaDiS, Uni-Sign, SOKE stats, SMPL-X và snapshot đầy đủ của mBART trong cache HF. Với checkout mới, cần có quyền truy cập dữ liệu, body model và các thư mục third_party tương ứng trước. Repo con và trọng số không được đóng gói trong Markdown. Mã Uni-Sign dùng đúng ba tệp Python ST-GCN, đã đối chiếu Git blob với cây tác giả. MotionBERT tải riêng vào thư mục làm việc tạm. Không thay thế một checkpoint đã có trong repo.

Đoạn shell sau tách tám khối Python theo thứ tự. Chạy từ gốc repo. Bước 0 kiểm tra hash trước khi dùng loader legacy của MaDiS, vì hai tệp Lightning có metadata ngoài tensor và `torch.load(weights_only=True)` từ chối ListConfig. Chỉ dùng loader tương thích của tác giả cho bản đã đối chiếu và tin cậy. Không áp dụng cho tệp tùy ý.

```bash
set -eu
workdir="$(mktemp -d)"
export workdir
mkdir -p "$workdir/stgcn_layers"
rev=eed438bcb49e30405cd6ccdfcccca330c134e830
for file in __init__ gcn_utils stgcn_block
do
  curl --fail --location --silent --show-error \
    "https://raw.githubusercontent.com/ZechengLi19/Uni-Sign/$rev/stgcn_layers/$file.py" \
    --output "$workdir/stgcn_layers/$file.py"
done
curl --fail --location --silent --show-error \
  'https://huggingface.co/walterzhu/MotionBERT/resolve/370a9196aa3c89198b134c82476143b01c0fb32c/checkpoint/pretrain/MB_release/latest_epoch.bin' \
  --output "$workdir/mb.bin"
python3 - <<'PYTHON'
import os, re
from pathlib import Path
source = Path("docs/proposal11_motion_alignment/07_audit.md").read_text()
blocks = re.findall(r"^```python\n(.*?)^```$", source, re.M | re.S)
assert len(blocks) == 8
for i, code in enumerate(blocks):
    (Path(os.environ["workdir"]) / f"audit{i}.py").write_text(code)
PYTHON
export PYTHONPATH="src:third_party/MotionBERT:third_party/MaDiS"
for script in "$workdir"/audit?.py
do
  python3 "$script"
done
```

### Diễn giải đầu ra

- Bước 0 phải in bốn dòng OK. Bước 1 cho 56.429 clip, 7.540.880 frame, xem [bảng dữ liệu](03_data_benchmark.md).
- Bước 2 in các cột biến thiên, can thiệp ngón, can thiệp thân của [bảng độ nhạy](02_teachers.md). M2 và M4 là hai lần lấy feature MaDiS, U là Uni-Sign. Probe chỉ chạy trên clip có scale dương, không phải loader production. Mỗi lần chạy FK trả tensor mới nên đổi dấu trục y tại chỗ không ảnh hưởng pose nguồn.
- Bước 3 và 4 phải khớp toàn bộ key của module được yêu cầu, cột finite là True. Với MaDiS và SiCLIP, trên ba clip đầu tương ứng 84/364/52 frame, hai độ dài đầu ra là 42/182/26 và 21/91/13. Chưa kiểm full pipeline SiCLIP. Không dùng raw norm của các mạng khác nhau làm thước đo chất lượng.
- Bước 5 cho width 1024, hash ở [02](02_teachers.md). Bước 6 in số câu, số tokenization thay đổi, số câu quá 128 và max length. Dòng tiếp theo so false và true với SentencePiece trực tiếp. Quy ước chọn cho nghiên cứu ghi tại [05](05_flow.md).
- Các đoạn mã xác nhận tính tương thích và số liệu chẩn đoán. Không có optimizer hay vòng test trong các bước này.

## 0. Đối chiếu hash trước khi nạp

```python
import hashlib
from pathlib import Path

import numpy
import smplx
import torch
import transformers

print(torch.__version__, numpy.__version__, smplx.__file__, transformers.__version__)
for name, sha in [
    (
        "third_party/MaDiS/hf_assets/tokenizer.ckpt",
        "fcc63962aa3c6451fde09c4c8c8236b2b2bde2d37cc1e17b1131eb8d70aae8a9",
    ),
    (
        "third_party/MaDiS/hf_assets/siclip.ckpt",
        "bddb5a789951af7c9a9fa22a3e75f7b96f0327e229edb0d12ccd669280988a94",
    ),
    (
        "third_party/unisign_ckpt/csl_stage1_weight.pth",
        "3c81cf4a087e9e81581e57a2f33f8f0acf87b518a1ada540a660a76cdb144ced",
    ),
    (
        Path(__file__).with_name("mb.bin"),
        "02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8",
    ),
]:
    with open(name, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha, name
    print("OK", name)
```

## 1. Đếm clip và độ dài sau loader

```python
import numpy as np
import yaml
from slp.data.sign_smplx import load_sign_smplx_split

for f in ["phoenix_smplx", "how2sign_smplx_soke", "csl_smplx"]:
    cfg = yaml.safe_load(open("configs/data/" + f + ".yaml"))
    sp = load_sign_smplx_split(cfg, "train")
    print(f, len(sp.inputs), len({s["name"] for s in sp.inputs}))
    x = np.array([len(s) for s in sp.targets])
    print(
        "total,p05/50/95,max",
        x.sum(),
        np.percentile(x, [5, 50, 95, 100]),
        "tokens2",
        int(x.sum() / 2),
    )
```

## 2. Thử MaDiS và Uni-Sign, đo độ nhạy

```python
import numpy as np
import torch
import yaml
from mGPT.archs.mgpt_vq import Encoder
from mGPT.utils.load_checkpoint import _state_dict
from slp.data.sign_smplx import PARTS, load_sign_smplx_split
from slp.evaluation.smplx_fk import SMPLXJoints
from torch import nn

from stgcn_layers import Graph, get_stgcn_chain

torch.set_num_threads(3)
s = torch.load(
    "third_party/unisign_ckpt/csl_stage1_weight.pth",
    map_location="cpu",
    weights_only=True,
    mmap=True,
)["model"]
M = {}
for part in ["body", "left", "right"]:
    A = torch.tensor(
        Graph(layout=part, strategy="distance", max_hop=1).A, dtype=torch.float32
    )
    g, d = get_stgcn_chain(64, "spatial", (1, len(A)), A.clone(), True)
    t, _ = get_stgcn_chain(d, "temporal", (5, len(A)), A.clone(), True)
    M[part] = [nn.Linear(3, 64), g, t]
    for prefix, module in zip(
        ["proj_linear", "gcn_modules", "fusion_gcn_modules"], M[part]
    ):
        p = prefix + "." + part + "."
        print(
            p,
            module.load_state_dict(
                {k[len(p) :]: v for k, v in s.items() if k.startswith(p)}, strict=True
            ),
        )
        module.eval()
fk = SMPLXJoints("cpu")


@torch.no_grad()
def run(j, l, r):
    result = {}
    for a in (j, l, r):
        a[..., 1].neg_()
    b = j[:, [55, 59, 58, 16, 17, 18, 19, 20, 21], :2]
    scale = (b.amax((0, 1)) - b.amin((0, 1))).max()
    b = (2 * b - b.amax((0, 1)) - b.amin((0, 1))) / scale
    for part, x in zip(
        M,
        [b, (l[:, :, :2] - l[:, :1, :2]) / scale, (r[:, :, :2] - r[:, :1, :2]) / scale],
    ):
        p, g, t = M[part]
        inp = torch.cat([x.clamp(-1, 1), torch.ones_like(x[:, :, :1])], -1)
        h = g(p(inp[None]).permute(0, 3, 1, 2))
        if part == "body":
            H = h
        else:
            h = h + H[..., (-2 if part == "left" else -1)].unsqueeze(-1)
        y = t(h).mean(-1).transpose(1, 2)
        assert torch.isfinite(y).all()
        result[part] = y[0]
    return result


ms = {}
ckpt = _state_dict("third_party/MaDiS/hf_assets/tokenizer.ckpt")
for part, k, idx in zip(M, ["vae", "hand_vae", "rhand_vae"], PARTS.values()):
    p = k + ".encoder."

    ms[part] = Encoder(len(idx), down_t=2).eval()
    ms[part].load_state_dict(
        {name[len(p) :]: v for name, v in ckpt.items() if name.startswith(p)},
        strict=True,
    )


@torch.no_grad()
def extract(x):
    f = run(*fk(x, chunk=32))
    feat = {"U" + k: y.reshape(-1, 2, 256).mean(1) for k, y in f.items()}
    for (k, m), idx in zip(ms.items(), PARTS.values()):
        a = m.model[:3](torch.tensor(x[:, idx]).T[None])
        b = m.model[3:](a)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        feat["M2" + k] = a[0].T
        feat["M4" + k] = b[0].T
    return feat


rng = np.random.default_rng(17)
store = {}
for name in ["phoenix_smplx", "how2sign_smplx_soke", "csl_smplx"]:
    X = load_sign_smplx_split(
        yaml.safe_load(open("configs/data/" + name + ".yaml")), "train"
    ).targets
    for i in rng.choice(len(X), 24, replace=False):
        x = X[i]
        P = []
        for idx in [[], list(range(30, 75)), list(range(30))]:
            y = x.copy()
            if idx:
                y[:, idx] = y[0, idx]
            P.append(extract(y))
        for k, h in P[0].items():

            def rms(a):
                return a.square().mean().sqrt().item()

            store.setdefault(k, []).append(
                [rms(h), rms(h - h.mean(0)), rms(h - P[1][k]), rms(h - P[2][k])]
            )
    print(name, flush=True)
for k, v in store.items():
    a = np.array(v)
    print(k, np.median(a[:, 1:] / a[:, [0]], axis=0))
```

## 3. Thử DSTformer pretrained trên tối đa 243 frame

```python
from functools import partial
from pathlib import Path

import torch
import yaml
from lib.model.DSTformer import DSTformer
from lib.utils.utils_data import crop_scale
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import SMPLXJoints

torch.set_num_threads(3)
s = torch.load(
    Path(__file__).with_name("mb.bin"), weights_only=True, map_location="cpu"
)["model_pos"]
m = DSTformer(
    dim_feat=512, mlp_ratio=2, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6)
).eval()
print(
    m.load_state_dict({k.removeprefix("module."): v for k, v in s.items()}, strict=True)
)
fk = SMPLXJoints("cpu")
for name in ["phoenix_smplx", "how2sign_smplx_soke", "csl_smplx"]:
    X = load_sign_smplx_split(
        yaml.safe_load(open("configs/data/" + name + ".yaml")), "train"
    ).targets
    j, _, _ = fk(X[0][:243], chunk=32)
    x = j[:, [0, 2, 5, 8, 1, 4, 7, 6, 12, 55, 15, 16, 18, 20, 17, 19, 21]].clone()
    x[..., 1].neg_()
    x[..., 2] = 1
    with torch.no_grad():
        y = m.get_representation(torch.from_numpy(crop_scale(x.numpy()))[None])
    print(name, y.shape, torch.isfinite(y).all().item())
```

## 4. Thử ba encoder pose của SiCLIP

```python
import torch
import yaml
from mGPT.archs.mgpt_vq import Encoder
from mGPT.utils.load_checkpoint import _state_dict
from slp.data.sign_smplx import PARTS, load_sign_smplx_split

torch.set_num_threads(3)
s = _state_dict("third_party/MaDiS/hf_assets/siclip.ckpt")

for k, part in zip(["vae", "hand_vae", "rhand_vae"], PARTS):
    if k == "vae" and "motion_vae.encoder.model.0.weight" in s:
        k = "motion_vae"
    m = Encoder(len(PARTS[part]), down_t=2).eval()
    p = k + ".encoder."
    d = {name[len(p) :]: v for name, v in s.items() if name.startswith(p)}
    print(part, len(d), m.load_state_dict(d, strict=True))
    with torch.no_grad():
        for name in ["phoenix_smplx", "how2sign_smplx_soke", "csl_smplx"]:
            X = load_sign_smplx_split(
                yaml.safe_load(open("configs/data/" + name + ".yaml")), "train"
            ).targets
            x = torch.tensor(X[0][:, PARTS[part]]).T.unsqueeze(0)
            a = m.model[:3](x)
            b = m(x)
            print(
                name,
                x.shape,
                a.shape,
                b.shape,
                torch.isfinite(b).all().item(),
                b.std().item(),
            )
```

## 5. Nạp mBART và kiểm tra width

```python
import hashlib
from pathlib import Path

import torch
from transformers import MBartForConditionalGeneration, MBartTokenizer

torch.set_num_threads(3)
p = (
    Path.home()
    / ".cache/huggingface/hub/models--facebook--mbart-large-cc25/snapshots/f417e5563320b2cc8aabe4329d986b238809067f"
)
print(hashlib.file_digest(open(p / "pytorch_model.bin", "rb"), "sha256").hexdigest())
tok = MBartTokenizer.from_pretrained(p, local_files_only=True)
enc = (
    MBartForConditionalGeneration.from_pretrained(p, local_files_only=True)
    .get_encoder()
    .eval()
)
for lang, word in zip(["de_DE", "zh_CN", "en_XX"], ["Hallo", "你好", "Hello"]):
    tok.src_lang = lang
    with torch.no_grad():
        print(lang, enc(**tok(word, return_tensors="pt")).last_hidden_state.shape)
```

## 6. So hai cờ tokenizer với SentencePiece gốc

```python
import sentencepiece as spm
from pathlib import Path
import yaml
from transformers import MBartTokenizer
from slp.data.sign_smplx import load_sign_smplx_split

p = (
    Path.home()
    / ".cache/huggingface/hub/models--facebook--mbart-large-cc25/snapshots/f417e5563320b2cc8aabe4329d986b238809067f"
)
a, b = [
    MBartTokenizer.from_pretrained(p, local_files_only=True, fix_mistral_regex=v)
    for v in [False, True]
]
sp = spm.SentencePieceProcessor(model_file=str(p / "sentencepiece.bpe.model"))
for lang, name in zip(
    ["de_DE", "en_XX", "zh_CN"], ["phoenix_smplx", "how2sign_smplx_soke", "csl_smplx"]
):
    a.src_lang = b.src_lang = lang
    texts = [
        x["text"]
        for x in load_sign_smplx_split(
            yaml.safe_load(open("configs/data/" + name + ".yaml")), "train"
        ).inputs
    ]
    u, v = [tok(texts)["input_ids"] for tok in [a, b]]
    print(
        lang,
        len(texts),
        sum(x != y for x, y in zip(u, v)),
        sum(len(x) > 128 for x in u),
        max(map(len, u)),
    )
    reference = [
        [a.convert_tokens_to_ids(t) for t in pieces]
        + [a.eos_token_id, a.convert_tokens_to_ids(lang)]
        for pieces in sp.encode(texts, out_type=str, num_threads=4)
    ]
    print(
        "different from SP",
        sum(x != y for x, y in zip(u, reference)),
        sum(x != y for x, y in zip(v, reference)),
        "long",
        sum(len(x) > 128 for x in reference),
        max(map(len, reference)),
    )
```

### Kết quả kiểm tra token ID

```text
de_DE 7092 0 0 74
different from SP 0 0 long 0 74
en_XX 30938 30932 21 272
different from SP 7 30932 long 21 272
zh_CN 18399 18399 0 37
different from SP 10293 18399 long 0 37
```

## 7. Tìm lại cùng câu ở một mã người ký khác trên CSL-Daily val

Chạy script cùng thư mục với `audit2.py`. Lệnh import chạy lại bước 2 trước khi đo val. Giữ nguyên thứ tự insertion của loader. Không thay seed ngay trước khởi tạo lại convolution. Dòng cuối của mỗi biến thể là số truy vấn tìm đúng ở top 1 và top 5 trên 560 lượt tìm. Phép đo chỉ so motion với motion, không cần huấn luyện classifier. [Cách đọc kết quả](02_teachers.md).

```python
from collections import defaultdict
from copy import deepcopy
import audit2 as base
import numpy as np
import torch
import yaml
from torch.nn import functional as F
from slp.data.sign_smplx import load_sign_smplx_split

torch.manual_seed(17)
data = load_sign_smplx_split(yaml.safe_load(open("configs/data/csl_smplx.yaml")), "val")
groups = defaultdict(dict)
for i, item in enumerate(data.inputs):
    groups[item["text"].strip()][item["name"].split("_")[1]] = i
pairs = [list(g.values()) for g in groups.values() if len(g) == 2]
assert len(pairs) == 280
random_m = deepcopy(base.ms)
for net in random_m.values():
    for layer in net.modules():
        if isinstance(layer, torch.nn.Conv1d):
            layer.reset_parameters()
features = defaultdict(list)


@torch.no_grad()
def pool(name, seq):
    for bins in [1, 4]:
        v = F.adaptive_avg_pool1d(seq.T[None], bins)[0].T.flatten()
        features[name + str(bins)].append(v)


with torch.no_grad():
    for i in np.ravel(pairs):
        x = data.targets[i]
        pool("raw", torch.tensor(x))
        f = base.extract(x)
        for key in ["U", "M2", "M4"]:
            pool(key + "_all_", torch.cat([f[key + p] for p in base.M], -1))
            pool(key + "_hands_", torch.cat([f[key + p] for p in ["left", "right"]], -1))
        rnd = []
        for (part, m), idx in zip(random_m.items(), base.PARTS.values()):
            rnd.append(m.model[:3](torch.tensor(x[:, idx]).T[None])[0].T)
        pool("random2_", torch.cat(rnd, -1))
for name, rows in features.items():
    query, bank = torch.stack(rows)[::2], torch.stack(rows)[1::2]
    top = []
    for q, g in [(query, bank), (bank, query)]:
        center = g.mean(0)
        scores = F.normalize(q - center) @ F.normalize(g - center).T
        rank = (scores > scores.diag()[:, None]).sum(1) + 1
        assert torch.isfinite(scores).all()
        top.append(torch.tensor([(rank <= k).sum() for k in [1, 5]]))
    print(name, torch.stack(top).sum(0).tolist())
```

Kết quả CPU, mỗi cặp số là tổng số đúng R@1 và R@5. Số cuối của tên biến thể chỉ số đoạn pooling.

```text
raw1 [129, 268]
raw4 [426, 496]
U_all_1 [348, 441]
U_all_4 [512, 535]
U_hands_1 [349, 444]
U_hands_4 [511, 536]
M2_all_1 [172, 302]
M2_all_4 [441, 514]
M2_hands_1 [228, 352]
M2_hands_4 [449, 505]
M4_all_1 [127, 253]
M4_all_4 [417, 501]
M4_hands_1 [160, 296]
M4_hands_4 [398, 479]
random2_1 [143, 275]
random2_4 [424, 503]
```
