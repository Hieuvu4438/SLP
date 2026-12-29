"""Observation 1: 133 two-dimensional whole-body points with confidences for every frame. (one GPU process)

RTMW-x 384x288 through onnxruntime-gpu, unpacked in outputs/pseudo_gt/lib/ort_gpu so that no shared environment changes.
usage: observe_points.py <corpus> <split> [first] [last] [every]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3] / "outputs/pseudo_gt/lib/ort_gpu"), str(HERE)]
import torch  # noqa: E402, F401  (loads the CUDA libraries onnxruntime needs)
import torch.nn.functional as F  # noqa: E402
from clips import OUT, corpus, frames  # noqa: E402
from detect2d import HUB, MEAN, STD, Detector  # noqa: E402

W, H = 288, 384


def crop(x, box):
    """x [n,h,w,3] uint8 BGR on the GPU -> normalised crops [n,3,384,288] and the affine (scale, shift) from crop to image pixels"""
    n, h, w, _ = x.shape
    c, s = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) * 1.25
    s = np.array([max(s[0], s[1] * W / H), max(s[1], s[0] * H / W)])
    u = (torch.arange(W, device=x.device) + 0.5) / W * float(s[0]) + float(c[0] - s[0] / 2)
    v = (torch.arange(H, device=x.device) + 0.5) / H * float(s[1]) + float(c[1] - s[1] / 2)
    g = torch.stack(torch.meshgrid(v / h * 2 - 1, u / w * 2 - 1, indexing="ij")[::-1], -1).half()
    y = F.grid_sample(x.permute(0, 3, 1, 2).half(), g[None].expand(n, -1, -1, -1), mode="bilinear", align_corners=False)
    m, d = (torch.tensor(np.asarray(a), device=x.device).half().view(1, 3, 1, 1) for a in (MEAN, STD))
    return ((y.flip(1) - m) / d).float(), s / [W, H], c - s / 2


class Net:
    def __init__(self):
        import onnxruntime as ort

        ort.preload_dlls()
        self.s = ort.InferenceSession(str(HUB / "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx"),
                                      providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"})])
        assert "CUDAExecutionProvider" in self.s.get_providers(), "onnxruntime fell back to the CPU"
        self.name = self.s.get_inputs()[0].name

    def __call__(self, x):
        b = self.s.io_binding()
        x = x.contiguous()
        torch.cuda.synchronize()  # onnxruntime has its own stream and would read an unfinished crop
        b.bind_input(self.name, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
        for o in self.s.get_outputs():
            b.bind_output(o.name, "cpu")
        for wait in (20, 60, 180, 600, None):  # the card is shared and can be full for a moment
            try:
                self.s.run_with_iobinding(b)
                break
            except RuntimeError as e:
                if wait is None or "allocate" not in str(e):
                    raise
                torch.cuda.empty_cache()
                time.sleep(wait)
        sx, sy = b.copy_outputs_to_cpu()
        return np.stack([sx.argmax(-1), sy.argmax(-1)], -1) / 2.0, np.minimum(sx.max(-1), sy.max(-1))


def main(name, split, lo=0, hi=10**9, every=1):
    out = OUT / "observations" / name.replace("_pair", "") / split / "points"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split)[lo:hi:every] if not (out / f"{c['name']}.npz").exists() and c["video"].exists()]
    print(len(todo), "clips to do", flush=True)
    net, person, t0, done = Net(), Detector(4, pose=False), time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        ahead, k = [], 0
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 10:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"])))
                k += 1
            c, f = ahead.pop(0)
            f = f.result()
            if not f:
                print("unreadable", c["name"], flush=True)
                continue
            box = np.median([person.box(f[i]) for i in np.linspace(0, len(f) - 1, 3).astype(int)], 0)
            P, C = [], []
            for s in range(0, len(f), 32):
                x, scale, shift = crop(torch.from_numpy(np.stack(f[s : s + 32])).cuda(non_blocking=True), box)
                p, q = net(x)
                P.append(p * scale + shift)
                C.append(q)
            np.savez(out / f"{c['name']}.npz", points=np.concatenate(P).astype(np.float32), conf=np.concatenate(C).astype(np.float16), box=box.astype(np.float32), size=f[0].shape[:2])
            done += len(f)
            if k % 50 == 0:
                print(k, "clips", done, "frames", round(done / (time.time() - t0)), "frames/s", flush=True)
    print("done", done, "frames", round(done / max(1e-9, time.time() - t0)), "frames/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]))
