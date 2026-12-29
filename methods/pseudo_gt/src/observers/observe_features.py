"""Observation 1b: what the 2D network saw around every joint, not only where the joint is. (one GPU process)

The published RTMW graph is run with four of its inner tensors as extra outputs: three feature maps read at 12 places of the arms and head, and the
network's own vector per keypoint. A PCA basis, learned once on How2Sign training frames, keeps 128 numbers per place.
usage: observe_features.py basis | <corpus> <split>     (needs observe_points.py; ONLY=<folder> restricts to clips that have this other result)
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3] / "outputs/pseudo_gt/lib/ort_gpu"), str(HERE)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from clips import OUT, corpus, frames  # noqa: E402
from detect2d import HUB  # noqa: E402
from observe_points import H, W, crop  # noqa: E402

MAPS = {"1161": (256, 48, 36), "1203": (512, 24, 18), "1245": (1024, 12, 9)}
TOKENS, KEEP = "1341", 128
# places: shoulders, elbows, wrists, middles of the forearms, middles of the hands, nose, throat; pairs are averaged
PLACE = [(5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 10), (7, 9), (8, 10), (100, 100), (121, 121), (0, 0), (5, 6)]


def graph():
    """the same network with inner tensors as outputs (written once)"""
    to = OUT / "models/rtmw_inner.onnx"
    if not to.exists():
        sys.path.insert(0, str(OUT / "lib/onnx"))
        import onnx

        m = onnx.load(str(HUB / "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx"))
        for n in [*MAPS, TOKENS]:
            m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
        to.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(m, str(to))
    return to


class Net:
    def __init__(self):
        import onnxruntime as ort

        ort.preload_dlls()
        o = ort.SessionOptions()
        o.log_severity_level = 3
        self.s = ort.InferenceSession(str(graph()), o, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"})])
        assert "CUDAExecutionProvider" in self.s.get_providers()

    def __call__(self, x, places):
        """x [n,3,384,288], places [n,12,2] in crop pixels -> [n,12,D]"""
        n, b = len(x), self.s.io_binding()
        x = x.contiguous()
        torch.cuda.synchronize()
        b.bind_input("input", "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
        out = {k: torch.empty(n, *s, device="cuda") for k, s in MAPS.items()} | {TOKENS: torch.empty(n, 133, 256, device="cuda")}
        for k, v in out.items():
            b.bind_output(k, "cuda", 0, np.float32, tuple(v.shape), v.data_ptr())
        self.s.run_with_iobinding(b)
        b.synchronize_outputs()
        g = (places / torch.tensor([W, H], device="cuda") * 2 - 1)[:, :, None].float()
        z = [F.grid_sample(out[k], g, align_corners=False)[..., 0].transpose(1, 2) for k in MAPS]
        i, j = (torch.tensor([p[q] for p in PLACE], device="cuda") for q in (0, 1))
        z.append((out[TOKENS][:, i] + out[TOKENS][:, j]) / 2)
        return torch.cat(z, -1)


def of_clip(net, f, k):
    p = k["points"].astype(np.float32)
    q = (p[:, [a for a, _ in PLACE]] + p[:, [b for _, b in PLACE]]) / 2
    Z = []
    for s in range(0, len(f), 32):
        x, scale, shift = crop(torch.from_numpy(np.stack(f[s : s + 32])).cuda(non_blocking=True), k["box"].astype(np.float64))
        Z.append(net(x, torch.from_numpy((q[s : s + 32] - shift) / scale).cuda()))
    return torch.cat(Z)


def main(name, split):
    base = OUT / "observations" / name.replace("_pair", "") / split
    out, only = base / "features", os.environ.get("ONLY")
    out.mkdir(parents=True, exist_ok=True)
    B = np.load(OUT / "models/rtmw_basis.npz")
    mean, basis = (torch.from_numpy(B[k]).cuda() for k in ("mean", "basis"))
    todo = [c for c in corpus(name, split) if (base / "points" / f"{c['name']}.npz").exists() and not (out / f"{c['name']}.npy").exists() and (not only or (base / only / f"{c['name']}.npz").exists())]
    print(len(todo), "clips to do", flush=True)
    net, t0, done, ahead, k = Net(), time.time(), 0, [], 0
    with ThreadPoolExecutor(6) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 10:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"])))
                k += 1
            c, f = ahead.pop(0)
            f, p = f.result(), np.load(base / "points" / f"{c['name']}.npz")
            z = (of_clip(net, f[: len(p["points"])], p) - mean) @ basis
            np.save(out / f"{c['name']}.npy", z.half().cpu().numpy())
            done += len(f)
            if k % 50 == 0:
                print(k, "clips", done, "frames", round(done / (time.time() - t0)), "frames/s", flush=True)
    print("done", done, "frames", round(done / max(1e-9, time.time() - t0)), "frames/s", flush=True)


def basis():
    base = OUT / "observations/how2sign/train"
    C = [c for c in corpus("how2sign", "train") if (base / "two_camera" / f"{c['name']}.npz").exists()]
    net, Z = Net(), []
    for i in np.random.default_rng(0).permutation(len(C))[:150]:
        f, p = frames(C[i]["video"], 5), np.load(base / "points" / f"{C[i]['name']}.npz")
        Z.append(of_clip(net, f, dict(points=p["points"][::5][: len(f)], box=p["box"])).flatten(0, 1))
    Z = torch.cat(Z)
    mean, sd = Z.mean(0), Z.std(0).clamp_min(1e-4)
    # every source counts the same: three maps and the tokens have very different sizes
    a, w = 0, torch.empty_like(sd)
    for n in (*[s[0] for s in MAPS.values()], 256):
        w[a : a + n] = 1 / (sd[a : a + n].square().sum().sqrt())
        a += n
    U, S, V = torch.pca_lowrank((Z - mean) * w, q=KEEP, niter=6)
    scale = ((Z - mean) * w @ V).std(0)
    np.savez(OUT / "models/rtmw_basis.npz", mean=mean.cpu().numpy(), basis=(w[:, None] * V / scale).cpu().numpy())
    print(len(Z), "vectors;", KEEP, "directions keep", round(float((S**2).sum() / (((Z - mean) * w) ** 2).sum()), 3), "of the variance")


if __name__ == "__main__":
    basis() if sys.argv[1] == "basis" else main(*sys.argv[1:3])
