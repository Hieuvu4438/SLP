"""Whole-body 2D keypoints (RTMW, 133 points, COCO-WholeBody order) for sign videos, on CPU through onnxruntime.

RTMW was not used by any of the fitting pipelines being checked (SOKE refines against MediaPipe), so it serves as an outside witness.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import os
from pathlib import Path

import cv2
import numpy as np

HUB = Path.home() / ".cache/rtmlib/hub/checkpoints"
MEAN, STD = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)
BODY, FACE, LEFT, RIGHT = slice(0, 17), slice(23, 91), slice(91, 112), slice(112, 133)


def session(name, threads):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(HUB / name), o, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, threads=8, size=(288, 384), pose=True):
        self.size = size
        kind = "x-l_simcc-cocktail14_270e-384x288" if size[0] == 288 else "l-m_simcc-cocktail14_270e-256x192"
        self.pose = session(f"rtmw-dw-{kind}_20231122.onnx", threads) if pose else None
        self.person = session("yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx", threads)

    def box(self, image):
        """largest person box, x0 y0 x1 y1"""
        h, w = image.shape[:2]
        n = self.person.get_inputs()[0].shape[2]
        r = min(n / h, n / w)
        pad = np.full((n, n, 3), 114, np.uint8)
        small = cv2.resize(image, (int(w * r), int(h * r)))
        pad[: small.shape[0], : small.shape[1]] = small
        out = self.person.run(None, {self.person.get_inputs()[0].name: pad.transpose(2, 0, 1)[None].astype(np.float32)})
        det = out[0].reshape(-1, out[0].shape[-1])
        if det.shape[-1] != 5:  # raw grid output
            raise RuntimeError(f"unexpected detector output {out[0].shape}")
        det = det[det[:, 4] > 0.3]
        if not len(det):
            return np.array([0, 0, w, h], np.float32)
        a = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        return det[a.argmax(), :4] / r

    def points(self, images, box):
        """keypoints [n,133,2] in pixels and confidences [n,133]"""
        W, H = self.size
        c, s = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) * 1.25
        s = np.array([max(s[0], s[1] * W / H), max(s[1], s[0] * H / W)])
        M = np.array([[W / s[0], 0, W / 2 - c[0] * W / s[0]], [0, H / s[1], H / 2 - c[1] * H / s[1]]], np.float32)
        x = np.stack([cv2.warpAffine(i[..., ::-1], M, (W, H), flags=cv2.INTER_LINEAR) for i in images]).astype(np.float32)
        x = ((x - MEAN) / STD).transpose(0, 3, 1, 2)
        P, C = [], []
        for one in x:  # the exported graph has batch size one on some builds
            sx, sy = self.pose.run(None, {self.pose.get_inputs()[0].name: one[None]})
            P.append(np.stack([sx[0].argmax(-1), sy[0].argmax(-1)], -1) / 2.0)
            C.append(np.minimum(sx[0].max(-1), sy[0].max(-1)))
        P = np.stack(P).astype(np.float32)
        return (P - M[:, 2]) / M[[0, 1], [0, 1]], np.stack(C).astype(np.float32)


def read(path, step=1):
    v, out, k = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, f = v.read()
        if not ok:
            return out
        if k % step == 0:
            out.append(f)
        k += 1


if __name__ == "__main__":
    import sys
    import time

    d = Detector(int(os.environ.get("THREADS", 8)))
    f = read(sys.argv[1], 10)
    t = time.time()
    b = d.box(f[0])
    p, c = d.points(f, b)
    print(len(f), "frames", (time.time() - t) / len(f), "s each; box", b, "mean confidence body/face/left/right", *[c[:, s].mean().round(2) for s in (BODY, FACE, LEFT, RIGHT)])
    im = f[len(f) // 2].copy()
    for (x, y), q in zip(p[len(f) // 2], c[len(f) // 2]):
        cv2.circle(im, (int(x), int(y)), 3, (0, 255, 0) if q > 0.5 else (0, 0, 255), -1)
    cv2.imwrite(sys.argv[2], im)
