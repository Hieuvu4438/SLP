"""Validation comparison. Run as python -m methods.motion_alignment.sign_binding.render."""

import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from numba import njit
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import SMPLXJoints
from ..bidiflow_llm import BiDiFlowSigner, pack_bidiflow_checkpoint

root = Path("outputs/motion_alignment")
out = root / "bind/render_val"


def prepare():
    out.mkdir(exist_ok=True, parents=True)
    for ds, idx in [("phoenix", 7), ("csl", 14), ("how2sign", 5)]:
        src = root / "bind" / ds / "bind_600_0"
        data = ds + "_smplx" + ("_soke" if ds == "how2sign" else "")
        sp = load_sign_smplx_split(
            yaml.safe_load(Path("configs/data", data + ".yaml").read_text()), "val"
        )
        if ds != "csl":
            bundle = out / (ds + ".pt")
            pack_bidiflow_checkpoint(
                root / "unipropflow/uni_codec_cget.pt", src / "model.pt", bundle
            )
            signer = BiDiFlowSigner(bundle)
        for k, i in enumerate([idx, len(sp.inputs) // 3, 2 * len(sp.inputs) // 3]):
            item = sp.inputs[i]
            if ds == "csl":
                with np.load(src / "val_predictions.npz") as z:
                    pred = z[item["name"]]
            else:
                start = i // 32 * 32
                pred = signer.generate(sp.inputs[start : start + 32], draw=0, batch_size=32)[
                    i - start
                ]
            gt = sp.targets[i]
            print(ds, i, len(gt), len(pred), flush=True)
            np.savez(
                out / f"{ds}_{k + 1}.npz",
                gt=gt,
                pred=pred,
                idx=i,
                name=item["name"],
                text=item["text"],
            )
        if ds != "csl":
            del signer


@njit
def draw(v, faces, colors, w, h, cx, cy, scale):
    image = np.full((h, w, 3), 244, np.uint8)
    zbuf = np.full((h, w), -10.0, np.float32)
    normal = np.zeros_like(v)
    for i, j, k in faces:
        a, b, c = v[j, 0] - v[i, 0], v[j, 1] - v[i, 1], v[j, 2] - v[i, 2]
        d, e, f = v[k, 0] - v[i, 0], v[k, 1] - v[i, 1], v[k, 2] - v[i, 2]
        for q in (i, j, k):
            normal[q, 0] += b * f - c * e
            normal[q, 1] += c * d - a * f
            normal[q, 2] += a * e - b * d
    light = np.empty(len(v), np.float32)
    for q in range(len(v)):
        a, b, c = normal[q]
        length = (a * a + b * b + c * c + 1e-22) ** 0.5
        light[q] = (
            0.47
            + 0.6 * max(0.0, (-0.42 * a + 0.65 * b + 0.63 * c) / length)
            + 0.12 * max(0.0, a / length)
        )
    for n in range(len(faces)):
        i, j, k = faces[n]
        x = (v[i, 0] - cx) * scale + w / 2
        y = (cy - v[i, 1]) * scale + h / 2
        a = (v[j, 0] - v[i, 0]) * scale
        b = (v[i, 1] - v[j, 1]) * scale
        c = (v[k, 0] - v[i, 0]) * scale
        d = (v[i, 1] - v[k, 1]) * scale
        det = a * d - b * c
        if abs(det) < 1e-8:
            continue
        for py in range(max(0, int(y + min(0.0, b, d))), min(h, 1 + int(y + max(0.0, b, d)))):
            for px in range(max(0, int(x + min(0.0, a, c))), min(w, 1 + int(x + max(0.0, a, c)))):
                u = ((px - x) * d - (py - y) * c) / det
                t = ((py - y) * a - (px - x) * b) / det
                s = 1 - u - t
                if min(s, t, u) < -1e-5:
                    continue
                z = v[i, 2] * s + v[j, 2] * u + v[k, 2] * t
                if z <= zbuf[py, px]:
                    continue
                zbuf[py, px] = z
                intensity = light[i] * s + light[j] * u + light[k] * t
                for m in range(3):
                    image[py, px, m] = min(255.0, colors[n, m] * intensity)
    return image


@torch.no_grad()
def mesh(fk, x):
    seq = []
    for chunk in np.array_split(x, 1 + len(x) // 128):
        f = torch.as_tensor(chunk, device=fk.device) * fk.std + fk.mean
        z = torch.zeros(len(f), 3, device=fk.device)
        obj = fk.layer(
            betas=fk.shape.expand(len(f), -1),
            global_orient=z,
            body_pose=torch.cat([z.repeat(1, 11), f[:, :30]], 1),
            left_hand_pose=f[:, 30:75],
            right_hand_pose=f[:, 75:120],
            jaw_pose=f[:, 120:123],
            leye_pose=z,
            reye_pose=z,
            expression=f[:, 123:],
        )
        seq.append((obj.vertices - obj.joints[:, :1]).cpu().numpy())
    return np.concatenate(seq)


def label(im, s, x, y, size=0.6, color=(237, 242, 250)):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def panel(v, faces, seg, accent):
    cols = np.full((len(v), 3), [54, 89, 121], np.float32)
    for key in (
        "head",
        "neck",
        "leftEye",
        "rightEye",
        "rightHand",
        "leftHand",
        "leftHandIndex1",
        "rightHandIndex1",
    ):
        cols[seg[key]] = [226, 166, 116]
    cols[seg["eyeballs"]] = [60, 62, 64]
    img = np.full((900, 720, 3), [20, 35, 54], np.uint8)
    col = cols[faces].mean(1)
    img[68:626, 8:712] = draw(v, faces, col, 704, 558, 0.0, 0.31, 518.0)
    for i, side in enumerate(["right", "left"]):
        idx = seg[side + "Hand"] + seg[side + "HandIndex1"]
        mask = np.zeros(len(v), bool)
        mask[idx] = 1
        sub = mask[faces].any(1)
        x, y, _ = (v[idx].min(0) + v[idx].max(0)) / 2
        offset = 8 + 354 * i
        img[659:889, offset : offset + 350] = draw(v, faces[sub], col[sub], 350, 230, x, y, 875.0)
        label(img, side.upper() + " HAND", offset + 10, 648, 0.48)
    img[64:68, 8:712] = accent
    return img


def render(fk, key):
    ds, num = key.split("_")
    with np.load(out / (key + ".npz")) as z:
        seq = [z["gt"], z["pred"]]
        meta = {k: str(z[k]) for k in ["name", "text", "idx"]}
    fps = 24 if ds == "how2sign" else 25
    frames = max(map(len, seq))
    meta.update(gt=len(seq[0]), pred=len(seq[1]), fps=fps)
    seg = json.loads(
        Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text()
    )
    faces = np.asarray(fk.layer.faces, np.int32)
    vs = [mesh(fk, x) for x in seq]
    stream = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1440x900",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / (key + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    still = [None, None]
    for t in range(frames):
        parts = []
        for j, (v, title, accent) in enumerate(
            zip(
                vs,
                ["GT   /   SMPL-X fit", "Sign Binding   /   step 600"],
                [(81, 217, 189), (255, 173, 75)],
            )
        ):
            if t < len(v):
                still[j] = panel(v[t], faces, seg, accent)
            img = still[j].copy()
            label(img, title, 20, 40, 0.82, accent)
            label(img, ds.upper() + "    VAL " + meta["idx"], 455, 25, 0.5)
            label(
                img,
                f"{min(t + 1, len(v)):03d} / {len(v):03d}" + ("    END" if t >= len(v) else ""),
                455,
                49,
                0.52,
            )
            parts.append(img)
        frame = np.concatenate(parts, axis=1)
        if t == frames // 2:
            cv2.imwrite(str(out / (key + ".jpg")), frame[:, :, ::-1])
        stream.stdin.write(frame.tobytes())
    stream.stdin.close()
    assert stream.wait() == 0
    print(key, meta, flush=True)
    return meta


if __name__ == "__main__":
    if not all(
        (out / f"{ds}_{i}.npz").exists() for ds in ["phoenix", "csl", "how2sign"] for i in (1, 2, 3)
    ):
        prepare()
    fk = SMPLXJoints()
    result = {}
    for i in (1, 2, 3):
        for ds in ("csl", "phoenix", "how2sign"):
            key = f"{ds}_{i}"
            result[key] = render(fk, key)
            (out / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
