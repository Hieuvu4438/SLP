"""Film strips of a panel made by panel.py: rows A, B, reference, the body above both hands in full, a picture every `step` frames.
usage: strips.py <folder in outputs/slp_review> [step=8] [clips ...]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root, step, only = Path("outputs/slp_review") / sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8, sys.argv[3:]
out = root / "strips"
out.mkdir(exist_ok=True)
for v in sorted((root / "blind").glob("*.mp4")):
    if only and v.stem not in only:
        continue
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(v), "-vf", f"select=not(mod(n\\,{step}))", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, 900, 2160, 3)
    blocks = []
    for s in range(0, len(x), 10):
        for p in range(3):
            row = []
            for k in range(s, s + 10):
                if k >= len(x):
                    row.append(np.full((440, 260, 3), 255, np.uint8))
                    continue
                q = x[k][:, 720 * p : 720 * (p + 1)]
                body = Image.fromarray(q[70:626, 150:570]).resize((260, 344), Image.LANCZOS)
                hands = Image.fromarray(q[662:886, 10:710]).resize((260, 96), Image.LANCZOS)
                row.append(np.concatenate([np.asarray(body), np.asarray(hands)]))
            blocks.append(np.concatenate(row, 1))
        blocks.append(np.full((24, blocks[-1].shape[1], 3), 90, np.uint8))
    im = Image.fromarray(np.concatenate(blocks[:-1]))
    im.save(out / f"{v.stem}.jpg", quality=90)
    print(out / f"{v.stem}.jpg", im.size, len(x))
