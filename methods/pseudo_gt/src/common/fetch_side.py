"""Take single clips out of the public How2Sign side-view archive without downloading all of it (the server answers range requests).

usage: fetch_side.py list                          write the table of contents
       fetch_side.py get <source videos> <clips>  fetch up to that many clips of each of that many source videos (fixed random order), training split
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import io
import json
import struct
import subprocess
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, corpus  # noqa: E402

URL = "https://drive.usercontent.google.com/download?id=1oiw861NGp4CKKFO3iuHGSCgTyQ-DXHW7&export=download&confirm=t"
TOC, CLIPS = OUT / "h2s_side/train_contents.json", OUT / "h2s_side/clips_train"


def span(a, b):
    for _ in range(6):
        r = subprocess.run(["curl", "-s", "--fail", "-r", f"{a}-{b}", URL], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a + 1:
            return r.stdout
    raise OSError(f"range {a}-{b} failed")


def size():
    h = subprocess.run(["curl", "-s", "-D", "-", "-o", "/dev/null", "-r", "0-0", URL], capture_output=True, text=True).stdout
    return int([v for v in h.splitlines() if v.lower().startswith("content-range")][0].split("/")[-1])


class Remote(io.RawIOBase):
    """a read-only file over range requests, enough for zipfile to find its directory"""

    def __init__(self):
        self.n, self.at = size(), 0
        self.tail_from = max(0, self.n - (16 << 20))
        self.tail = span(self.tail_from, self.n - 1)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, o, w=0):
        self.at = [o, self.at + o, self.n + o][w]
        return self.at

    def read(self, k=-1):
        k = self.n - self.at if k < 0 else min(k, self.n - self.at)
        if k <= 0:
            return b""
        out = self.tail[self.at - self.tail_from :][:k] if self.at >= self.tail_from else span(self.at, self.at + k - 1)
        self.at += len(out)
        return out


def clip(e):
    """one member: local header, then the data"""
    name, offset, packed, method, crc = e
    to = CLIPS / Path(name).name
    if to.exists():
        return 0
    raw = span(offset, offset + 30 + 512 + packed)
    assert raw[:4] == b"PK\x03\x04"
    a, b = struct.unpack("<HH", raw[26:30])
    d = raw[30 + a + b :][:packed]
    d = zlib.decompress(d, -15) if method == 8 else d
    assert zlib.crc32(d) == crc, name
    tmp = to.with_suffix(".part")
    tmp.write_bytes(d)
    tmp.rename(to)
    return len(d)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        z = zipfile.ZipFile(Remote())
        rows = [(i.filename, i.header_offset, i.compress_size, i.compress_type, i.CRC) for i in z.infolist() if i.filename.endswith(".mp4") and "__MACOSX" not in i.filename]
        TOC.write_text(json.dumps(rows))
        print(len(rows), "clips", round(sum(r[2] for r in rows) / 1e9, 1), "GB; first", rows[:2])
    else:
        rows = {Path(r[0]).name.replace("rgb_side", "rgb_front")[:-4]: r for r in json.loads(TOC.read_text())}
        by = {}
        for c in corpus("how2sign", "train"):
            if c["name"] in rows and c["video"].exists():
                by.setdefault(c["signer"], []).append(c["name"])
        films = sorted(by)
        films = [films[i] for i in np.random.default_rng(0).permutation(len(films))[: int(sys.argv[2])]]
        most = int(sys.argv[3])
        want = [rows[n] for f in films for n in np.random.default_rng(1).permutation(by[f])[:most]]
        CLIPS.mkdir(parents=True, exist_ok=True)
        print(len(by), "source videos with both cameras;", len(films), "chosen,", len(want), "clips", round(sum(w[2] for w in want) / 1e9, 2), "GB", flush=True)
        got = 0
        with ThreadPoolExecutor(12) as pool:
            for k, n in enumerate(pool.map(clip, want), 1):
                got += n
                if k % 500 == 0:
                    print(k, "clips", round(got / 1e9, 2), "GB", flush=True)
        print("done", len(want), round(got / 1e9, 2), "GB", flush=True)
