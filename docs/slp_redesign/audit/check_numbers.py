"""Every number next to a [citation] in a Vietnamese doc must occur in the reading notes near the same paper.

A mechanical screen only: it finds typing errors, not misreadings. usage: check_numbers.py <doc.md>
"""

import re
import sys
from pathlib import Path

from biblio import R

NOTES = {f.stem: f.read_text().splitlines() for f in sorted(Path("docs/slp_redesign/sources").glob("*.md"))}


def near(name):
    v = R[name]
    keys = [name] + ([v] if isinstance(v, str) else [])
    keys += {"End-to-End token TTS": ["2606.09234"], "Transcription-quality TTS": ["Feng"], "Tight cascade": ["Bahar"], "Generative Hand Modeling": ["GHM"], "Pose evaluation study": ["Jiang"], "Uni-SLTP": ["2608.09045"], "VAE design study": ["Fauré"]}.get(name, [])
    out = []
    for L in NOTES.values():
        hit = [i for i, q in enumerate(L) if any(k in q for k in keys)]
        for i in hit:
            out += L[max(0, i - 3) : i + 45]
    return "\n".join(out)


def nums(s):
    s = re.sub(r"(Bảng|mục|Hình|Bước)\s*[A-Z]*\s*[\dIVX]+[\w.]*(,\s*[A-Z]?\d+\w*)*", " ", s)
    s = re.sub(r"\d{4}\.\d{5}", " ", s)
    out = []
    for m in re.findall(r"(?<![\w])[.,]?\d[\d.,]*", s):
        m = m.strip(".,") if not m.startswith((".", ",")) else m.rstrip(".,")
        m = m.replace(",", ".")
        if re.fullmatch(r"\.?\d+(\.\d+)?", m):
            out.append(m)
    return out


def main(f):
    bad = n = 0
    text = Path(f).read_text().split("## 11.")[0]
    for ln, line in enumerate(text.splitlines(), 1):
        names = [k for k in sorted(R, key=len, reverse=True) if re.search(r"(?<![\w-])" + re.escape(k) + r"(?!\w)", line)]
        if not names:
            continue
        src = "\n".join(near(k) for k in names).replace(",", ".")
        for q in nums(line):
            n += 1
            c = {q, q.lstrip("0"), "0" + q if q.startswith(".") else q, q.rstrip("0") if "." in q else q, q + "0" if "." in q else q}
            if not any(re.search(r"(?<![\d])" + re.escape(k) + r"(?!\d)", src) for k in c):
                bad += 1
                print(ln, q, "|", ", ".join(names)[:60], "|", line.strip()[:130])
    print("numbers", n, "not found", bad)


if __name__ == "__main__":
    main(sys.argv[1])
