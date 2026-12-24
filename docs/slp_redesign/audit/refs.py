"""Titles of the locally stored papers, read from the files themselves (largest type on page 1, or the HTML title).

usage: python -I refs.py <papers root> <output json>
"""

import html
import json
import re
import sys
from pathlib import Path


def from_pdf(f):
    import pymupdf

    d = pymupdf.open(f)
    spans = []
    for b in d[0].get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            if abs(ln["dir"][0]) < 0.9:  # the arXiv stamp runs vertically
                continue
            for s in ln["spans"]:
                if s["text"].strip():
                    spans.append((round(s["size"], 1), ln["bbox"][1], s["text"].strip()))
    if not spans:
        return ""
    top = [s for s in spans if len(s[2]) > 1]
    big = max(s[0] for s in top)
    t = " ".join(s[2] for s in top if s[0] >= big - 0.6)
    return re.sub(r"\s+", " ", t)[:220]


def from_html(f):
    s = Path(f).read_text(errors="ignore")
    for pat in (r'name="citation_title"\s+content="([^"]+)"', r'<h1[^>]*class="ltx_title[^"]*"[^>]*>(.*?)</h1>', r"<title>(.*?)</title>"):
        m = re.search(pat, s, re.S | re.I)
        if m:
            return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))).strip()[:220]
    return ""


def main(root, out):
    r = {}
    for d in sorted(Path(root).glob("[A-E]/*")):
        if not d.is_dir():
            continue
        t = ""
        for f in sorted(d.glob("*.html")):
            t = t or from_html(f)
        for f in sorted(d.glob("*.pdf")):
            t = t if len(t) > 12 and "arxiv" not in t.lower()[:12] else from_pdf(f)
        if t:
            r.setdefault(d.name, t)
    Path(out).write_text(json.dumps(r, indent=0, ensure_ascii=False))
    print(len(r), "titles")


if __name__ == "__main__":
    main(*sys.argv[1:])
