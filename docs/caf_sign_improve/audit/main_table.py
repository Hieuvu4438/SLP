"""The comparison table of the three corpora in Markdown, from the rows stored by docs/slp_redesign/audit/final.py. (CPU)

Rows that do not carry the content of the sentence (still pose, a quarter of the real movement, a real clip of another sentence) stand next to
the systems: a column on which one of them wins says nothing about signing.
usage: main_table.py <corpus> <label>[=name shown] ...
"""

import json
import sys

from kit import ROOT

COLUMNS = {
    "length": ("độ dài", 2),
    "body": ("Body", 3),
    "hand": ("Hand", 3),
    "body_step": ("Body / bước (cm)", 2),
    "hand_step": ("Hand / bước (cm)", 2),
    "signs": ("dấu đọc được %", 1),
    "fgd": ("FGD", 1),
    "amp_r": ("biên độ tay phải", 2),
    "pace6": ("nhịp", 2),
}


def main(corpus, *rows):
    stored = json.loads((ROOT / f"final_{corpus}.json").read_text())
    columns = [k for k in COLUMNS if any(k in stored[r.split("=")[0]] for r in rows)]
    print("| Hệ | " + " | ".join(COLUMNS[k][0] for k in columns) + " |")
    print("|---|" + "--:|" * len(columns))
    for r in rows:
        label, _, shown = r.partition("=")
        cells = [f"{stored[label][k]:.{COLUMNS[k][1]}f}".replace(".", ",") if k in stored[label] else "–" for k in columns]
        print(f"| {shown or label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
