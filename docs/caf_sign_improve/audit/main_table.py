"""One table with every measure that has been taken of some outputs (validation), in Markdown. Nothing is measured here: the numbers come
from companions.jsonl (official metrics), scores.jsonl (sign recall by geometry and by the reader), lively_<corpus>.json (Frechet
distance in the reader's features), siclip_<corpus>.json (SiCLIP R@1, MaDiS's release) and bt_choice (mean reciprocal rank of the right
sentence for Uni-Sign, a translator that is not ours). "–" = not measured yet; a number in brackets: the clips, if not all.
usage: main_table.py <corpus> <output>[::label] ...      names as in parts.outputs"""

import json
import sys
from pathlib import Path

COLUMNS = (
    ("Body ↓", "soke_dtw_jpe_body", 3), ("Hand ↓", "soke_dtw_jpe_hand", 3), ("length", "length_ratio", 3), ("amplitude inside the clip L/R", ("wrist_range_inside_left", "wrist_range_inside_right"), 2),
    ("part errors ↓", "part_error_all", 3), ("nearness arms/hands ↓", ("nearness_arms", "nearness_hands"), 1), ("signs geometry/reader % ↑", ("judge", "reader"), 1),
    ("SiCLIP R@1 ↑", "siclip", 1), ("Uni-Sign MRR ↑", "choice", 3), ("movement wrists/fingers", ("movement_wrists", "movement_fingers"), 2),
    ("beat % ↓", ("grid_locked_arms", "grid_locked_palms", "grid_locked_fingers"), 1), ("to real arms/fingers cm ↓", ("real_distance_arms", "real_distance_fingers"), 2), ("FGD ↓", "fgd_judge", 1),
)


ALL = dict(phoenix=519, csl=1077, how2sign=1717)


def gather(c: str, name: str) -> dict[str, tuple[float, int]]:
    """{measure: (value, clips)}; of several measurements the one on most clips, of these the latest"""
    out: dict[str, tuple[float, int]] = {}

    def put(k, v, n):
        if v is not None and v == v and n >= out.get(k, (0, 0))[1]:
            out[k] = float(v), n

    short = name.removeprefix("caf:")
    for line in open("outputs/slp_redesign/scores.jsonl"):
        r = json.loads(line)
        if r["corpus"] == c and r["name"] in (short, f"sys_{name}"):
            for k in ("judge", "reader"):
                put(k, r.get(k), ALL[c])
            for k, q in (("soke_dtw_jpe_body", "body"), ("soke_dtw_jpe_hand", "hand"), ("length_ratio", "length"), ("wrist_range_left", "amp_l"), ("wrist_range_right", "amp_r")):
                put(k, r.get(q), ALL[c])  # the fast scorer; official numbers on all clips take its place below
    for line in open("outputs/caf_improve/companions.jsonl"):
        r = json.loads(line)
        if r["corpus"] == c and r["name"] == name:
            for k, v in r.items():
                if k not in ("corpus", "name", "clips"):
                    put(k, v, r["clips"])
    for f, keys in ((f"outputs/slp_redesign/lively_{c}.json", dict(fgd_judge="fgd_judge", fgd_reader="fgd_reader")), (f"outputs/slp_redesign/siclip_{c}.json", dict(siclip="release"))):
        r = json.loads(Path(f).read_text()).get(name) if Path(f).exists() else None
        for k, q in keys.items() if r else ():
            put(k, r.get(q), r["n"])
    f = Path(f"outputs/caf_improve/report/bt_choice_{c}{'_hard' * (c == 'csl')}.npz")
    if f.exists():
        import numpy as np

        z = np.load(f, allow_pickle=True)
        for k in (name, short):
            if k in z.files:  # ranks
                put("choice", (1 / z[k]).mean(), ALL[c])
    return out


if __name__ == "__main__":
    c, *names = sys.argv[1:]
    rows = {a.split("::")[-1]: gather(c, a.split("::")[0]) for a in names}
    shown = [q for q in COLUMNS if any((q[1] if isinstance(q[1], str) else q[1][0]) in r for r in rows.values())]
    print(f"| {c} | " + " | ".join(h for h, *_ in shown) + " |\n|---|" + "---:|" * len(shown))
    for label, r in rows.items():
        cells = []
        for _, keys, digits in shown:
            got = [r.get(k) for k in ((keys,) if isinstance(keys, str) else keys)]
            text = "/".join("–" if g is None else f"{g[0]:.{digits}f}" for g in got) if any(got) else "–"
            few = {g[1] for g in got if g and g[1] < 0.99 * ALL[c]}
            cells.append(text + (f" ({min(few)})" if few else ""))
        print(f"| {label} | " + " | ".join(cells) + " |")
