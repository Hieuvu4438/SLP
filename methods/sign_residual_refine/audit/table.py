"""The main validation table from stored scores, mean ± deviation over the training seeds, every seed shown below. (CPU, seconds)

Nothing is computed here: DTW-JPE and its companions come from the official evaluator (outputs/caf_improve/companions.jsonl), signs read from
outputs/slp_redesign/scores.jsonl, FGD from outputs/slp_redesign/lively_<corpus>.json, choice among 8 sentences and BLEU-4 from the logs of
outputs/residual/content.py. A seed that was not run is missing, never filled in.
usage: table.py [file.md]
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

CLIPS = dict(phoenix=519, csl=1077, how2sign=1722)
TITLE = dict(phoenix="PHOENIX-2014T", csl="CSL-Daily", how2sign="How2Sign")
ROWS = {
    "MaDiS, đầu ra phát hành": dict(phoenix=["MaDiS"], csl=["MaDiS"], how2sign=["MaDiS"]),
    "SignNMFlow, ta chạy lại": dict(phoenix=["SignNMFlow"], csl=["SignNMFlow"], how2sign=["SignNMFlow"]),
    "Residual": dict(phoenix=["caf:own_residual", "caf:own_residual_s1", "caf:t4_residual_s2"], csl=["caf:own_residual", "caf:t4_residual_s1", "caf:t4_residual_s2"], how2sign=["caf:own_residual", "caf:t4_residual_s1", "caf:t4_residual_s2"]),
    "Ứng viên": dict(phoenix=["caf:t7_cand_s0", "caf:t8_even_s1", "caf:t7_cand_s2"], csl=["caf:t8_even_s0", "caf:t7_cand_s1", "caf:t7_cand_s2"], how2sign=["caf:t7_cand_s0", "caf:t8_even_s1", "caf:t7_cand_s2"]),
}
COLUMNS = [("Body", "soke_dtw_jpe_body", 3), ("Hand", "soke_dtw_jpe_hand", 3), ("Độ dài", "length_ratio", 3), ("Sai số mỗi bước ghép", "part_error_all", 3), ("Ký hiệu đọc được %, bộ đọc 1", "judge", 1), ("bộ đọc 2", "reader", 1), ("Chọn đúng câu, MRR", "mrr", 3),
           ("Bàn tay: câu mình / câu khác", "nearness_hands", 1), ("FGD, bộ đọc 1", "fgd_judge", 0), ("bộ đọc 2", "fgd_reader", 0), ("Xa động tác thật, ngón, cm", "real_distance_fingers", 2),
           ("Cử động trong ký hiệu, ngón", "movement_fingers", 2), ("Theo lưới 16 khung, ngón %", "grid_locked_fingers", 1)]


def lines(path):
    return map(json.loads, Path(path).read_text().splitlines())


def stored():
    out: dict = {}
    for r in lines("outputs/caf_improve/companions.jsonl"):  # a later line replaces an earlier one
        if r["clips"] >= CLIPS[r["corpus"]] - 5:  # MaDiS published no motion for five clips of How2Sign
            out.setdefault((r["corpus"], r["name"]), {}).update(r)
    for r in lines("outputs/slp_redesign/scores.jsonl"):
        k = (r["corpus"], r["name"].removeprefix("cmp_"))
        if k in out:
            out[k].update({q: r[q] for q in ("judge", "reader") if q in r and r["corpus"] != "how2sign"})  # no reader has learned the signs of How2Sign
    for c in CLIPS:
        for n, r in json.loads(Path(f"outputs/slp_redesign/lively_{c}.json").read_text()).items():
            if (c, n) in out:
                out[c, n].update({q: r[q] for q in ("fgd_judge", "fgd_reader")})
    for f in sorted(Path("outputs/residual/logs").glob("content_*.log"), key=lambda p: p.stat().st_mtime):
        c = None
        for t in f.read_text(errors="ignore").splitlines():
            if m := re.match(r"(\w+): \d+ groups of", t):
                c = m[1]
            elif (m := re.match(r"\s+(\S+)\s+MRR ([\d.]+)", t)) and (c, m[1]) in out:
                out[c, m[1]]["mrr"] = float(m[2])
    return out


def main(target=None):
    have, text = stored(), []
    show = lambda v, d: "–" if v is None else f"{v:.{d}f}".replace(".", ",")  # noqa: E731
    for c in CLIPS:
        columns = [q for q in COLUMNS if any(q[1] in have.get((c, n), {}) for row in ROWS.values() for n in row[c])]
        text += [f"### {TITLE[c]}, validation, độ dài tự đoán", "", "| | hạt | " + " | ".join(q[0] for q in columns) + " |", "|---|---:|" + "---:|" * len(columns)]
        seeds = []
        for who, row in ROWS.items():
            got = [have[c, n] for n in row[c] if (c, n) in have]
            cells = []
            for _, k, d in columns:
                v = [r[k] for r in got if k in r]
                cells.append("–" if not v else show(np.mean(v), d) + (f" ± {show(np.std(v, ddof=1), d)}" if len(v) > 1 else "") + (f" ({len(v)} hạt)" if len(v) != len(got) else ""))
            text.append(f"| {who} | {len(got)} | " + " | ".join(cells) + " |")
            seeds += [f"| {who}, hạt {i} | " + " | ".join(show(have.get((c, n), {}).get(k), d) for _, k, d in columns) + " |" for i, n in enumerate(row[c]) if len(row[c]) > 1]
        text += ["", "Từng hạt:", "", "| | " + " | ".join(q[0] for q in columns) + " |", "|---|" + "---:|" * len(columns), *seeds, ""]
    text = "\n".join(text)
    print(text)
    if target:
        Path(target).write_text("# Bảng chính, validation\n\nTệp do `audit/table.py` tạo, không sửa tay. Ô “–” là chưa có số.\n\n" + text)


if __name__ == "__main__":
    main(*sys.argv[1:])
