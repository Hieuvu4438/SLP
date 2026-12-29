"""Every stored validation run of the branch on the two main distances, best first. Reads metrics.json only.

usage: all_runs.py [top]
"""
import json
import sys
from pathlib import Path

import yaml

top = int(sys.argv[1]) if len(sys.argv) > 1 else 25
rows = {}
for m in Path("outputs/runs").glob("**/metrics.json"):
    try:
        s = json.loads(m.read_text())
        cfg = yaml.safe_load((m.parent / "config.yaml").read_text())
    except Exception:
        continue
    b, h = s.get("soke_dtw_jpe_body"), s.get("soke_dtw_jpe_hand")
    d = str(cfg.get("data", {}).get("name") or cfg.get("data", {}).get("root") or "")
    split = str(cfg.get("split") or s.get("split") or "")
    if b is None or h is None:
        continue
    rows.setdefault(d, []).append((b, h, s.get("length_ratio"), s.get("n_samples") or s.get("num_samples"), split, str(m.parent)[len("outputs/runs/"):]))
for d, r in sorted(rows.items()):
    r.sort(key=lambda t: t[0] / 4.7 + t[1] / 6.2)
    print(f"\n== {d}: {len(r)} runs")
    for t in r[:top]:
        print("  %.3f %.3f  len %s n %s %s  %s" % (t[0], t[1], t[2], t[3], t[4], t[5]))
