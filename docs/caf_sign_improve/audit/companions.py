"""DTW-JPE and its companions from the official module (src/slp/evaluation/metrics.py) on stored validation outputs. (CPU)
usage: companions.py <corpus> <clips or 0> [--movement | --real] <output> ...   (names as in parts.outputs)
--real: only the distance to real motion; "train" = as many real training clips, the best that a perfect generator can expect
Everything is also kept in outputs/caf_improve/companions.jsonl, from which main_table.py reads
All outputs are scored on the clips that they have in common. "other signer" = the clip of another person who signs the same sentence:
what a human gets on these measures, on the sentences that two people signed."""

import json
import sys

import numpy as np
from common import split
from parts import outputs

from slp.evaluation import evaluate

NAMES = ["soke_dtw_jpe_body", "soke_dtw_jpe_hand", "length_ratio", "wrist_range_left", "wrist_range_right", "wrist_range_inside_left", "wrist_range_inside_right", "part_error_arms", "part_error_palms", "part_error_fingers", "part_error_all", "nearness_body", "nearness_arms", "nearness_hands"]
REAL = ["real_distance_arms", "real_distance_fingers"]
MOVE = ["wrist_range_inside_left", "wrist_range_inside_right", "movement_wrists", "movement_fingers", "grid_locked_arms", "grid_locked_palms", "grid_locked_fingers"]
c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
if names[0] == "--movement":  # only how far they move within a sign and whether they beat time with the frame grid; fast
    NAMES, names = MOVE, names[1:]
elif names[0] == "--real":
    NAMES, names = REAL, names[1:]
else:
    NAMES += [k for k in MOVE + REAL if k not in NAMES]
va = split(c)
Z = {n: outputs(c, n, va) for n in names if n != "train"}
ids = sorted(set.intersection(*[set(z) for z in Z.values()]))
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
real = [np.asarray(va.targets[i], np.float32) for i in ids]
if "train" in names:
    tr = split(c, "train").targets
    Z["train"] = dict(zip(ids, (tr[k] for k in np.random.default_rng(0).permutation(len(tr))[: len(ids)])))
for n in names:
    r = evaluate([np.asarray(Z[n][i], np.float32) for i in ids], real, NAMES)
    print(f"{c} {n:28s} {len(ids)} clips  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    with open("outputs/caf_improve/companions.jsonl", "a") as f:
        f.write(json.dumps(dict(corpus=c, name=n, clips=len(ids), **{k: round(float(v), 5) for k, v in r.items()})) + "\n")
