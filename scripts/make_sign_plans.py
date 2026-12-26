#!/usr/bin/env python
"""Sign plans without glosses for a corpus (src/slp/planning): which signs every sentence asks for, and where they lie in the
training clips. No gloss is used, and the test split is not opened: its sentences are planned at inference, from their text.

    python scripts/make_sign_plans.py csl_smplx --out outputs/sign_plans/csl          # learn, write train and validation plans
    python scripts/make_sign_plans.py --use outputs/sign_plans/csl --text texts.txt   # plans of further sentences, one per line

Written to --out: plans.json = {train: {clip: [[sign, start, end], ...]} with borders as fractions of the clip,
unseen: {training sentence: plan of a planner that has not seen it}, val: [plan, ...] in the order of the split};
sign_planner.json (+ planner*.pt) = what new sentences need.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slp.config import load_yaml  # noqa: E402
from slp.data.sign_smplx import load_sign_smplx_split  # noqa: E402
from slp.paths import CONFIGS_DIR  # noqa: E402
from slp.planning import LANGUAGE, SignPlanner, features  # noqa: E402
from slp.utils.seed import set_seed  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", nargs="?", help="dataset name (configs/data/<name>.yaml)")
    p.add_argument("--out", type=Path)
    p.add_argument("--kind", default="auto", choices=["auto", "words", "self"], help="see slp.planning.sign_planner")
    p.add_argument("--use", type=Path, help="folder of a finished planner")
    p.add_argument("--text", type=Path, help="--use: file with one sentence per line")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="only the first training clips, to try the command")
    a = p.parse_args(argv)
    if a.use is None and not (a.data and a.out):
        p.error("a dataset and --out, or --use and --text")
    return a


def main(argv=None) -> None:
    a = parse_args(argv)
    say = lambda s: print(s, flush=True)  # noqa: E731
    if a.use:
        texts = a.text.read_text(encoding="utf-8").splitlines()
        for q in SignPlanner.load(a.use, a.device)(texts):
            say(json.dumps(q, ensure_ascii=False))
        return
    set_seed(a.seed)
    cfg = load_yaml(CONFIGS_DIR / "data" / f"{a.data}.yaml")
    train, val = (load_sign_smplx_split(cfg, part) for part in ("train", "val"))
    if a.limit:
        train = type(train)(train.inputs[: a.limit], [train.targets[i] for i in range(a.limit)])
    texts = [x["text"] for x in train.inputs]
    planner = SignPlanner(LANGUAGE[cfg["data"]["source"]], a.device, a.kind, log=say).fit(texts, features(train.targets, a.device))
    out = planner.training_plans([x["name"] for x in train.inputs], [len(m) for m in train.targets])
    out["val"] = planner([x["text"] for x in val.inputs])  # sentences alone
    planner.save(a.out)
    (a.out / "plans.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    say(f"{len(out['train'])} training clips, {len(out['val'])} validation sentences -> {a.out / 'plans.json'}")


if __name__ == "__main__":
    main()
