#!/usr/bin/env python
"""Sign plans without glosses for a corpus (src/slp/planning): which signs every sentence asks for, and where they lie in the
training clips. No gloss is used, and the test split is not opened: its sentences are planned at inference, from their text.

    python scripts/make_sign_plans.py csl_smplx --out outputs/sign_plans/csl          # learn, write train and validation plans
    python scripts/make_sign_plans.py --use outputs/sign_plans/csl --text texts.txt   # plans of further sentences, one per line

Written to --out: plans.json = {train: {clip: [[sign, start, end], ...]} with borders as fractions of the clip,
unseen: {training sentence: plan of a planner that has not seen it}, val: [plan, ...] in the order of the split};
evidence.json = {training clip: [z, ...]}, how surely every sign of its plan is signed (slp.planning.evidence);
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
from slp.planning.evidence import evidence  # noqa: E402
from slp.planning.sentence import Sentences  # noqa: E402
from slp.utils.seed import set_seed  # noqa: E402


def group_of(source: str, name: str, text: str) -> str:
    """clips that must not be judged by a network that has seen one of them: of one video, one broadcast, one sentence"""
    name = name.split("/")[-1]
    return name[:11] if source == "how2sign" else name.rsplit("-", 1)[0] if source == "phoenix" else text.strip()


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
    p.add_argument("--steps", type=int, default=3000, help="training steps of each of the four networks that judge the evidence")
    p.add_argument("--plans", type=Path, help="file of plans to judge instead of making new ones")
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
    names, texts = [x["name"] for x in train.inputs], [x["text"] for x in train.inputs]
    source, clips = cfg["data"]["source"], features(train.targets, a.device)
    size = [len(m) for m in train.targets]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.plans:
        plans = json.loads(a.plans.read_text(encoding="utf-8"))
    else:
        planner = SignPlanner(LANGUAGE[source], a.device, a.kind, log=say).fit(texts, clips)
        plans = planner.training_plans(names, size)
        plans["val"] = planner([x["text"] for x in val.inputs])  # sentences alone
        planner.save(a.out)
        (a.out / "plans.json").write_text(json.dumps(plans, ensure_ascii=False), encoding="utf-8")
        say(f"{len(plans['train'])} training clips, {len(plans['val'])} validation sentences -> {a.out / 'plans.json'}")
        del planner
    said = [[(g, round(a * k), max(round(a * k) + 1, round(e * k))) for g, a, e in plans["train"][n]] for n, k in zip(names, size)]
    words = Sentences("facebook/mbart-large-cc25", LANGUAGE[source], a.device).vectors(texts)
    z, share = evidence(clips, said, [group_of(source, n, t) for n, t in zip(names, texts)], words, steps=a.steps, seed=a.seed, log=say)
    (a.out / "evidence.json").write_text(json.dumps({n: [round(v, 4) for v in q] for n, q in zip(names, z)}))
    say(f"{100 * share:.0f} % of the signs of the training plans are signed -> {a.out / 'evidence.json'}")


if __name__ == "__main__":
    main()
