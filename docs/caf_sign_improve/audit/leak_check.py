"""Do the splits share clips, sentences or motion, and did every learned part see training clips only? (CPU; names, sentences and motion hashes)"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from slp.data.sign_smplx import load_sign_smplx_split

DATA = dict(phoenix="phoenix_smplx", csl="csl_smplx", how2sign="how2sign_smplx_soke")
for c, d in DATA.items():
    cfg = yaml.safe_load(Path(f"configs/data/{d}.yaml").read_text())
    S = {k: load_sign_smplx_split(cfg, k) for k in ("train", "val", "test")}
    names = {k: {x["name"].split("/")[-1] for x in s.inputs} for k, s in S.items()}
    texts = {k: {x["text"].strip() for x in s.inputs} for k, s in S.items()}
    motion = {k: {hashlib.sha1(np.asarray(s.targets[i], np.float32).tobytes()).hexdigest() for i in range(len(s.inputs))} for k, s in S.items()}
    print(f"\n{c}: clips " + ", ".join(f"{k} {len(s.inputs)}" for k, s in S.items()))
    for k in ("val", "test"):
        same = sum(x["text"].strip() in texts["train"] for x in S[k].inputs)
        print(f"  {k} against train: same clip name {len(names[k] & names['train'])}, same motion {len(motion[k] & motion['train'])}, sentence also in train {same} of {len(S[k].inputs)} ({100 * same / len(S[k].inputs):.1f} %)")
    print(f"  val against test: same clip name {len(names['val'] & names['test'])}, same motion {len(motion['val'] & motion['test'])}")
    cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    own = {n.split("/")[-1] for n in cache["names"]}
    plan = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
    used = {n.split("/")[-1] for n in plan["train"]}
    held = names["val"] | names["test"]
    print(f"  latents the network and the prototypes learn from: {len(own)} clips, {len(own & held)} of val or test, {len(own - names['train'])} unknown; clips behind the sign names: {len(used)}, {len(used & held)} of val or test")
    if plan["unseen"]:
        print(f"  sentences of the cross-fitted planners: {len(plan['unseen'])}, {sum(t.strip() not in texts['train'] for t in plan['unseen'])} not in train")
