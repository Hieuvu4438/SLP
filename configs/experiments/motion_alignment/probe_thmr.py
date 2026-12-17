"""CSL-Daily val repeated-text retrieval, matching the protocol in proposal11."""

from collections import defaultdict

import torch
import yaml
from torch.nn import functional as F

from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.teachers.thmr import THMRTeacher
from slp.data.sign_smplx import load_sign_smplx_split


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    fk = DifferentiableSMPLXFK()
    nets = {
        k: THMRTeacher("data/pretrained/thmr", random_init=k == "random")
        for k in ["pretrained", "random"]
    }
    ds = load_sign_smplx_split(yaml.safe_load(open("configs/data/csl_smplx.yaml")), "val")
    groups = defaultdict(dict)
    for i, r in enumerate(ds.inputs):
        groups[r["text"].strip()][r["name"].split("_")[1]] = i
    pairs = [list(g.values()) for g in groups.values() if len(g) == 2]
    feats = defaultdict(list)
    for pair in pairs:
        for idx in pair:
            x = torch.tensor(ds.targets[idx])
            for k, net in nets.items():
                y = net.extract_clip(x, fk)
                assert torch.isfinite(y).all()
                for n in (1, 4):
                    feats[(k, n)].append(F.adaptive_avg_pool1d(y.T[None], n)[0].T.flatten())
    for k, values in feats.items():
        a, b = torch.stack(values)[::2], torch.stack(values)[1::2]
        ranks = []
        for q, g in [(a, b), (b, a)]:
            scores = F.normalize(q - g.mean(0)) @ F.normalize(g - g.mean(0)).T
            ranks.append(1 + (scores > scores.diag()[:, None]).sum(1))
        print(k, len(pairs), [(torch.cat(ranks) <= r).sum().item() for r in (1, 5)])


if __name__ == "__main__":
    main()
