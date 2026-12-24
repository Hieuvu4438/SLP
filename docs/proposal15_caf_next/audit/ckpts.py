"""Do DTW-JPE and sign recall rank CAF checkpoints the same way? Same clips, lengths and noise. (GPU)"""

import json

import numpy as np
import torch
from common import OUT, ROOT, bundle, forced_frames, load, save, split
from recog import Reader, batched, decode, rates

from methods.chereme_anchor_flow.geometry import KinemaSMPLX
from probes import measure, state

ARMS = {
    "csl": {"v22": "v22/stage4/csl/caf_v22_s4_csl.pt", "detach1": "v23/ablations_csl/abl_detach1.pt", "v23": "v23/stage4/csl/caf_v23_s4_csl.pt"},
    "phoenix": {"v22": "v22/stage4/phoenix/caf_v22_s4_phoenix.pt", "v23": "v23/stage4/phoenix/caf_v23_s4_phoenix.pt"},
}


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(0.20)
    cpu, out = KinemaSMPLX().eval(), {}
    for c, arms in ARMS.items():
        va = split(c)
        free = load(f"{c}_free")
        sub = np.linspace(0, len(va.inputs) - 1, 400, dtype=int)
        d = torch.load(OUT / f"{c}_reader.pt", weights_only=False)
        ix = {g: k for k, g in enumerate(d["vocab"])}
        ref = [[ix.get(g, -1) for g in va.inputs[i]["gloss"].split()] for i in sub]
        for a, f in arms.items():
            b = bundle(ROOT / f)
            step = torch.load(ROOT / f, map_location="cpu", weights_only=False, mmap=True)["step"]
            with forced_frames(b, [len(free[i]) for i in sub]):
                p = b.generate([va.inputs[i] for i in sub])
            save(f"{c}_ck_{a}", sub, p)
            del b
            torch.cuda.empty_cache()
            net = Reader(81, len(ix)).cuda()
            net.load_state_dict(d["state"])
            fk = KinemaSMPLX().cuda().eval()
            r = rates(decode(net, batched(fk, p)), ref)
            m = [measure(state(cpu, x), state(cpu, va.targets[i])) for x, i in zip(p, sub)]
            o = {k: float(np.mean([q[k] for q in m])) for k in ("body", "hand", "body_step", "hand_step", "wrist", "so3", "tip", "amp", "speed")}
            # Clip-level link between geometric error and signs, within one checkpoint
            out[f"{c}/{a}"] = dict(step=int(step), recall=r["recall"], wer=r["wer"], length=r["len_ratio"], **o)
            print(c, a, "step", step, {k: round(float(v), 3) for k, v in out[f"{c}/{a}"].items() if k != "step"}, flush=True)
            del net, fk
    (OUT / "ckpts.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
