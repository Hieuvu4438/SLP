import sys
from pathlib import Path
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from configs.experiments.motion_alignment.bidiflow_study import (
    CORPORA,
    build_codec,
    DifferentiableSMPLXFK,
    LatentStandardizer,
    extract_articulated_3d_state,
    load_sign_smplx_split,
    atomic_torch_save,
)
from configs.experiments.motion_alignment.unipropflow_study import _pack_3d_state
from ..core.data import lang_to_id


@torch.no_grad()
def prepare(ds, root, ck):
    cfg = yaml.safe_load(Path(CORPORA[ds]).read_text())
    uc = torch.load(ck, map_location="cpu", weights_only=True)
    codec = build_codec(uc["codec_cfg"]).cuda().eval()
    codec.load_state_dict(uc["codec"])
    scale = LatentStandardizer(dim=96).cuda()
    scale.load_state_dict(uc["standardizer"])
    fk = DifferentiableSMPLXFK().cuda().eval()
    root.mkdir(exist_ok=True, parents=True)
    for tag in ["val", "train"]:
        sp = load_sign_smplx_split(cfg, tag)
        cache = dict(
            stats=uc["standardizer_meta"],
            texts=[x["text"] for x in sp.inputs],
            name=[x["name"] for x in sp.inputs],
            lang=[lang_to_id(src=ds)] * len(sp.inputs),
            y=[],
            state3d=[],
            poses=[],
            observed=[],
        )
        zero = torch.tensor(-sp.targets.mean / sp.targets.std)
        for i in range(0, len(sp.inputs), 16):
            seq = [torch.from_numpy(sp.targets[k]) for k in range(i, min(i + 16, len(sp.inputs)))]
            x = pad_sequence(seq, batch_first=True).cuda()
            mask = (
                torch.arange(x.size(1), device="cuda")[None]
                < torch.tensor(list(map(len, seq)), device="cuda")[:, None]
            )
            enc = codec.encode(x, mask, sample_posterior=False)
            y = scale.transform(enc.mu, enc.token_mask).cpu().half()
            st = (
                _pack_3d_state(extract_articulated_3d_state(*fk.forward_sparse(x[mask], chunk=768)))
                .reshape(-1, 2, 183)
                .mean(1)
                .cpu()
                .half()
            )
            for j, p in enumerate(seq):
                n = len(p) // 2
                cache["y"].append(y[j, :n].clone())
                cache["state3d"].append(st[:n].clone())
                st = st[n:]
                cache["poses"].append(p)
                cache["observed"].append(
                    (p[:, 30:120] != zero[30:120]).reshape(len(p), 2, 45).any(-1).all(-1)
                )
            if i % 800 == 0:
                print(tag, i, flush=True)
        atomic_torch_save(cache, root / f"{tag}.pt")


if __name__ == "__main__":
    prepare(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
