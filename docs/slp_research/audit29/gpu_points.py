"""Joints of many motions on the GPU, as kin.points gives them (checked to 1e-4 m)."""
import kit
import numpy as np
import torch

FK = None


@torch.no_grad()
def joints(x, step=4096):
    """[T, 133] normalised poses -> body [T, 12, 3], hands [T, 2, 21, 3]"""
    global FK
    FK = FK or kit.fk_model("cuda")
    out = [kit.joints(FK, torch.as_tensor(x[s:s + step], device="cuda").float()) for s in range(0, len(x), step)]
    return torch.cat([a.float().cpu() for a, _ in out]).numpy(), torch.cat([b.float().cpu() for _, b in out]).numpy()
