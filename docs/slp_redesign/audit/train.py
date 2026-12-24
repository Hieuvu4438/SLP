"""scripts/run.py as a line of the job queue. The scores come from the same function as always, but several clips at a time.

usage: train.py [--snapshots 4000,6000] --method plan_render_refine --data phoenix_smplx --name prr_main --seeds 0 ...
snapshots: the averaged weights of the refiner after these steps go to outputs/slp_redesign/ckpt/<name>_refiner<step>.pt
"""

import os
import runpy
import sys

import numpy as np


def some(preds, targets, path_normalized):
    from slp.evaluation.metrics import soke_protocol_scores

    return soke_protocol_scores(preds, targets, path_normalized=path_normalized)


def spread_over_clips(workers=8, size=16):
    """slp.evaluation.metrics.soke_protocol_scores on `workers` processor cores; every clip is scored by the original function"""
    from joblib import Parallel, delayed

    import slp.evaluation.metrics as E

    kept = {}

    def scores(preds, targets, *, path_normalized=False):
        key = id(preds), id(targets), path_normalized
        if key not in kept or kept[key][0] is not preds or kept[key][1] is not targets:
            gpu, os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES"), ""  # for the workers
            parts = [range(s, min(s + size, len(preds))) for s in range(0, len(preds), size)]  # targets may support integer indexing only
            out = Parallel(workers, inner_max_num_threads=1)(delayed(some)([np.asarray(preds[i]) for i in p], [np.asarray(targets[i]) for i in p], path_normalized) for p in parts)
            if gpu is None:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu
            kept.clear()
            kept[key] = preds, targets, {k: np.concatenate([o[k] for o in out]) for k in out[0]}
        return kept[key][2]

    E.soke_protocol_scores = scores


if __name__ == "__main__":
    if "--snapshots" in sys.argv:
        import torch

        import methods.plan_render_refine.method as M

        i = sys.argv.index("--snapshots")
        steps, name, own = {int(k) for k in sys.argv[i + 1].split(",")}, sys.argv[sys.argv.index("--name") + 1], M.ema_update
        del sys.argv[i : i + 2]

        def watched(ema, net, it):
            own(ema, net, it)
            if it in steps and isinstance(ema, M.Refiner):
                torch.save(ema.state_dict(), f"outputs/slp_redesign/ckpt/{name}_refiner{it}.pt")

        M.ema_update = watched
    spread_over_clips()
    runpy.run_path("scripts/run.py", run_name="__main__")
