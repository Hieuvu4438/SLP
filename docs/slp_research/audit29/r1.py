"""SiCLIP R@1 of MaDiS's release for poses {index: normalised poses} (CPU, venv_siclip, validation, fixed order, batches of 45, as compare_val.py).
usage: r1.py <corpus> <npz> ...      the first is the control"""
import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="10", MKL_NUM_THREADS="10")
sys.path[:0] = [".claude/skills/slp-research/scripts", "."]
import numpy as np
import torch
from compare_val import batch_interval
from lightning_fabric.utilities.device_dtype_mixin import _DeviceDtypeModuleMixin as Lightning
from panel import validation

from configs.experiments.morae_slp import score_ssl_siclip as scorer

c, files = sys.argv[1], [str(Path(f).resolve()) for f in sys.argv[2:]]
root, dev = Path.cwd(), validation(c)
texts = [r["text"] for r in dev.inputs]
source = scorer.load_stats("third_party/SOKE/deps/stats")
cpu = lambda obj, *_a, **_k: obj  # noqa: E731
with patch.object(Lightning, "cuda", cpu), patch.object(torch.nn.Module, "cuda", cpu), patch.object(torch.Tensor, "cuda", cpu):
    try:
        model, size, stats, crop = scorer.load_scorer(c)
    finally:
        os.chdir(root)
    base = None
    for f in files:
        z = np.load(f)
        s = scorer.evaluate(model, size, texts, [z[str(i)] for i in range(len(texts))], source, stats, crop)
        hit = (np.asarray(s["ranks_zero_based"]) == 0).astype(int)
        base = hit if base is None else base
        lo, hi = batch_interval(hit - base, size)
        print(f"  {Path(f).stem:44s} R@1 {100 * hit.mean():.2f}  ({100 * (hit - base).mean():+.2f} [{lo:+.1f}, {hi:+.1f}])", flush=True)
