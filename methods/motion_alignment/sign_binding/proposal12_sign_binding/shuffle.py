"""How2Sign val R@1 sensitivity to changes in candidate batches. MaDiS environment."""

from pathlib import Path
import json
import numpy as np
import torch
from configs.experiments.morae_slp import score_ssl_siclip as scorer
from slp.data.sign_smplx import load_stats

root = Path("outputs/motion_alignment/proposal12_val/control_how2sign").resolve()
out = Path(__file__).resolve().with_name("shuffle.json")
manifest = json.loads((root / "manifest.json").read_text())
assert manifest["split"] == "val" and len(manifest["ids"]) == 1722
source = load_stats(Path("third_party/SOKE/deps/stats"))
torch.set_num_threads(2)
model, batch, stats, crop = scorer.load_scorer("how2sign")
results = {}
for arm in ["B", "B_freeze"]:
    with np.load(root / arm / "predictions.npz") as z:
        rows = [z[k] for k in manifest["ids"]]
    results[arm] = {}
    for seed in [7, 17, 27]:
        order = np.random.default_rng(seed).permutation(len(rows))
        score = scorer.evaluate(
            model,
            batch,
            [manifest["texts"][i] for i in order],
            [rows[i] for i in order],
            source,
            stats,
            crop,
        )
        print(arm, seed, score["recall"], flush=True)
        results[arm][seed] = score["recall"]
        out.write_text(json.dumps(results, indent=2))
