"""Cross-check aggregated validation results against existing baseline reports, without reading test."""

import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import torch
from geometry import HERE, DATA, CACHE, BASE, archive


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def commit(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


manifest = dict(
    commits={name: commit(name) for name in [".", "third_party/MaDiS", "third_party/SOKE"]},
    torch=torch.__version__,
    numpy=np.__version__,
    gpu=torch.cuda.get_device_name(0),
    corpora={},
)
files = [BASE / "unipropflow/uni_codec_cget.pt", Path("third_party/MaDiS/hf_assets/siclip.ckpt")]
for ds, (_, n, key) in DATA.items():
    folder = BASE / "bidiflow_llm" / ds
    files.append(folder / f"bidiflow_qwen_{key}.pt")
    keyfile = (
        "csl_bidis2v2" if ds == "csl" else ("h2s_bidis2" if ds == "how2sign" else "phoenix_bidis2")
    )
    report = read(folder / f"{keyfile}_s4_cfg10_val_metrics.json")
    a = read(HERE / f"{ds}.json")
    assert a["n"] == n
    refs = read(CACHE / f"control_{ds}/manifest.json")
    assert len(set(refs["ids"])) == n and refs["split"] == "val"
    for arm in ["A4", "P5", "B"]:
        p = archive(ds, arm)
        files.append(p)
        with np.load(p) as z:
            assert set(z.files) == set(refs["ids"])
        arr = np.load(CACHE / f"{ds}_{arm}_audit.npy")
        assert arr.shape == (n, 21) and np.isfinite(arr).all()
        assert (arr[:, 4] >= arr[:, 5]).all()
        np.testing.assert_allclose(arr.mean(0), a["arms"][arm]["mean"])
    b = a["arms"]["B"]["mean"]
    delta = np.array(
        [
            b[15] - report["soke_dtw_jpe_body"],
            b[18] - report["soke_dtw_jpe_hand"],
            read(HERE / "retrieval.json")[ds]["scores"]["B"]["R@1"] - report["R@1"],
        ]
    )
    assert abs(delta).max() < 1e-5
    check = read(HERE / "mask_audit.json")[ds]
    assert check["reverse_motion_maxdiff"][0] < 1e-4 and check["diagonal_maxdiff"] < 1e-5
    manifest["corpora"][ds] = dict(
        n=n,
        ids_hash=hashlib.sha256(json.dumps(refs["ids"]).encode()).hexdigest(),
        body_hand_R1_diff_vs_archived_val=delta.tolist(),
    )
manifest["sha256"] = {str(p): sha(p) for p in files}
(HERE / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(manifest["corpora"])
