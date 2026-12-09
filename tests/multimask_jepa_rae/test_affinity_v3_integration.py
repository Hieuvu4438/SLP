"""Integration: the real AffinityTrainer, SMPL-X geometry and v2 optimizer on synthetic clips.

Runs the real code paths of the affinity_v3 objectives (no stubs except the frozen mBART text
features, replaced by fixed random token features): SSL with PCGrad, the Method A MAE stage and
its gradient meter, and the Method B pose-space flow stage with the frozen-teacher regularizer,
each through ``StudyTrainer.optimize`` (resume state, snapshots, gradient clipping, EMA).
Tiny widths, CPU, two updates; skipped when the pinned SOKE SMPL-X assets are absent.
"""

import copy
import json

import numpy as np
import pytest
import torch
import yaml

from methods.multimask_jepa_rae.data import collate
from methods.multimask_jepa_rae.soke_eval import SOKE_ROOT

ASSETS = SOKE_ROOT / "deps"
pytestmark = pytest.mark.skipif(not (ASSETS / "smpl_models" / "smplx").exists(),
                                reason="pinned SOKE SMPL-X assets not available")


def _hp():
    from methods.multimask_jepa_rae.affinity_v3 import study
    from methods.multimask_jepa_rae.v2.study import merge

    cfg = study.config(None)
    hp = yaml.safe_load((study.ROOT.parent / "config.yaml").read_text())["method"]
    hp = merge(hp, cfg["method"])
    hp |= {"device": "cpu", "precision": "fp32", "clips_per_update": 4,
           "smplx_dir": str(ASSETS / "smpl_models"), "soke_stats": str(ASSETS / "stats")}
    hp["encoder"] = dict(width=16, heads=4, local_blocks=1, global_blocks=1, dropout=0.)
    hp["predictor"] = dict(width=16, heads=4, blocks=1, dropout=0.)
    hp["codec"] = dict(latent_dim=8, compressor_heads=2,
                       decoder=dict(width=16, heads=4, local_blocks=1, global_blocks=1,
                                    dropout=0.))
    hp["flow"] |= dict(width=32, depth=1, heads=4, dropout=0., rotary_time=True)
    hp["v2"] = {"study": "integration", "part_matched_R": False}
    hp["affinity_v3"] = {"extension_options": cfg["extensions"]["options"]}
    for opts in hp["stages"].values():
        opts |= {"steps": 10, "warmup": 1}
    return hp


def _clips(n=6, seed=0):
    from slp import geometry as so3

    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        t = 24 + 4 * (i % 3)
        rot = so3.matrix_to_6d(so3.rotation_6d_to_matrix(torch.randn(t, 40, 6, generator=g)))
        a = torch.ones(t, 40, dtype=torch.bool)
        a[3:6, 12] = False
        item = {"v2_key": f"phoenix/syn{i}", "crop_offset": 0, "nominal_fps": 25.,
                "source_fps": 25., "indices": np.arange(t), "src": "phoenix",
                "text": f"caption {i}"}
        out.append((rot, a, item))
    return out


class Source:
    """Minimal ``v2.data.Source`` interface used by ``optimize`` and ``latent_cache``."""

    def __init__(self, rows, patch):
        self.rows, self.patch = rows, patch
        self.lookup = {r[2]["v2_key"]: r for r in rows}

    def update(self, seed, step, count, *, metadata_only=False):
        for half in range(0, count, 2):
            batch = []
            for j in range(2):
                x, a, item = self.rows[(step * count + half + j) % len(self.rows)]
                batch.append((x, a, item | {"draw": (step, half + j)}))
            yield collate(batch, self.patch)

    def sequential(self, clips, **_):
        for i in range(0, len(clips), 2):
            yield collate([self.lookup[c.key] for c in clips[i:i + 2]], self.patch)


@pytest.fixture(scope="module")
def trainer(tmp_path_factory):
    from methods.multimask_jepa_rae.affinity_v3 import families, study

    t = study.AffinityTrainer(_hp(), tmp_path_factory.mktemp("run"), 17)
    t.r_bank = {"R": {"2": [[.12, 10, 75, 120]]}}
    t.audit = {"banks": t.r_bank, "thresholds": {}}
    t.extension_options = {}
    t.families = families
    return t


def _params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _changed(before, model, prefix=""):
    return any(not torch.equal(before[n], p) for n, p in model.named_parameters()
               if n.startswith(prefix))


def test_ssl_with_pcgrad_runs_through_the_real_optimizer(trainer, tmp_path):
    from methods.multimask_jepa_rae.v2.optimize import initialize

    t = trainer
    source = Source(_clips(), t.hp["patch"])
    weights = t.families.equal_mixture(("H", "T"))
    model = initialize(17, t.learner)
    before = _params(model)
    teacher = copy.deepcopy(model.teacher.state_dict())
    t.intervention = {"kind": "pcgrad"}
    try:
        snap = t.optimize("SSL", model, source, 2, t.hp["stages"]["c1"], tmp_path / "ssl",
                          {"test": "pcgrad"}, seed_offset=0, weights=weights, snapshots=[2],
                          checkpoint_every=1)
    finally:
        t.intervention = None
    assert snap.exists() and _changed(before, model, "online.")
    assert any(not torch.equal(teacher[k], v) for k, v in model.teacher.state_dict().items())
    log = [json.loads(line) for line in (tmp_path / "ssl" / "updates.jsonl").read_text()
           .splitlines()]
    assert len(log) == 2 and all(np.isfinite(r["train"]["loss"]) for r in log)


def test_mae_stage_trains_encoder_and_meter_measures_clean_and_masked(trainer, tmp_path):
    from methods.multimask_jepa_rae.affinity_v3 import measure, tracks
    from methods.multimask_jepa_rae.v2.optimize import initialize

    t = trainer
    source = Source(_clips(seed=1), t.hp["patch"])
    model = initialize(17, lambda: tracks.MAECodec(t.encoder(), t.geometry.distances,
                                                   **t.hp["codec"]))
    before = _params(model)
    snap = t.optimize("MAE", model, source, 2, t.hp["stages"]["c1"], tmp_path / "mae",
                      {"test": "mae"}, seed_offset=0,
                      weights=t.families.equal_mixture(("J", "T")), snapshots=[2],
                      checkpoint_every=1)
    assert snap.exists() and _changed(before, model, "encoder.")  # E is trainable in Method A
    assert _changed(before, model, "decoder.") and _changed(before, model, "compressor.")
    model.eval()
    model.zero_grad(set_to_none=True)
    meter = measure.MAEMeter(t, model, ("J", "T"), eta=1e-2, seed=17,
                             sample_options={"bank": t.r_bank})
    rows = _clips(4, seed=2)
    with measure.frozen_measurement(model):
        record, _ = meter.observe({"step": 2, "batch": 0, "draw": 0},
                                  collate(rows[:2], 2), collate(rows[2:], 2))
    K = np.asarray(record["K"], dtype=float)
    assert record["families"] == ["clean", "J", "T"] and np.isfinite(K).all()
    assert np.all(np.diag(K) > 0)  # real geometry loss gives nonzero encoder gradients


def test_pose_flow_with_frozen_teacher_runs_and_never_updates_the_teacher(trainer, tmp_path):
    from types import SimpleNamespace

    from methods.multimask_jepa_rae.affinity_v3 import tracks
    from methods.multimask_jepa_rae.flow import LatentFlow
    from methods.multimask_jepa_rae.v2.optimize import initialize

    t = trainer
    rows = _clips(seed=3)
    source = Source(rows, t.hp["patch"])
    clips = [SimpleNamespace(key=r[2]["v2_key"]) for r in rows]
    codec = tracks.PoseCodec(t.hp["patch"])
    latents = t.latent_cache(codec, source, clips[:4], clips[4:], tmp_path / "latents.pt",
                             {"codec": "pose"})
    assert latents["phoenix/syn0"][0].shape[-2:] == (3, 180)
    g = torch.Generator().manual_seed(0)
    for r in rows:  # fixed text features stand in for the frozen mBART encoder
        t.text_cache[r[2]["v2_key"]] = (torch.randn(5, 16, generator=g), 0)
    t.codec = codec
    teacher = initialize(5, t.encoder).eval().requires_grad_(False)
    frozen = copy.deepcopy(teacher.state_dict())
    t.pose_teacher, t.pose_lambda, t.pose_ramp = teacher, .1, 1
    flow = initialize(17, lambda: LatentFlow(180, 16, width=32, depth=1, heads=4, dropout=0.,
                                             rotary_time=True))
    before = _params(flow)
    try:
        snap = t.optimize("FLOW", flow, source, 2, t.hp["stages"]["c4"], tmp_path / "flow",
                          {"test": "pose"}, seed_offset=400, latents=latents, snapshots=[2],
                          checkpoint_every=1)
    finally:
        t.pose_teacher = None
    assert snap.exists() and _changed(before, flow)
    assert all(torch.equal(frozen[k], v) for k, v in teacher.state_dict().items())
    assert all(p.grad is None for p in teacher.parameters())
    log = (tmp_path / "flow" / "updates.jsonl").read_text()
    assert "teacher_rep" in log and "teacher_weight" in log
