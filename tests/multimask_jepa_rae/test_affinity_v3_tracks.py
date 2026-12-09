"""Tests for affinity_v3 GRM/Rmatch, §7.3 interventions, §10 transfer tracks and contrasts."""

import math
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from methods.multimask_jepa_rae.affinity_v3 import families, measure, relations, tracks, transfer
from methods.multimask_jepa_rae.data import collate
from methods.multimask_jepa_rae.encoder import Encoder
from methods.multimask_jepa_rae.jepa import JEPA
from methods.multimask_jepa_rae.pose import PARTS, Standardizer
from methods.multimask_jepa_rae.v2 import masks as v2masks
from methods.multimask_jepa_rae.v2.audit import observed_patches

OBSERVED = np.ones((48, 40), dtype=bool)
BANK = {"R": {"2": [[.12, 10, 75, 120]]}}
OPTIONS = dict(width=16, heads=4, dropout=0.1, local_blocks=1, global_blocks=1)


# --------------------------------------------------------------------------- GRM / Rmatch
def test_grm_hides_one_chain_keeps_reference_and_pairs_g0_gnear():
    edges = {e[1]: e for e in relations.EDGES}
    rng = np.random.default_rng(0)
    near = {k: rng.uniform(.2, 3., size=48) for k in
            ("HH", "HB_L", "HB_R", "FF_L_index", "FF_L_middle", "FF_R_index", "FF_R_middle")}
    for draw in range(30):
        key = (5, draw)
        g0 = families.sample_family(OBSERVED, "G0", key=key, fps=25, patch=2)
        gn = families.sample_family(OBSERVED, "Gnear", key=key, fps=25, patch=2,
                                    sidecar={"relations": near})
        for m in (g0, gn):
            assert not m.fallback
            rows = np.flatnonzero(m.hidden.any(1))
            assert rows[0] >= 1 and rows[-1] < 47  # temporal context on both sides
            assert np.all(np.diff(rows) == 1)
            hidden_slots = set(np.flatnonzero(m.hidden.any(0)))
            assert len(hidden_slots) == 3  # one arm chain or one finger chain
            assert not hidden_slots & {8, 9}  # wrist rotations stay visible for HH/HB
            assert m.hidden[rows][:, sorted(hidden_slots)].all()
        made0 = relations.proposal(OBSERVED, v2masks.rng_for(*key, "GRM-place", 0), fps=25,
                                   patch=2, family_rng=v2masks.rng_for(*key, "GRM", 0), mode="G0")
        madeN = relations.proposal(OBSERVED, v2masks.rng_for(*key, "GRM-place", 0), fps=25,
                                   patch=2, family_rng=v2masks.rng_for(*key, "GRM", 0),
                                   mode="Gnear", distances=near)
        assert made0[1] == madeN[1]  # same span draw
        assert edges[made0[3]][0] == edges[madeN[3]][0]  # same relation family
        for made in (made0, madeN):
            assert not made[0][:, made[2]].any()  # reference chain visible
    with pytest.raises(ValueError):
        relations.proposal(OBSERVED, np.random.default_rng(0), fps=25, patch=2,
                           family_rng=np.random.default_rng(0), mode="Gnear")


def test_gnear_prefers_close_windows_and_matches_g0_when_distance_unknown():
    track = np.full(48, 5.)
    track[20:24] = .01
    tracks_ = {"HH": track, "HB_L": track, "HB_R": track, "FF_L_index": track,
               "FF_L_middle": track, "FF_R_index": track, "FF_R_middle": track}
    hits = {"G0": 0, "Gnear": 0}
    for draw in range(300):
        for mode in hits:
            hidden, *_ = relations.proposal(
                OBSERVED, v2masks.rng_for(1, draw, "p"), fps=25, patch=2,
                family_rng=v2masks.rng_for(1, draw, "f"), mode=mode,
                distances=tracks_ if mode == "Gnear" else None, tau=.1)
            hits[mode] += bool(hidden[20:24].any())
    assert hits["Gnear"] > 1.5 * hits["G0"]
    nan = {k: np.full(48, np.nan) for k in tracks_}
    for draw in range(20):
        a = relations.proposal(OBSERVED, v2masks.rng_for(2, draw), fps=25, patch=2,
                               family_rng=v2masks.rng_for(3, draw), mode="G0")
        b = relations.proposal(OBSERVED, v2masks.rng_for(2, draw), fps=25, patch=2,
                               family_rng=v2masks.rng_for(3, draw), mode="Gnear", distances=nan)
        np.testing.assert_array_equal(a[0], b[0])


def test_relation_distance_keys_and_normalization():
    assert relations.distance_key("HH_L") == "HH"
    assert relations.distance_key("HB_R") == "HB_R"
    assert relations.distance_key("FF_L_thumb_middle") == "FF_L_middle"
    assert relations.distance_key("FF_R_index_thumb") == "FF_R_index"
    scales = relations.distance_scales([{"HH": np.array([1., 2., np.nan])},
                                        {"HH": np.array([3., 0.])}])
    assert scales == {"HH": 2.}
    out = relations.normalized({"HH": np.array([2., 4.]), "HB_L": np.array([1.])}, scales)
    np.testing.assert_allclose(out["HH"], [1., 2.]) and "HB_L" not in out


def test_rmatch_copies_realized_part_counts_of_the_source_group():
    source = families.equal_mixture(("H", "C_h", "T"))
    observed = OBSERVED.copy()
    observed[5:9, 12] = False
    for draw in range(25):
        key = (8, draw)
        ref = families.sample_policy(observed, source, key=key, fps=25, patch=2, bank=BANK)
        rm = families.sample_family(observed, "Rm", key=key, fps=25, patch=2, bank=BANK,
                                    extensions={"rmatch_source": source})
        for part in PARTS:
            assert (rm.hidden & observed)[:, part].sum() == (ref.hidden & observed)[:, part].sum()
        assert not (rm.hidden & ~observed).any() and ref.requested in rm.note
    with pytest.raises(ValueError):
        families.sample_family(OBSERVED, "Rm", key=(1,), fps=25, patch=2)


def test_derived_candidates_and_clean_is_never_sampled():
    from methods.multimask_jepa_rae.affinity_v3 import study

    cfg = study.config(None)
    assert study.parse("Ext-M1@H-C_h-T+pcgrad") == ("Ext-M1", "H-C_h-T", "pcgrad")
    assert study.resolve("J-T+pcgrad", cfg) == study.resolve("J-T", cfg)
    assert study.resolve("Rm@J-T", cfg) == {"Rm": 100.}
    assert study.resolve("Ext-Gnear@J-T", cfg) == pytest.approx({"J": 37.5, "T": 37.5,
                                                                 "Gnear": 25.})
    with pytest.raises(KeyError):
        study.resolve("J-T+magic", cfg)
    with pytest.raises(KeyError):
        study.resolve("Ext-Q@J-T", cfg)
    with pytest.raises(ValueError):
        families.validate_weights({"clean": 100})
    for name in ("J-T+pcgrad", "Rm@J-T", "Ext-M1@J-T"):
        with pytest.raises(ValueError):
            families.families_of(name)  # never mistaken for a core subset in judgement


# --------------------------------------------------------------------------- interventions
def test_pcgrad_projects_only_conflicts_and_surrogate_has_that_gradient():
    gen = torch.Generator().manual_seed(0)
    a, b = torch.tensor([1., 0.]), torch.tensor([-1., 1.])
    out = tracks.pcgrad([a, b], gen)
    pa = a - a.dot(b) / b.dot(b) * b
    pb = b - b.dot(a) / a.dot(a) * a
    torch.testing.assert_close(out, pa + pb)
    assert pa.dot(b) == pytest.approx(0) and pb.dot(a) == pytest.approx(0)
    c = torch.tensor([1., 1.])
    torch.testing.assert_close(tracks.pcgrad([a, c], gen), a + c)  # no conflict: plain sum
    w = torch.nn.Parameter(torch.tensor([.5, -2.]))
    loss = (w ** 2).sum()
    combined = torch.tensor([3., 4.])
    s = tracks.surrogate(loss, [w], combined)
    assert float(s) == pytest.approx(float(loss))
    s.backward()
    torch.testing.assert_close(w.grad, combined)


def _model():
    torch.manual_seed(0)
    encoder = Encoder(torch.ones(40, 40, dtype=torch.long), 2, **OPTIONS)
    model = JEPA(encoder, width=16, heads=4, blocks=1, dropout=0.)
    with torch.no_grad():
        for p in model.teacher.parameters():
            p.add_(.01 * torch.randn_like(p))
    return model.eval()


def _cpu_batch(seed, lengths=(30, 26, 22, 28)):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i, t in enumerate(lengths):
        a = torch.ones(t, 40, dtype=torch.bool)
        a[2:4, 12] = False
        item = {"v2_key": f"phoenix/clip{seed}-{i}", "crop_offset": 0, "nominal_fps": 25.,
                "source_fps": 25., "indices": np.arange(t), "src": "phoenix", "draw": (seed, i)}
        rows.append((torch.randn(t, 40, 6, generator=g), a, item))
    return collate(rows, 2)


def _ssl_trainer(intervention):
    from methods.multimask_jepa_rae.affinity_v3 import study

    t = SimpleNamespace(hp={"patch": 2}, seed=17, r_bank=BANK, sidecars=None,
                        extension_options={}, device=torch.device("cpu"),
                        intervention=intervention, legacy_audit=None,
                        normalized=lambda b: b.x.masked_fill(~b.available[..., None], 0))
    for name in ("sidecar_for", "masks", "intervened"):
        setattr(t, name, types.MethodType(getattr(study.AffinityTrainer, name), t))
    return t


def test_interventions_keep_the_plain_loss_value_and_change_only_the_direction():
    model = _model()
    cpu = _cpu_batch(4, lengths=(30,) * 8)
    weights = families.equal_mixture(("H", "T"))
    plain_t = _ssl_trainer(None)
    visible, drawn = plain_t.masks(cpu, None, weights)
    reference, _ = model(plain_t.normalized(cpu), cpu, visible)
    rows = {}
    for i, (_, f) in enumerate(drawn):
        rows.setdefault(f, []).append(i)
    assert len(rows) == 2  # both families present in this microbatch
    flat = _ssl_trainer({"kind": "reweight", "weights": {}})
    loss, _ = flat.intervened(model, cpu, None, weights, None)
    torch.testing.assert_close(loss, reference)  # unit weights = plain JEPA objective
    pc = _ssl_trainer({"kind": "pcgrad"})
    loss, _ = pc.intervened(model, cpu, None, weights, None)
    torch.testing.assert_close(loss.detach(), reference.detach())
    params = [p for p in model.parameters() if p.requires_grad]
    g = torch.autograd.grad(loss, params, allow_unused=True)
    assert all(v is None or torch.isfinite(v).all() for v in g)
    up = _ssl_trainer({"kind": "reweight", "weights": {"H": 3.}})
    x = up.normalized(cpu)
    per = {f: model(x[r], measure.take(cpu, r), visible[r])[0] for f, r in rows.items()}
    share = {f: len(r) / 8 for f, r in rows.items()}
    expect = (3 * share["H"] * per["H"] + share["T"] * per["T"]) / (3 * share["H"] + share["T"])
    torch.testing.assert_close(up.intervened(model, cpu, None, weights, None)[0], expect)


# --------------------------------------------------------------------------- measurement scope
def test_encoder_predictor_scope_measures_both_and_lookahead_matches_mutation():
    model = _model()
    trainer = SimpleNamespace(normalized=lambda b: b.x.masked_fill(~b.available[..., None], 0))
    enc = measure.Meter(trainer, model, families.CORE, eta=1e-2, seed=17)
    both = measure.Meter(trainer, model, families.CORE, eta=1e-2, seed=17,
                         scope="encoder+predictor")
    n_enc = sum(p.numel() for p in model.online.parameters())
    n_pred = sum(p.numel() for p in model.predictor.parameters())
    assert enc.layout.size == n_enc and both.layout.size == n_enc + n_pred
    assert "predictor" in both.layout.layers
    with measure.frozen_measurement(model):
        rec, cache = both.observe({"step": 1, "batch": 0, "draw": 0}, _cpu_batch(2),
                                  _cpu_batch(3))
        ctx = cache["ctx_V"]
        delta = -1e-2 * cache["G_B"][0].to(torch.float32)
        ours = both.lookahead(delta, ctx)
    clone = _model()
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        for name, param in both.layout.params.items():
            module, _, rest = name.partition(".")
            target = dict(getattr(clone, module).named_parameters())[rest]
            target.add_(delta[both.layout.slices[name]].view_as(target))
    x, sub, visible, teacher = ctx
    after = [float(measure.jepa_loss(clone, x, sub, visible[f], teacher))
             for f in families.CORE]
    assert ours == pytest.approx(after, rel=1e-5)
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError):
        measure.scope_module(model, "decoder")


# --------------------------------------------------------------------------- Method A (MAE)
class _Geometry:
    """Stand-in for ManualGeometry.loss: rot6 term on all available joints + an L2 term."""

    def loss(self, pose, x, available, confidence, stats, fps, opts, *, chunk, frame_dt):
        rot = tracks.rot6_term(pose, x, available, confidence, stats)
        extra = (pose - x).square().mean((1, 2, 3))
        extra = (extra * available.any(-1).any(-1)).mean()
        return rot + extra, {"rot6": rot}


def _mae_trainer():
    return SimpleNamespace(geometry=_Geometry(), hp={"fps": 25., "loss": {}},
                           pose_stats=Standardizer((40, 6)),
                           normalized=lambda b: b.x.masked_fill(~b.available[..., None], 0))


def _mae_codec():
    torch.manual_seed(1)
    encoder = Encoder(torch.ones(40, 40, dtype=torch.long), 2, **OPTIONS)
    decoder = dict(width=16, heads=4, local_blocks=1, global_blocks=1, dropout=0.)
    return tracks.MAECodec(encoder, torch.ones(40, 40, dtype=torch.long), 8, 2, decoder).eval()


def test_mae_loss_mixes_masked_and_clean_objectives_by_sample_count():
    t = _mae_trainer()
    cpu = _cpu_batch(5)
    x = t.normalized(cpu)
    codec = _mae_codec()
    visible = cpu.available.clone()
    visible[:, 6:14, 10:25] = False
    pose = codec(x, cpu.available, cpu.valid, visible)
    dt = torch.ones(len(cpu.items), x.shape[1] - 1) / 25
    clean = torch.tensor([True, False, False, True])
    loss, parts = tracks.mae_loss(t, pose, x, cpu, visible, clean, dt)
    idx_c, idx_m = [0, 3], [1, 2]
    full_c = t.geometry.loss(pose[idx_c], x[idx_c], cpu.available[idx_c], cpu.confidence[idx_c],
                             t.pose_stats, 25, {}, chunk=1, frame_dt=dt[idx_c])[0]
    sub = cpu.available[idx_m]
    hid, seen = sub & ~visible[idx_m], sub & visible[idx_m]
    full_m, p = t.geometry.loss(pose[idx_m], x[idx_m], sub, cpu.confidence[idx_m], t.pose_stats,
                                25, {}, chunk=1, frame_dt=dt[idx_m])
    rot = (tracks.rot6_term(pose[idx_m], x[idx_m], hid, cpu.confidence[idx_m], t.pose_stats)
           + .25 * tracks.rot6_term(pose[idx_m], x[idx_m], seen, cpu.confidence[idx_m],
                                    t.pose_stats))
    expect = .5 * full_c + .5 * (full_m - p["rot6"] + rot)
    torch.testing.assert_close(loss, expect)
    assert set(parts) == {"clean_rot6", "masked_rot6_target"}
    rows = tracks.clean_rows(17, cpu.items * 50, .2)
    assert 0 < rows.float().mean() < .4
    assert torch.equal(rows, tracks.clean_rows(17, cpu.items * 50, .2))
    np.testing.assert_allclose(tracks.mae_group_gradient(None, [1, 1, 2]), [.2, .2, .2, .4])


def test_mae_encoder_gradients_and_meter_include_clean_branch():
    codec = _mae_codec()
    t = _mae_trainer()
    cpu = _cpu_batch(6)
    x = t.normalized(cpu)
    visible = cpu.available.clone()
    visible[:, 4:10] = False
    pose = codec(x, cpu.available, cpu.valid, visible)
    loss, _ = tracks.mae_loss(t, pose, x, cpu, visible, torch.zeros(4, dtype=torch.bool),
                              torch.ones(4, x.shape[1] - 1) / 25)
    grads = torch.autograd.grad(loss, list(codec.encoder.parameters()), allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in grads)  # encoder is trainable
    codec.zero_grad(set_to_none=True)
    meter = measure.MAEMeter(t, codec, ("H", "T"), eta=1e-2, seed=17)
    assert meter.families == ["clean", "H", "T"]
    with measure.frozen_measurement(codec):
        record, cache = meter.observe({"step": 1, "batch": 0, "draw": 0}, _cpu_batch(2),
                                      _cpu_batch(3))
    K = np.asarray(record["K"], dtype=float)
    assert K.shape == (3, 3) and np.allclose(K, K.T) and np.isfinite(K).all()
    assert all(p.grad is None for p in codec.parameters())
    from methods.multimask_jepa_rae.affinity_v3 import affinity, analysis

    group = ("clean", "H", "T")
    w = {"clean": 20., "H": 40., "T": 40.}
    table = analysis.group_table([record], list(group), groups=[group], weights={group: w})
    assert table[0]["group"] == "H-T-clean" and np.isfinite(table[0]["GCS_mean"])
    q = tracks.mae_group_gradient(K, [1, 1])
    stats = affinity.group_gradient(K, q)
    expect = np.sqrt(q @ K @ q)
    assert stats["norm"] == pytest.approx(expect)


# --------------------------------------------------------------------------- Method B (pose FM)
def test_pose_packing_round_trips_and_pads_time():
    x = torch.randn(2, 9, 40, 6)
    z = tracks.pack(x, 2)
    assert z.shape == (2, 5, 3, 180)
    torch.testing.assert_close(tracks.unpack(z, 2)[:, :9], x)
    assert (z[:, :, 0, 120:] == 0).all()  # body padded from 120 to 180
    codec = tracks.PoseCodec(2)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, 7:] = False
    a = torch.ones(2, 10, 40, dtype=torch.bool)
    a[0, :, 10:25] = False
    xx = torch.randn(2, 10, 40, 6)
    zz, pv = codec.encode(xx, a, valid)
    assert pv[0, :, 1].sum() == 0 and pv[0, :, 0].all()
    out = codec(xx, a, valid)
    torch.testing.assert_close(out[0, :, :10], xx[0, :, :10])
    assert (out[1, 7:] == 0).all()
    joints = tracks.joint_availability(pv, valid, 2)
    assert torch.equal(joints[0], a[0])


def test_teacher_regularizer_gradient_reaches_flow_not_teacher_and_is_gated():
    torch.manual_seed(0)
    teacher = Encoder(torch.ones(40, 40, dtype=torch.long), 2, **OPTIONS).eval()
    teacher.requires_grad_(False)
    stats = Standardizer((40, 6))
    codec = tracks.PoseCodec(2)
    from slp import geometry as so3

    rot = so3.matrix_to_6d(so3.rotation_6d_to_matrix(torch.randn(2, 8, 40, 6)))
    frames = torch.ones(2, 8, dtype=torch.bool)
    clean, part_valid = codec.encode(rot, frames[..., None].expand(-1, -1, 40), frames)
    y_hat = (clean + .3 * torch.randn_like(clean)).requires_grad_(True)
    tau = torch.tensor([.9, .2])
    loss, parts = tracks.teacher_regularizer(teacher, stats, y_hat, clean, codec, tau, frames,
                                             part_valid)
    loss.backward()
    assert loss > 0 and parts["teacher_eligible"] == .5
    assert y_hat.grad[0].abs().sum() > 0 and y_hat.grad[1].abs().sum() == 0  # tau < .5 gated
    assert all(p.grad is None for p in teacher.parameters())
    zero, _ = tracks.teacher_regularizer(teacher, stats, clean.clone(), clean, codec,
                                         torch.ones(2), frames, part_valid)
    assert float(zero) == pytest.approx(0, abs=1e-5)  # on-manifold clean estimate
    assert tracks.ramp(0, 5000) == 0 and tracks.ramp(2500, 5000) == .5
    assert tracks.ramp(9000, 5000) == 1


# --------------------------------------------------------------------------- R1 helpers / CKA
def test_frame_masks_and_velocity_dependency_closure():
    hidden = np.zeros((4, 40), dtype=bool)
    hidden[1, 3] = True
    frames = tracks.frame_mask(torch.from_numpy(hidden), 2, 7)
    assert frames.shape == (7, 40) and frames[2:4, 3].all() and frames[:, 3].sum() == 2
    valid = torch.ones(7, dtype=torch.bool)
    valid[6] = False
    v = tracks.velocity_closure(frames, valid)
    assert v[2:5, 3].all() and not v[1, 3] and not v[5, 3]  # v_t needs x_t and x_{t-1}
    assert not v[0].any() and v[6].all()  # v_0 follows x_0 (R1 rule); invalid frame hidden


def test_velocity_closure_matches_the_r1_frame_encoder_channel_mask():
    from methods.multimask_signrae.jepa import SignJEPA

    model = SignJEPA(width=16, depth=1, heads=2, pred_width=16, pred_depth=1, pred_heads=2,
                     feature_layers=1)
    g = torch.Generator().manual_seed(0)
    groups = torch.rand(2, 9, 42, generator=g) < .2
    valid = torch.ones(2, 9, dtype=torch.bool)
    cm = model.channel_mask(groups, valid)
    pose, vel = cm[..., :133], cm[..., 133:]
    for b in range(2):
        assert torch.equal(tracks.velocity_closure(pose[b], valid[b]), vel[b])


def test_linear_cka_identity_and_invariances():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(200, 16, generator=g)
    q, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
    assert tracks.cka(a, a) == pytest.approx(1)
    assert tracks.cka(a, 3 * a @ q + 1) == pytest.approx(1)
    assert tracks.cka(a, torch.randn(200, 16, generator=g)) < .3
    assert math.isnan(tracks.cka(torch.zeros(5, 2), a[:5]))


# --------------------------------------------------------------------------- contrasts
def _arm(scale, n=30):
    rng = np.random.default_rng(3)
    rows = {}
    for i in range(n):
        corpus = ("phoenix", "how2sign", "csl")[i % 3]
        rows[f"{corpus}/c{i}"] = {m: float(scale * (1 + .1 * rng.random()))
                                  for m in transfer.GEO}
    return rows


def test_factorial_interaction_equals_log_ratio_contrast():
    arms = {n: {"per_clip": _arm(s)} for n, s in (("a", 1.), ("b", 1.1), ("c", .9), ("d", 1.))}
    out = transfer.factorial(arms, {"11": "a", "10": "b", "01": "c", "00": "d"}, seed=1,
                             draws=200)
    expect = math.log(1.1) + math.log(.9)  # Q = -log E: Q11 - Q10 - Q01 + Q00
    assert out["contrast_q"] == pytest.approx(expect, abs=1e-9)
    assert out["ci95"][0] <= out["contrast_q"] <= out["ci95"][1] + 1e-12
    missing = transfer.factorial(arms, {"11": "a", "10": "b", "01": "c", "00": "zz"}, seed=1,
                                 draws=10)
    assert missing["status"] == "unavailable"
    with pytest.raises(ValueError):
        transfer.linear_contrast([arms["a"]["per_clip"]] * 2, [1, 1], seed=0, draws=5)


# --------------------------------------------------------------------------- orchestration
QUALITY = {"J-only": 1., "H-only": .99, "C_h-only": .995, "W-only": 1.01, "T-only": .985,
           "R-only": 1.03, "H-T": .97, "C_h-T": .975, "H-C_h-T": .93, "J-T": .99}


def _metrics(scale):
    from methods.multimask_jepa_rae.v2.evaluate import BODY, HAND

    return {k: scale for k in (*transfer.GEO, BODY, HAND)}


def _generation(name, ids):
    rng = np.random.default_rng(sum(map(ord, name)))
    base = np.random.default_rng(0).uniform(.8, 1.2, size=len(ids))
    q = QUALITY.get(name.split("@")[0].split("+")[0], 1.005)
    per_clip = {}
    for i, key in enumerate(ids):
        per_clip[key] = _metrics(float(base[i] * q * (1 + .005 * rng.standard_normal())))
        per_clip[key]["predicted_frames"] = 40 + i
    corpora = {}
    for key, row in per_clip.items():
        corpora.setdefault(key.split("/")[0], []).append(row)
    corpus = {c: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
                  if k != "predicted_frames"} for c, rows in corpora.items()}
    return {"per_clip": per_clip, "corpus_metrics": corpus, "speed_ratio": 1.,
            "accel_ratio": 1., "metrics": _metrics(q)}


def _stub_study(tmp_path):
    from methods.multimask_jepa_rae.affinity_v3 import ranking, study
    from methods.multimask_jepa_rae.soke_eval import write_json
    from methods.multimask_jepa_rae.v2.probe import PROBE_WEIGHTS

    s = object.__new__(study.AffinityStudy)
    s.cfg = study.config(None)
    s.cfg["bootstrap_draws"] = 200
    s.hp = {"device": "cpu", "patch": 2}
    s.output = tmp_path
    s.identity = {"recipe": "stub"}
    s.bt_specs, s.scorer, s.shared = None, None, tmp_path / "shared"
    s.clock = tmp_path / "gpu_hours.jsonl"
    s.reference_probes = {}
    ids = [f"{c}/d{i}-{j}" for c in ("phoenix", "how2sign", "csl") for i in range(6)
           for j in range(2)]
    s.screen, s.confirm = ids, ids
    calls = []

    def prepare(self, seed):
        self.trainer = SimpleNamespace(seed=seed, device=torch.device("cpu"), extension_options={},
                                       encoder=lambda: Encoder(torch.ones(40, 40, dtype=torch.long),
                                                               2, **OPTIONS))
        self.reference_probes = {}
        (tmp_path / f"seed{seed}").mkdir(exist_ok=True)

    def reference(self):
        rows, k = [], 0
        for subset in families.core_subsets((2, 3, 4)):
            name = families.candidate_id(subset)
            k += 1
            p = {"H-T": .9, "H-C_h-T": .95, "C_h-T": .7, "J-T": .2}.get(name, .5 - k / 100)
            rows.append({"group": name, "size": len(subset), "P_priority": p, "R_tag": p,
                         "GCR_mean": .1})
        content = {"rows": rows, "decisions": {"P-best": "H-T", "P-discord": None}}
        return ranking.lock(tmp_path / "seed17" / "group_priority.json", content)["content"]

    def probe(self, model, path):
        out = {"metrics": {k: 2. for k in PROBE_WEIGHTS},
               "positions": {"0": {"variance": 1., "effective_rank": 4.}}}
        write_json(path, out)
        return out

    def duration(self):
        path = tmp_path / "length.pt"
        path.write_bytes(b"length")
        return path

    def train_ssl(self, name, stop, *, probe_steps=None):
        calls.append(("ssl", name, stop))
        self.weights(name)  # every name must resolve
        stage = tmp_path / f"seed{self.trainer.seed}" / name / "ssl"
        stage.mkdir(parents=True, exist_ok=True)
        probes = {}
        for step in sorted(set(probe_steps or ()) | {stop}):
            (stage / f"step{step:06d}.pt").write_bytes(f"{name}{step}".encode())
            probes[step] = {"metrics": {k: 1. for k in PROBE_WEIGHTS},
                            "positions": {"0": {"variance": 1., "effective_rank": 4.}}}
        return stage / f"step{stop:06d}.pt", probes, None

    def full_h(self, name, teacher, updates, rung):
        calls.append(("full", name, rung))
        return {"metrics": _metrics(1.)}

    def pilot(self, name, rung, teacher_path, length_path, *, clips, limits=None, label=None,
              codec=None, codec_path=None):
        assert clips is self.screen or clips is self.confirm
        calls.append(("pilot", name, label or rung, (limits or self.limits(rung))["ssl"]))
        path = tmp_path / f"seed{self.trainer.seed}" / name / (label or rung)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.pt").write_bytes(name.encode())
        payload = {"predicted": _generation(name, clips),
                   "oracle": {"metrics": _metrics(1.)}, "oracle_length": {"metrics": _metrics(1.)},
                   "shuffle_gap": {"changed_caption_fraction": 1., "ci95": [.01, .02]},
                   "checkpoint": str(path / "model.pt"), "downstream": {}, "wall_seconds": 1.}
        write_json(path / "result.json", payload)
        return payload

    for name, fn in (("prepare", prepare), ("reference", reference), ("probe", probe),
                     ("duration", duration), ("train_ssl", train_ssl), ("full_h", full_h),
                     ("pilot", pilot)):
        setattr(s, name, types.MethodType(fn, s))
    s.calls = calls
    return s


def test_execute_runs_screening_promotion_rungs_and_dev_lock(tmp_path):
    import json

    s = _stub_study(tmp_path)
    locked = s.execute("D")
    seed = tmp_path / "seed17"
    rung_a = json.loads((seed / "rung_A.json").read_text())
    phases = {p["phase"] for p in rung_a["plan"]}
    assert {"A1", "A2", "A3", "A3-adaptive"} <= phases
    assert {"J-only", "R-only", "H-T", "H-C_h-T"} <= set(rung_a["candidates"])
    for rung in "BCD":
        promo = json.loads((seed / f"promotion_{rung}.json").read_text())
        assert promo["active"][0] == "J-only"
        assert len(promo["active"]) <= s.cfg["rungs"][rung]["max_promote"] + 1
        assert (seed / f"rung_{rung}.json").exists()
        assert (seed / f"transfer_summary_{rung}.csv").exists()
    for extra in s.cfg["confirm_seeds"]:
        assert (tmp_path / f"seed{extra}" / "rung_D.json").exists()
    promo_c = json.loads((seed / "promotion_C.json").read_text())["active"]
    if "H-C_h-T" in promo_c:  # rung-A best constituent stays as the group's control
        assert "T-only" in promo_c
    final = json.loads((tmp_path / "final_lock.json").read_text())
    assert final["winner"] == locked["winner"]
    assert locked["seed_count"] == 1 + len(s.cfg["confirm_seeds"])
    if locked["winner"]:
        assert locked["candidates"][locked["winner"]]["mean_e_geo"] < -transfer.MARGIN
    assert set(locked["permitted_test_checkpoints"]["17"]) <= {"J-only", locked["winner"]}
    assert all(c[0] != "pilot" or c[2] in "ABCD" for c in s.calls)
    # Dev-only selection: no test clip was ever passed to a pilot.
    assert s.screen == s.confirm and all("/" in k for k in s.screen)


def test_tracks_reuse_rung_a_and_write_matched_contrasts(tmp_path):
    import json

    s = _stub_study(tmp_path)
    s.execute("A")
    rm = s.track("rmatch")
    groups = rm["groups"]
    assert groups and groups[0] == "H-C_h-T"  # best feasible core group at rung A
    for g in groups:
        c = rm["structure_vs_ratio"][g]
        assert c["candidate"] == g and c["reference"] == f"Rm@{g}" and c["delta_q"] > 0
    ext = s.track("extension")
    assert ext["background"] == "H-C_h-T"
    assert "Ext-M1@H-C_h-T" in ext["arms"] and "M1_vs_M0" in ext["matched"]
    exp = s.track("exposure")
    key = f"{groups[0]}@A-exposure2x"
    assert set(exp["rows"][key]["vs_singles"]) == {"H-only", "C_h-only", "T-only"}
    assert ("pilot", groups[0], "A-exposure2x", 16000) in s.calls
    iv = s.track("intervention")
    assert set(iv["rows"][groups[0]]) >= {"pcgrad", "reweight", "GCR_mean"}
    assert (tmp_path / "seed17" / "tracks" / "intervention.json").exists()
    before = len([c for c in s.calls if c[0] == "pilot"])
    s.track("rmatch")  # re-running a track reuses every evaluated arm
    assert len([c for c in s.calls if c[0] == "pilot"]) == before
    rung_a = json.loads((tmp_path / "seed17" / "rung_A.json").read_text())
    assert "Rm@H-C_h-T" not in rung_a["candidates"]  # tracks never rewrite the core rung


def test_per_corpus_ranks_macro_average_and_sign_consistency():
    from methods.multimask_jepa_rae.affinity_v3 import ranking

    rng = np.random.default_rng(5)
    draws = {(s, b): rng.normal(size=(5, 9)) for s in (2000, 4000) for b in range(2)}
    obs = []
    for corpus, flip in (("phoenix", 1.), ("csl", -1.)):
        for step in (2000, 4000):
            for b in range(2):
                g_B = draws[step, b].copy()
                g_B[4] *= flip  # T's gradient reverses on the second corpus
                g_V = g_B.copy()
                K, Kval, KV = g_B @ g_B.T, g_B @ g_V.T, g_V @ g_V.T
                obs.append({"step": step, "batch": b, "draw": 0, "eta": .1, "corpus": corpus,
                            "K": K.tolist(), "Kval": Kval.tolist(), "KV": KV.tolist(),
                            "L_B": [2.] * 5, "L_V": [4.] * 5, "na": {}, "proxy": {},
                            "layers": {"stem": {"K": K.tolist(), "Kval": Kval.tolist()}}})
    out = ranking.by_corpus(obs, list(families.CORE))
    assert out["corpora"] == ["csl", "phoenix"]
    rows = {r["group"]: r for r in out["rows"]}
    assert len(rows) == 25
    r = rows["J-H"]
    assert r["R_tag_macro"] == pytest.approx((r["R_tag_csl"] + r["R_tag_phoenix"]) / 2)
    assert r["sign_consistent"] is True  # no T: same held-out gradients on both corpora
    assert all(rows[f"{f}-T"]["sign_consistent"] is False for f in ("J", "H", "C_h", "W"))


def test_signrae_export_writes_r1_r2_configs_the_r1_sampler_accepts(tmp_path):
    import yaml

    from methods.multimask_jepa_rae.affinity_v3 import signrae_export, study
    from methods.multimask_signrae import masking as r1

    (tmp_path / "study").mkdir()
    s = _stub_study(tmp_path / "study")
    s.execute("D")
    cfg = study.config(None)
    root = Path(__file__).resolve().parents[2] / "methods" / "multimask_signrae" / "configs"
    prov = signrae_export.export(tmp_path / "study", 17, root / "study_r1_phoenix.yaml",
                                 root / "study_r2_joint_time.yaml", tmp_path / "out",
                                 lambda n: study.resolve(n, cfg))
    r1_cfg = yaml.safe_load((tmp_path / "out" / "r1_affinity.yaml").read_text())
    r2_cfg = yaml.safe_load((tmp_path / "out" / "r2_affinity.yaml").read_text())
    selected = signrae_export.signrae_name(prov["selected"])
    assert r1_cfg["candidates"][:3] == ["J-only", "R0N_TRAJ", "R-only"]
    assert selected in r1_cfg["candidates"] and selected in r2_cfg["candidates"]
    assert "R0N_TRAJ" not in r2_cfg["candidates"] and r1_cfg["reference"] == "J-only"
    for c in r1_cfg["candidates"] + r2_cfg["candidates"]:
        if c in r1.LEGACY_POLICIES:
            continue
        custom = {**r1_cfg["custom_policies"], **r2_cfg["custom_policies"]}.get(c)
        weights = r1.resolve_policy(c, custom)  # the R1 package's own validator
        assert sum(weights.values()) == pytest.approx(100)
    if "C_h" in str(prov["affinity_v3_weights"]):
        assert "C_hand" in prov["parity_notes"]
    base = yaml.safe_load((root / "study_r1_phoenix.yaml").read_text())
    assert r1_cfg["method"] == base["method"]  # only the candidate pool changes
    with pytest.raises(ValueError):
        signrae_export.signrae_weights({"Mj": 100})


# --------------------------------------------------------------------------- FAST boundaries
def _boundary_file(tmp_path, clips, provenance=True):
    import json

    body = {"clips": clips}
    if provenance:
        body["provenance"] = {"segmentor": "FAST", "version": "test", "alignment": "audited",
                              "training_data": "none"}
    path = tmp_path / "fast.json"
    path.write_text(json.dumps(body))
    return path


def test_boundary_file_validation_and_crop_events(tmp_path):
    from methods.multimask_jepa_rae.affinity_v3 import boundaries

    with pytest.raises(ValueError):
        boundaries.load(_boundary_file(tmp_path, {}, provenance=False))
    with pytest.raises(ValueError):
        boundaries.load(_boundary_file(tmp_path, {"a": {"source_frames": [5, 3]}}))
    b = boundaries.load(_boundary_file(tmp_path, {"phoenix/x": {
        "source_frames": [2, 20, 22, 41, 60, 200], "confidence": [1, 1, 9, 1, 1, 1]}}))
    # crop of source frames 10..69 (stride 1), patch 2 -> K = 30 patches
    item = {"v2_key": "phoenix/x", "indices": np.arange(10, 70)}
    events = boundaries.events_for(b, item, 2, 30)
    # 2 and 200 lie outside the crop; 20 -> patch 5 and 22 -> patch 6 are < 3 apart, so only
    # the more confident 22 is kept; 41 -> 15; 60 -> 25 (<= K - 3 = 27).
    assert events == (6, 15, 25)
    assert boundaries.events_for(b, {"v2_key": "phoenix/none", "indices": item["indices"]},
                                 2, 30) == ()
    clips = [SimpleNamespace(key="phoenix/x", item={"src": "phoenix"}, indices=np.arange(100),
                             source_fps=25.),
             SimpleNamespace(key="phoenix/y", item={"src": "phoenix"}, indices=np.arange(50),
                             source_fps=25.)]
    cov = boundaries.coverage(b, {"train": clips})
    assert cov["splits"]["train"]["phoenix"]["coverage"] == .5
    assert cov["splits"]["train"]["phoenix"]["boundaries_per_second"] == pytest.approx(6 / 6.)


def test_boundary_masks_follow_v2_sampler_with_external_events(tmp_path):
    from methods.multimask_jepa_rae.affinity_v3 import boundaries, study

    b = boundaries.load(_boundary_file(tmp_path, {
        f"phoenix/clip9-{i}": {"source_frames": [12, 24, 36]} for i in range(4)}))
    cpu = _cpu_batch(9, lengths=(48, 48, 48, 48))
    for row, item in enumerate(cpu.items):
        item["draw"] = (1, row)
    t = SimpleNamespace(hp={"patch": 2}, seed=17, legacy_audit={"banks": {"S": {}, "B": {},
                                                                          "R": BANK["R"]}},
                        boundaries=b, tracks={}, device=torch.device("cpu"))
    rng = np.random.default_rng(0)
    for item in cpu.items:  # motion tracks: angular [T-1, 30], wrist [T-1, 2]
        t.tracks[item["v2_key"]] = (rng.random((47, 30)), rng.random((47, 2)))
    t.boundary_masks = types.MethodType(study.AffinityTrainer.boundary_masks, t)
    weights = v2masks.policy("C0")
    visible, drawn = t.boundary_masks(cpu, None, weights, None)
    for row, item in enumerate(cpu.items):
        observed = observed_patches(cpu.available[row], 2)
        events = boundaries.events_for(b, item, 2, len(observed))
        assert events == (6, 12, 18)
        from methods.multimask_jepa_rae.v2.audit import metadata_window

        _, energy, _ = metadata_window(t.tracks[item["v2_key"]], item, 2, None)
        m = v2masks.sample(observed, weights, key=(17, item["draw"], item["v2_key"], 0), fps=25.,
                           patch=2, events=events, energy=energy, bank=t.legacy_audit["banks"])
        expect = cpu.available[row] & ~torch.from_numpy(m.hidden.repeat(2, axis=0)[:48])
        assert torch.equal(visible[row], expect) and drawn[row][1] == m.requested


def test_pcgrad_matches_reference_loop_with_three_tasks():
    """Port of WeiChengTseng/Pytorch-PCGrad ``_project_conflicting`` (per-task shuffle), summed."""
    g = torch.Generator().manual_seed(3)
    grads = [torch.randn(6, generator=g) for _ in range(3)]
    grads[1] = -grads[0] + .1 * grads[1]  # force conflicts
    ours = tracks.pcgrad(grads, torch.Generator().manual_seed(11))
    order = torch.Generator().manual_seed(11)
    expect = []
    for g_i in [x.clone() for x in grads]:
        for j in torch.randperm(3, generator=order).tolist():
            g_j = grads[j]
            dot = torch.dot(g_i, g_j)
            if dot < 0:
                g_i -= dot * g_j / g_j.norm() ** 2
        expect.append(g_i)
    torch.testing.assert_close(ours, torch.stack(expect).sum(0))
    assert not torch.allclose(ours, sum(grads))  # conflicts were projected
