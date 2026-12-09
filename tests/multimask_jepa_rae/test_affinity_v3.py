"""Tests for the affinity-guided multi-mask protocol (doc 07) implementation."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from methods.multimask_jepa_rae.affinity_v3 import (affinity, analysis, extensions, families,
                                                    mask_audit, measure, ranking, sidecar,
                                                    transfer)
from methods.multimask_jepa_rae.data import collate
from methods.multimask_jepa_rae.encoder import Encoder
from methods.multimask_jepa_rae.jepa import JEPA
from methods.multimask_jepa_rae.v2 import masks as v2masks
from methods.multimask_jepa_rae.v2.audit import observed_patches

OBSERVED = np.ones((48, 40), dtype=bool)
BANK = {"R": {"2": [[.12, 10, 75, 120]]}}


# --------------------------------------------------------------------------- families
def test_thirty_core_subsets_with_equal_weights_and_stable_ids():
    subsets = families.core_subsets()
    assert [sum(len(s) == k for s in subsets) for k in (1, 2, 3, 4)] == [5, 10, 10, 5]
    table = families.registry()
    assert len(table) == 32  # 30 subsets + REF5 + R-only
    for subset in subsets:
        name = families.candidate_id(subset)
        assert families.families_of(name) == subset
        w = table[name]
        assert math.isclose(sum(w.values()), 100)
        assert len(set(np.round(list(w.values()), 9))) == 1
        assert "R" not in w  # no hidden background R5
    assert table["REF5"] == {f: 20.0 for f in families.CORE}
    assert families.candidate_id(("T", "J")) == "J-T"
    assert families.candidate_id(("T", "C_h", "H")) == "H-C_h-T"
    assert families.weights_hash({"J": 50, "T": 50}) == families.weights_hash({"T": 50., "J": 50.})
    with pytest.raises(ValueError):
        families.validate_weights({"J": 50, "face": 50})


@pytest.mark.parametrize("family", ["J", "H", "W", "T"])
def test_delegated_primitives_are_exactly_v2(family):
    for draw in range(10):
        key = (17, draw, "dev/x", 0)
        ours = families.sample_family(OBSERVED, family, key=key, fps=25, patch=2, bank=BANK)
        theirs = v2masks.sample(OBSERVED, {family: 100}, key=key, fps=25, patch=2, bank=BANK)
        np.testing.assert_array_equal(ours.hidden, theirs.hidden)
        assert ours.effective == theirs.effective


def test_hand_context_is_hand_only_with_anchors_on_both_sides():
    observed = OBSERVED.copy()
    observed[:, 3] = False
    for draw in range(60):
        m = families.sample_family(observed, "C_h", key=(3, draw), fps=25, patch=2)
        assert not m.fallback and m.effective == "C_h"
        joints = np.flatnonzero(m.hidden.any(0))
        assert set(joints) in ({*range(10, 25)}, {*range(25, 40)})  # no wrist/arm
        rows = np.flatnonzero(m.hidden.any(-1))
        assert np.array_equal(rows, np.arange(rows[0], rows[-1] + 1))
        assert rows[0] >= 1 and rows[-1] <= len(observed) - 2
        assert .20 * 48 - 1 <= len(rows) <= .50 * 48 + 1
        assert v2masks.legal(m.hidden, observed, "C_h", joints)
        again = families.sample_family(observed, "C_h", key=(3, draw), fps=25, patch=2)
        np.testing.assert_array_equal(m.hidden, again.hidden)


def test_one_family_per_example_follows_policy_frequencies():
    weights = families.equal_mixture(("J", "H", "T"))
    counts = {f: 0 for f in weights}
    for i in range(3000):
        m = families.sample_policy(OBSERVED, weights, key=(5, i), fps=25, patch=2, bank=BANK)
        counts[m.requested] += 1
    for f in weights:
        assert abs(counts[f] / 3000 - 1 / 3) < .04


def test_fallback_is_flagged_and_legal():
    observed = np.zeros((20, 40), dtype=bool)
    observed[:, :10] = True  # no finger observed: every C_h proposal is illegal
    m = families.sample_family(observed, "C_h", key=(1,), fps=25, patch=2)
    assert m.fallback and m.effective == "R" and m.requested == "C_h"
    assert v2masks.legal(m.hidden, observed, "R")


# --------------------------------------------------------------------------- affinity
def test_document_example_conflict_without_destructive_group_update():
    g = np.array([[1., 0.], [-.1, 1.], [1., 1.]])  # H, C, T from 07 §4.2
    K = g @ g.T
    C, n, ok = affinity.cosine(K)
    assert C[0, 1] == pytest.approx(-.1 / math.sqrt(1.01))
    stats = affinity.group_gradient(K, np.full(3, 1 / 3))
    np.testing.assert_allclose(stats["dot"], g @ g.mean(0))
    assert (stats["dot"] > 0).all()
    assert stats["norm"] == pytest.approx(np.linalg.norm(g.mean(0)))


def test_group_statistics_match_explicit_vectors():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(5, 40))
    K = g @ g.T
    p = np.array([.5, 0, .25, .25, 0])
    stats = affinity.group_gradient(K, p)
    gS = p @ g
    for i in np.flatnonzero(p):
        cos = g[i] @ gS / (np.linalg.norm(g[i]) * np.linalg.norm(gS))
        assert stats["cos"][i] == pytest.approx(cos)
        q = p.copy()
        q[i] = 0
        q /= q.sum()
        other = q @ g
        assert stats["cos_loo"][i] == pytest.approx(
            g[i] @ other / (np.linalg.norm(g[i]) * np.linalg.norm(other)))
    assert np.isnan(stats["cos"][1])
    ratio = np.linalg.norm(gS) / sum(p[i] * np.linalg.norm(g[i]) for i in range(5))
    assert stats["r_cancel"] == pytest.approx(ratio)
    ms = affinity.magnitude_similarity(np.linalg.norm(g, axis=1))
    a, b = np.linalg.norm(g[0]), np.linalg.norm(g[2])
    assert ms[0, 2] == pytest.approx(2 * a * b / (a * a + b * b))


def test_incoming_equals_tag_average_for_equal_weights_and_respects_nan():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(5, 5))
    p = np.array([1, 1, 1, 0, 0]) / 3
    a = affinity.incoming(A, p)
    for j in range(3):
        others = [i for i in range(3) if i != j]
        assert a[j] == pytest.approx(np.mean(A[others, j]))  # TAG §4.2 / ETAP Eq. 7
    assert np.isnan(a[3:]).all()
    A[1, 0] = np.nan
    assert np.isnan(affinity.incoming(A, p)[0])
    weighted = affinity.incoming(A, np.array([.5, .25, .25, 0, 0]))
    assert weighted[1] == pytest.approx((.5 * A[0, 1] + .25 * A[2, 1]) / .75)


def test_cosine_and_loss_floors_return_nan_not_zero():
    K = np.diag([1., 1e-30, 4.])
    C, n, ok = affinity.cosine(K)
    assert not ok[1] and np.isnan(C[1]).all() and np.isnan(C[:, 1]).all()
    A = affinity.first_order(np.ones((2, 2)), [1., 0.], 1e-3)
    assert np.isnan(A[:, 1]).all() and A[0, 0] == pytest.approx(1e-3)
    assert np.isnan(affinity.relative_change(0., 0.))


def test_finite_tag_matches_first_order_on_quadratics():
    rng = np.random.default_rng(2)
    centers = rng.normal(size=(3, 6))
    theta = rng.normal(size=6)
    losses = lambda t: np.array([.5 * np.sum((t - c) ** 2) + 1 for c in centers])  # noqa: E731
    grads = theta - centers
    eta = 1e-5
    L = losses(theta)
    finite = np.stack([affinity.relative_change(L, losses(theta - eta * g)) for g in grads])
    linear = affinity.first_order(grads @ grads.T, L, eta)
    np.testing.assert_allclose(finite, linear, rtol=1e-3, atol=1e-9)
    assert (np.sign(finite) == np.sign(grads @ grads.T)).all()


def test_time_average_weights_checkpoints_equally():
    avg, count, steps = affinity.time_average({
        2000: [np.array([1.]), np.array([1.]), np.array([1.])], 4000: [np.array([4.])]})
    assert avg[0] == pytest.approx(2.5) and count[0] == 4 and steps[0] == 2
    avg, *_ = affinity.time_average({2000: [np.array([np.nan])], 4000: [np.array([3.])]})
    assert avg[0] == 3.


def _observation(step, batch, g_B, g_V, eta=.1, proxy=None):
    K, Kval, KV = g_B @ g_B.T, g_B @ g_V.T, g_V @ g_V.T
    LB, LV = np.full(len(g_B), 2.), np.full(len(g_B), 4.)
    out = {"step": step, "batch": batch, "draw": 0, "eta": eta, "K": K.tolist(),
           "Kval": Kval.tolist(), "KV": KV.tolist(), "L_B": LB.tolist(), "L_V": LV.tolist(),
           "na": {}, "layers": {"stem": {"K": K.tolist(), "Kval": Kval.tolist()}}, "proxy": {}}
    if proxy is not None:
        out["proxy"] = {"geo": {"valid": True, "loss": 2., "norm": float(np.linalg.norm(proxy)),
                                "dot_B": (g_B @ proxy).tolist()}}
    return out


def test_group_table_from_gram_matches_direct_computation():
    rng = np.random.default_rng(3)
    fams = list(families.CORE)
    obs = []
    for step in (2000, 4000):
        for b in range(3):
            obs.append(_observation(step, b, rng.normal(size=(5, 9)), rng.normal(size=(5, 9)),
                                    proxy=rng.normal(size=9)))
    rows = {r["group"]: r for r in analysis.group_table(obs, fams)}
    assert len(rows) == 25
    # Mean over observations then equal checkpoint weights, then incoming (TAG/ETAP order).
    per_step = {s: np.mean([.1 * np.array(o["Kval"]) / 4 for o in obs if o["step"] == s], 0)
                for s in (2000, 4000)}
    A = (per_step[2000] + per_step[4000]) / 2
    r = rows["J-T"]
    assert r["mean_incoming"] == pytest.approx((A[4, 0] + A[0, 4]) / 2)
    assert r["worst_incoming"] == pytest.approx(min(A[4, 0], A[0, 4]))
    a_geo = {s: np.mean([.1 * .5 * (np.array(o["proxy"]["geo"]["dot_B"])[[0, 4]].sum()) / 2
                         for o in obs if o["step"] == s]) for s in (2000, 4000)}
    assert r["A_geo"] == pytest.approx(np.mean(list(a_geo.values())))
    pairs, norms = analysis.pair_table(obs, fams)
    assert len(pairs) == 20 and all(0 <= p["GCR"] <= 1 for p in pairs)


# --------------------------------------------------------------------------- ranking
def test_midrank_ties_singletons_and_missing():
    assert ranking.midrank({"a": 1., "b": 1., "c": 3.}) == {"a": .25, "b": .25, "c": 1.}
    assert ranking.midrank({"a": 2., "b": None}) == {"a": .5, "b": None}


def _groups():
    rows = []
    for i, subset in enumerate(families.core_subsets((2, 3))):
        rows.append({"group": families.candidate_id(subset), "size": len(subset),
                     "mean_incoming": float(i % 7), "worst_incoming": float((3 * i) % 5),
                     "A_geo": float(i), "A_txt": None})
    return rows


def test_priority_is_within_size_and_drops_partially_missing_proxy():
    table = ranking.with_sensitivity(_groups())
    for size in (2, 3):
        rows = [r for r in table if r["size"] == size]
        assert sorted(r["rank_within_size"] for r in rows) == list(range(1, len(rows) + 1))
        assert all(r["proxies_used"] == ["A_geo"] for r in rows)
        for r in rows:
            assert r["P_priority"] == pytest.approx(.5 * r["R_tag"] + .5 * r["r_A_geo"])
    choice = ranking.choose_pairs(table)
    protected = {"J-T", "H-C_h", "H-W"}
    assert choice["P-best"] not in protected and choice["P-discord"] not in protected
    assert choice["P-best"] != choice["P-discord"]
    assert choice == ranking.choose_pairs(table)  # deterministic


def test_discordant_pair_without_proxy_uses_bottom_quartile_tag():
    rows = [r | {"A_geo": None} for r in _groups()]
    table = ranking.priority_table(rows)
    choice = ranking.choose_pairs(table)
    pairs = [r for r in table if r["size"] == 2 and r["group"] not in
             {"J-T", "H-C_h", "H-W", choice["P-best"]}]
    assert choice["P-discord"] == min(pairs, key=lambda r: (r["R_tag"], r["group"]))["group"]


def test_adaptive_triple_and_quad_require_trained_parents(tmp_path):
    table = ranking.priority_table(_groups() + [
        {"group": families.candidate_id(s), "size": 4, "mean_incoming": 1., "worst_incoming": 1.,
         "A_geo": 1., "A_txt": None} for s in families.core_subsets((4,))])
    assert ranking.adaptive_triple(table, trained=[]) is None
    triple = ranking.adaptive_triple(table, trained=["J-T"])
    assert set(families.families_of(triple["group"])) > {"J", "T"}
    assert triple["group"] not in {"H-C_h-T", "H-W-T"}
    assert ranking.adaptive_quad(table, "H-W-T", trained=[]) is None
    quad = ranking.adaptive_quad(table, "H-W-T", trained=["H-W-T"])
    assert set(families.families_of(quad["group"])) > {"H", "W", "T"}
    path = tmp_path / "priority.json"
    ranking.lock(path, {"rows": table})
    ranking.lock(path, {"rows": table})
    with pytest.raises(ValueError):
        ranking.lock(path, {"rows": table[1:]})


# --------------------------------------------------------------------------- transfer
def _arm(scale, n=30):
    rows = {}
    for i in range(n):
        base = 1 + .3 * np.sin(i)
        rows[f"phoenix/dev/day{i}-{i}"] = {k: scale * base * (1 + .01 * np.cos(3 * i)) for k in
                                           ("soke_dtw_jpe_hand", "soke_dtw_jpe_body",
                                            "soke_dtw_pa_jpe_hand", "soke_dtw_pa_jpe_body_ua")}
    return rows


def test_transfer_contrasts_and_classification():
    results = {name: {"per_clip": _arm(s), "score": math.log(s), "issues": []}
               for name, s in (("J-only", 1.), ("T-only", 1.01), ("J-T", .9))}
    row = transfer.group_contrasts("J-T", results, seed=17, draws=200)
    assert row["best_constituent"] == "J-only"
    assert row["delta_best"] == pytest.approx(-math.log(.9), rel=1e-6)
    assert row["transfer_vs_best"] == "positive"
    assert row["marginal"]["T"]["parent"] == "J-only"
    assert row["marginal"]["J"]["MC"] == pytest.approx(math.log(1.01 / .9), rel=1e-6)
    m = transfer.MARGIN
    assert transfer.classify(.5 * m, [-.5 * m, .9 * m]) == "redundant_under_budget"
    assert transfer.classify(-2 * m, [-3 * m, -1.5 * m]) == "negative"
    assert transfer.classify(2 * m, [-m, 3 * m]) == "uncertain"
    assert transfer.classify(2 * m, [m, 3 * m], guards_ok=False) == "uncertain"
    missing = transfer.group_contrasts("J-T", {k: results[k] for k in ("J-only", "J-T")},
                                       seed=17, draws=50)
    assert missing["transfer_vs_best"] == "unavailable"


def test_signal_validity_and_regret():
    priority = [{"group": g, "size": 2, "P_priority": p, "mean_incoming": p, "worst_incoming": p,
                 "R_tag": p} for g, p in (("J-T", .9), ("H-W", .5), ("H-C_h", .1), ("J-H", .3))]
    actual = [{"candidate": g, "size": 2, "q": q, "delta_best": d, "delta_global": d}
              for g, q, d in (("J-T", .3, .1), ("H-W", .2, .05), ("H-C_h", .1, -.1),
                              ("J-H", .25, .0))]
    rows = transfer.signal_validity(priority, actual)
    row = next(r for r in rows if r["scope"] == 2 and r["signal"] == "P_priority"
               and r["outcome"] == "q")
    assert row["n"] == 4 and row["spearman"] == pytest.approx(.8)
    rec = transfer.regret_and_recall(priority, actual)["2"]
    assert rec["best_observed"] == "J-T" and rec["regret_q"] == 0 and rec["recall_top1"]


# --------------------------------------------------------------------------- mask audit
def test_audit_detects_identical_laws_and_reports_geometry():
    def sample(ex, family, key):
        base = "J" if family in ("J", "J2") else family
        return families.sample_family(ex["observed"], base, key=key, fps=25, patch=2)

    examples = [{"id": f"c{i}", "draw": d, "key": (17, f"c{i}", d), "observed": OBSERVED,
                 "fps": 25, "patch": 2, "energy": np.linspace(0, 1, 48)}
                for i in range(6) for d in range(2)]
    records, summary = mask_audit.audit(examples, ["J", "J2", "T", "C_h"], sample)
    assert len(records) == 48
    assert summary["overlap"]["J|J2"]["identical_law"]
    assert not summary["overlap"]["J|T"]["identical_law"]
    assert summary["families"]["J"]["whole_trajectory_fraction"] == 1.0
    assert summary["families"]["T"]["part_slot_share"]["body"] == pytest.approx(10 / 40)
    assert summary["families"]["C_h"]["part_slot_share"]["body"] == 0
    assert summary["common_pool_fraction"] == 1.0


# --------------------------------------------------------------------------- extensions
def test_mam_pair_shares_counts_allocation_and_noise():
    rng = np.random.default_rng(4)
    observed = OBSERVED.copy()
    observed[5:9, 12] = False
    saliency = rng.uniform(0, 2, size=observed.shape)
    saliency[:, 30] = np.nan
    side = {"saliency": saliency}
    for draw in range(20):
        key = (9, draw)
        u = families.sample_family(observed, "Uj", key=key, fps=25, patch=2, sidecar=side)
        m = families.sample_family(observed, "Mj", key=key, fps=25, patch=2, sidecar=side)
        assert u.hidden.sum() == m.hidden.sum()
        for part in (slice(0, 10), slice(10, 25), slice(25, 40)):
            assert u.hidden[:, part].sum() == m.hidden[:, part].sum()
        assert not (u.hidden & ~observed).any() and not (m.hidden & ~observed).any()
        eta1 = extensions.joint_patch(observed, "Mj", v2masks.rng_for(*key, "MAM", 0), saliency,
                                      {"eta": 1.0})[0]
        np.testing.assert_array_equal(eta1, u.hidden)  # eta = 1 is exactly Uj
        flat = extensions.joint_patch(observed, "Mj", v2masks.rng_for(*key, "MAM", 0),
                                      np.ones_like(saliency), {"eta": .5})[0]
        np.testing.assert_array_equal(flat, u.hidden)  # static motion -> uniform
    high = np.zeros_like(saliency)
    high[:, :10] = 2.
    hits = [families.sample_family(OBSERVED, "Mj", key=(1, d), fps=25, patch=2,
                                   sidecar={"saliency": high}, extensions={"eta": 0.}).hidden
            for d in range(5)]
    assert all(h[:, :10].sum() >= 1 for h in hits)


def test_kin_windows_protect_anchors_and_controls_match():
    anchors = [0, 6, 13, 20, 30, 39, 47]
    side = {"anchors": anchors}
    for draw in range(40):
        key = (2, draw)
        ka = families.sample_family(OBSERVED, "KA", key=key, fps=25, patch=2, sidecar=side)
        k0a = families.sample_family(OBSERVED, "K0A", key=key, fps=25, patch=2, sidecar=side)
        kb = families.sample_family(OBSERVED, "KB", key=key, fps=25, patch=2, sidecar=side)
        assert not ka.fallback and not kb.fallback
        rows = np.flatnonzero(ka.hidden.any(-1))
        assert ka.hidden[rows].all()  # all 40 joints
        assert sum(a in rows for a in anchors) == 1 and 0 not in rows and 47 not in rows
        assert k0a.span == ka.span and k0a.hidden.sum() == ka.hidden.sum()
        brows = np.flatnonzero(kb.hidden.any(-1))
        assert not set(brows) & set(anchors) and 1 <= len(brows) <= 4
        left = max(a for a in anchors if a < brows[0])
        assert all(a not in range(left, brows[-1] + 1) for a in anchors if a != left)
    pseudo = extensions.pseudo_anchors(anchors, np.random.default_rng(0))
    assert pseudo[0] == 0 and pseudo[-1] == 47 and len(pseudo) == len(anchors)
    assert sorted(np.diff(pseudo)) == sorted(np.diff(anchors))
    none = families.sample_family(OBSERVED, "KA", key=(1,), fps=25, patch=2, sidecar={"anchors": [0, 47]})
    assert none.fallback


def test_replacement_policies_follow_protocol_examples():
    hct = extensions.replacement_policies(families.equal_mixture(("H", "C_h", "T")))
    third = 100 / 3
    assert hct["Ext-M1"] == pytest.approx({"H": third, "C_h": third, "T": third / 2,
                                           "Mj": third / 2})
    assert hct["Ext-K1"] == pytest.approx({"H": third, "C_h": third, "KA": third / 2,
                                           "KB": third / 2})
    assert set(hct["Ext-M0"]) - {"Uj"} == set(hct["Ext-M1"]) - {"Mj"}
    j = extensions.replacement_policies({"J": 100})
    assert j["Ext-M1"] == {"J": 75., "Mj": 25.}
    assert j["Ext-K1"] == {"J": 75., "KA": 12.5, "KB": 12.5}
    assert j["Ext-X08-11"] == {"J": 60., "KA": 10., "KB": 10., "Mj": 20.}
    assert hct["Ext-Cs"] == pytest.approx({"H": third, "Cs": third, "T": third})
    for rows in (hct, j):
        assert all(math.isclose(sum(w.values()), 100) for w in rows.values())


def test_short_cam_keeps_hand_context_on_both_sides():
    for draw in range(30):
        m = families.sample_family(OBSERVED, "Cs", key=(4, draw), fps=25, patch=2)
        rows = np.flatnonzero(m.hidden.any(-1))
        assert 2 <= len(rows) <= 5 and rows[0] >= 1 and rows[-1] <= 46
        joints = set(np.flatnonzero(m.hidden.any(0)))
        assert joints in ({*range(10, 25)}, {*range(25, 40)})


def test_saliency_responds_to_fingers_not_static_body_and_crops():
    n = 10
    local = np.zeros((n, 40))
    local[:, 12] = 1.
    feats = {"local": local, "path": np.zeros((n, 2)), "orientation": np.zeros((n, 2))}
    scales = {"finger": .5, "body": 1., "path": 1., "orientation": 1.}
    s = sidecar.saliency(feats, scales)
    assert s.shape == (n + 1, 40)
    assert s[:, 12].min() == pytest.approx(.60 * 2.0)  # clipped at 2 and weighted
    assert (s[:, :10] == 0).all()
    disabled = sidecar.saliency(feats, scales | {"path": 0.})
    assert disabled[:, 12].min() == pytest.approx(2 * .60 / .75)
    item = {"crop_offset": 3, "indices": np.arange(3, 9)}
    native = {"saliency": s, "anchors": [0, 4, 5, 8, 10], "modes": ["greedy"]}
    cropped = sidecar.crop_sidecar(native, item, 2)
    assert cropped["saliency"].shape == (3, 40)
    assert cropped["anchors"] == [0, 1, 2]


# --------------------------------------------------------------------------- measurement
OPTIONS = dict(width=16, heads=4, dropout=0.1, local_blocks=1, global_blocks=1)


def _model():
    torch.manual_seed(0)
    encoder = Encoder(torch.ones(40, 40, dtype=torch.long), 2, **OPTIONS)
    model = JEPA(encoder, width=16, heads=4, blocks=1, dropout=0.1)
    with torch.no_grad():  # a teacher different from the online encoder
        for p in model.teacher.parameters():
            p.add_(.01 * torch.randn_like(p))
    return model


def _cpu_batch(seed, lengths=(30, 26, 22)):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i, t in enumerate(lengths):
        a = torch.ones(t, 40, dtype=torch.bool)
        a[2:4, 12] = False
        item = {"v2_key": f"phoenix/clip{seed}-{i}", "crop_offset": 0, "nominal_fps": 25.,
                "source_fps": 25., "indices": np.arange(t), "src": "phoenix"}
        rows.append((torch.randn(t, 40, 6, generator=g), a, item))
    return collate(rows, 2)


def _meter(model):
    trainer = SimpleNamespace(normalized=lambda b: b.x.masked_fill(~b.available[..., None], 0))
    return measure.Meter(trainer, model, families.CORE, eta=1e-2, seed=17)


def test_cached_teacher_loss_equals_model_forward():
    model = _model().eval()
    cpu = _cpu_batch(1)
    meter = _meter(model)
    masks = meter.masks(cpu, "B", 0, 0)
    teacher = measure.teacher_targets(model, cpu.x, cpu)
    for family in families.CORE:
        visible = masks[family][0]
        ours = measure.jepa_loss(model, cpu.x, cpu, visible, teacher)
        ref, _ = model(cpu.x, cpu, visible)
        torch.testing.assert_close(ours, ref)


def test_observation_gram_matches_explicit_group_gradient_and_state_is_untouched():
    model = _model().train()
    meter = _meter(model)
    torch.manual_seed(123)
    expected_rng = torch.rand(3)
    torch.manual_seed(123)
    with measure.frozen_measurement(model):
        assert not model.training
        record, cache = meter.observe({"step": 4000, "batch": 0, "draw": 0},
                                      _cpu_batch(2), _cpu_batch(3))
        pairs = meter.finite_pairs({"step": 4000, "batch": 0, "draw": 0}, cache,
                                   step_size=None, track="heldout", mode="sgd")
        group_rows, g_S = meter.finite_group({"step": 4000, "batch": 0, "draw": 0}, cache,
                                             families.equal_mixture(("H", "T")), "H-T")
    assert model.training
    torch.testing.assert_close(torch.rand(3), expected_rng)  # RNG forked, not consumed
    K = affinity.array(record["K"])
    assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-6 * np.abs(K).max()
    # Explicit gradient of the p-weighted family loss equals sum_i p_i g_i (Gram identity).
    x, sub, visible, teacher = cache["ctx_B"]
    p = {"H": .5, "T": .5}
    params = list(meter.layout.params.values())
    model.eval()
    total = sum(w * measure.jepa_loss(model, x, sub, visible[f], teacher) for f, w in p.items())
    flat, _ = meter.layout.flatten(torch.autograd.grad(total, params, allow_unused=True))
    idx = [families.CORE.index(f) for f in p]
    combo = .5 * cache["G_B"][idx[0]] + .5 * cache["G_B"][idx[1]]
    torch.testing.assert_close(flat, combo, rtol=1e-4, atol=1e-7)
    stats = affinity.group_gradient(K, affinity.weight_vector(p, list(families.CORE)))
    assert stats["norm"] == pytest.approx(float(flat.double().norm()), rel=1e-5)
    # Finite lookahead through functional_call equals mutating a copy of the encoder.
    i, j = 1, 4
    clone = _model()
    clone.load_state_dict(model.state_dict())
    clone.eval()
    with torch.no_grad():
        for name, param in clone.online.named_parameters():
            param.add_(-1e-2 * cache["G_B"][i][meter.layout.slices[name]].view_as(param))
    xv, subv, visv, tv = cache["ctx_V"]
    after = float(measure.jepa_loss(clone, xv, subv, visv[families.CORE[j]], tv))
    assert pairs["L_after"][i][j] == pytest.approx(after, rel=1e-5)
    assert all(p.grad is None for p in model.parameters())
    assert len(group_rows) == 4 and torch.isfinite(g_S).all()


def test_measurement_refuses_mutation():
    model = _model()
    with pytest.raises(RuntimeError):
        with measure.frozen_measurement(model):
            with torch.no_grad():
                next(model.online.parameters()).add_(1.)


def test_bank_pairs_length_strata_and_is_deterministic():
    def clip(i, n, split):
        return SimpleNamespace(key=f"phoenix/{split}{i}", item={"src": "phoenix"},
                               indices=np.arange(n), split=split, paired_indices=np.arange(n))
    train = [clip(i, 50 + 7 * i, "train") for i in range(40)]
    dev = [clip(i, 45 + 5 * i, "val") for i in range(10)]
    a = measure.build_bank(train, dev, batches=4, batch_size=4, crops=(40, 60), seed=17)
    b = measure.build_bank(train, dev, batches=4, batch_size=4, crops=(40, 60), seed=17)
    assert a == b and len(a["batches"]) == 4
    keys_B = [r["key"] for e in a["batches"] for r in e["B"]]
    assert len(set(keys_B)) == 16 and not set(keys_B) & {c.key for c in dev}
    assert all(r["key"].startswith("phoenix/val") for e in a["batches"] for r in e["V"])


# --------------------------------------------------------------------------- orchestration
def test_config_and_policy_resolution():
    from methods.multimask_jepa_rae.affinity_v3 import study

    cfg = study.config(None)
    assert cfg["reference"]["checkpoints"][-1] == cfg["reference"]["cap"] == 12000
    assert study.resolve("H-C_h-T", cfg) == pytest.approx({"H": 100 / 3, "C_h": 100 / 3,
                                                           "T": 100 / 3})
    assert study.resolve("C0", cfg) == v2masks.policy("C0")  # legacy row is exact v2
    custom = cfg | {"custom_policies": {"Ext-M1": {"H": 50, "T": 25, "Mj": 25}}}
    assert study.resolve("Ext-M1", custom) == {"H": 50., "T": 25., "Mj": 25.}
    with pytest.raises(KeyError):
        study.resolve("J-Q", cfg)


def _fake_trainer():
    import types

    from methods.multimask_jepa_rae.affinity_v3 import study

    t = SimpleNamespace(hp={"patch": 2}, seed=17, r_bank=BANK, sidecars=None,
                        extension_options={}, device=torch.device("cpu"))
    t.sidecar_for = types.MethodType(study.AffinityTrainer.sidecar_for, t)
    t.masks = types.MethodType(study.AffinityTrainer.masks, t)
    return t


def test_trainer_sampler_draws_one_family_per_example():
    from methods.multimask_jepa_rae.affinity_v3 import study

    t = _fake_trainer()
    cpu = _cpu_batch(5, lengths=(40, 40, 40, 40, 40, 40))
    for row, item in enumerate(cpu.items):
        item["draw"] = (3, row)
    weights = families.equal_mixture(("H", "C_h", "T"))
    visible, drawn = t.masks(cpu, None, weights)
    assert {f for _, f in drawn} <= set(weights)
    for row, (_, family) in enumerate(drawn):
        item = cpu.items[row]
        key = (17, item["draw"], item["v2_key"], 0)
        observed = observed_patches(cpu.available[row], 2)
        m = families.sample_policy(observed, weights, key=key, fps=25., patch=2, bank=BANK)
        expect = cpu.available[row] & ~torch.from_numpy(m.hidden.repeat(2, axis=0)[:40])
        assert torch.equal(visible[row], expect) and m.requested == family
    fixed, drawn = t.masks(cpu, None, weights, fixed=True)
    assert {f for _, f in drawn} <= set(study.FIXED)
    again, _ = t.masks(cpu, None, weights, fixed=True)
    assert torch.equal(fixed, again)


def test_promotion_keeps_reference_controls_and_rescue(tmp_path):
    from methods.multimask_jepa_rae.affinity_v3 import study

    s = object.__new__(study.AffinityStudy)
    s.cfg = study.config(None)
    s.output = tmp_path
    s.trainer = SimpleNamespace(seed=17)
    (tmp_path / "seed17").mkdir()
    prio = [{"group": g, "size": 2, "P_priority": p} for g, p in
            (("J-T", .9), ("H-W", .1), ("H-C_h", .5))]
    ranking.lock(tmp_path / "seed17" / "group_priority.json", {"rows": prio})
    rows = {n: {"score": sc, "issues": []} for n, sc in
            (("J-only", 0.), ("T-only", -.01), ("H-only", .02), ("W-only", .03),
             ("C_h-only", .04), ("J-T", -.05), ("H-W", -.04), ("H-C_h", .01))}
    groups = [{"candidate": "J-T", "best_constituent": "T-only",
               "marginal": {"J": {"parent": "T-only"}, "T": {"parent": "J-only"}}},
              {"candidate": "H-W", "best_constituent": "H-only",
               "marginal": {"H": {"parent": "W-only"}, "W": {"parent": "H-only"}}}]
    previous = {"candidates": rows, "groups": groups,
                "priority_to_generation": {"spearman": .9}}
    chosen, reasons = s.promote(previous, 5, "B")
    assert chosen[0] == "J-only" and len(chosen) <= 5
    assert {"J-T", "T-only"} <= set(chosen)  # group enters with its best constituent
    assert reasons["H-W"].startswith("rescue")  # no room for its controls as a ranked arm
    assert "no transfer claim" in reasons["H-W"]  # low priority, second-best pair outcome
    assert reasons["H-C_h"] == "ranked by E_geo among feasible arms"
    rescue = [n for n, r in reasons.items() if isinstance(r, str) and r.startswith("rescue")]
    assert rescue == ["H-W"] and len(chosen) == 5
    wide, why = s.promote(previous | {"priority_to_generation": {"spearman": .1}}, 5, "B")
    assert why["_cap"]["cap"] == 6 and len(wide) <= 6


def test_encoder_plus_predictor_scope_metadata_and_finite_proxy():
    model = _model()
    trainer = SimpleNamespace(normalized=lambda b: b.x)
    cpu_B, cpu_V = _cpu_batch(7, lengths=(40, 44, 48)), _cpu_batch(8, lengths=(40, 44, 48))

    class _DummyGeo:
        valid = True
        sha256 = "dummy"

        def loss(self, trainer, h, x, cpu, batch):
            return h.square().mean(), {}

    meter = measure.Meter(trainer, model, ("J", "T"), eta=1e-3, seed=17, min_rows=2,
                          sample_options={"bank": BANK}, scope="encoder+predictor",
                          geo=_DummyGeo())
    with measure.frozen_measurement(model):
        obs, cache = meter.observe({"step": 10, "batch": 0, "draw": 0}, cpu_B, cpu_V, cpu_V)
        assert obs["predictor"] == "included"
        assert obs["parameters"] == "online_encoder+predictor"
        rows = meter.finite_proxy({"step": 10, "batch": 0, "draw": 0},
                                  cache["G_B"].mean(0), "J-T", cpu_V)
    assert len(rows) == 1 and rows[0]["proxy"] == "geo"
    assert np.isfinite(rows[0]["L_before"]) and np.isfinite(rows[0]["L_after"])


def test_mask_audit_one_sided_anchor_ignores_non_anchor_notes():
    obs = np.ones((24, 40), dtype=bool)
    rm_draw = families.sample_family(
        obs, "Rm", key=(17, 0, "clip", 0), fps=25., patch=2,
        extensions={"rmatch_source": {"J": 100.0}},
    )
    assert rm_draw.note.startswith("source=")
    row, _ = mask_audit.record(rm_draw, obs, fps=25., patch=2)
    summary = mask_audit.summarize([{"family": "Rm"} | row], ["Rm"], {}, {"Rm": []}, [True])
    assert summary["families"]["Rm"]["one_sided_anchor_fraction"] == 0.0
