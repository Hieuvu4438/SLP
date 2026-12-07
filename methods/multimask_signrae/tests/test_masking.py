"""Tests for Mask Library v2, legacy trajectory parity, pairing, and motion-event calibration."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from methods.multimask_signrae.data import (
    ARM_CHAINS,
    N_GROUPS,
    N_MANUAL_GROUPS,
    madis_crop_indices,
)
from methods.multimask_signrae.masking import (
    FAMILIES,
    POLICIES,
    MaskPolicy,
    is_legal_mask,
    motion_energy_and_events,
    resolve_policy,
    sample_legacy_group_mask,
    sample_v2_mask,
)


def test_all_policies_valid_and_reject_invalid():
    for name in POLICIES:
        w = resolve_policy(name)
        assert np.isclose(sum(w.values()), 100.0)
        assert all(v > 0 for v in w.values())

    with pytest.raises(ValueError):
        resolve_policy("unknown_policy")
    with pytest.raises(ValueError):
        resolve_policy("custom", {"H": 50, "C": 40})  # sums to 90
    with pytest.raises(ValueError):
        resolve_policy("custom", {"H": 50, "UNKNOWN": 50})
    with pytest.raises(ValueError):
        resolve_policy("custom", {"H": 100, "C": 0})


def test_all_13_families_legal_invariants_p1_and_p2():
    events = (12, 26, 40, 54)
    for patch in (1, 2):
        k = 64 // patch
        ev = tuple(e // patch for e in events)
        energy = np.linspace(0.1, 1.0, k, dtype=np.float32)
        obs = np.ones((k, N_MANUAL_GROUPS), dtype=bool)
        for fam in (*FAMILIES, "C_hand"):
            for d in range(8):
                sample = sample_v2_mask(
                    obs, {fam: 100.0}, key=(17, d, "clip0", 0), fps=25.0,
                    patch=patch, events=ev, energy=energy,
                )
                S = sample.hidden & obs
                O = (~sample.hidden) & obs
                assert not (S & O).any()
                assert np.array_equal(S | O, obs)
                assert int(S.sum()) >= 2
                assert int(O.sum()) >= int(np.ceil(0.20 * obs.sum()))
                assert is_legal_mask(sample.hidden, obs, sample.effective)


def test_factorial_pairing_c0_c1_c2_c3_and_c4_c8():
    obs = np.ones((60, N_MANUAL_GROUPS), dtype=bool)
    events = (12, 24, 38, 48)
    energy = np.abs(np.sin(np.linspace(0, 8, 60))).astype(np.float32)

    w0 = resolve_policy("C0")
    w1 = resolve_policy("C1")
    w2 = resolve_policy("C2")
    w3 = resolve_policy("C3")
    w4 = resolve_policy("C4")
    w8 = resolve_policy("C8")

    # Verify identical cumulative slot ordering across C0/C1/C2/C3 and C4/C8.
    assert list(w0.values()) == list(w1.values()) == list(w2.values()) == list(w3.values())
    assert list(w4.values()) == list(w8.values())

    for d in range(30):
        key = (17, d, "phx/clip_a", 0)
        m0 = sample_v2_mask(obs, w0, key=key, fps=25.0, patch=1, events=events)
        m1 = sample_v2_mask(obs, w1, key=key, fps=25.0, patch=1, events=events)
        m2 = sample_v2_mask(obs, w2, key=key, fps=25.0, patch=1, events=events)
        m3 = sample_v2_mask(obs, w3, key=key, fps=25.0, patch=1, events=events)
        pair_map = {"H": "H", "C": "C", "S": "S", "S0": "S", "B": "B", "B0": "B", "R": "R"}
        assert pair_map[m0.requested] == pair_map[m1.requested] == pair_map[m2.requested] == pair_map[m3.requested]
        # When S or B is drawn, paired S0/B0 must have identical target slot count (matched severity).
        if m0.requested in ("S", "B") and not m0.fallback and not m1.fallback:
            assert int(m0.hidden.sum()) == int(m1.hidden.sum())

        m4 = sample_v2_mask(obs, w4, key=key, fps=25.0, patch=1, energy=energy)
        m8 = sample_v2_mask(obs, w8, key=key, fps=25.0, patch=1, energy=energy)
        assert (m4.requested == "T") == (m8.requested == "E(T)")
        if m4.requested == "T":
            assert m4.span == m8.span


def test_manual_only_never_masks_face_and_legacy_parity():
    lengths = torch.tensor([48, 64])
    for pname in ("C0", "C4", "C7", "J-only", "R-only", "R0N_TRAJ"):
        pol = MaskPolicy(pname, manual_only=True)
        gm, recs = pol.sample_batch(lengths, seed=17, draw_index=0)
        assert gm.shape == (2, 64, N_GROUPS)
        assert not gm[..., N_MANUAL_GROUPS:].any(), f"{pname} masked face groups!"
        assert not gm[0, 48:, :].any(), f"{pname} masked padded frames!"
        assert len(recs) == 2

    # R0_TRAJ legacy allows face groups and matches sample_legacy_group_mask.
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    raw = sample_legacy_group_mask(8, 0.3, {"joint": 0.4, "chain": 0.4, "hand": 0.2}, g1, manual_only=False)
    pol_r0 = MaskPolicy("R0_TRAJ", manual_only=False)
    gm_r0, _ = pol_r0.sample_batch(torch.full((8,), 40), seed=42, legacy_generator=g2)
    assert torch.equal(gm_r0[:, 0, :], raw)


def test_arm_chains_verified_and_w_nested():
    # ARM_CHAINS must be (left_shoulder, left_elbow, left_wrist) and right counterparts.
    assert ARM_CHAINS == ((4, 6, 8), (5, 7, 9))
    obs = np.ones((50, N_MANUAL_GROUPS), dtype=bool)
    seen_sets = set()
    for d in range(40):
        m = sample_v2_mask(obs, {"W": 100.0}, key=(17, d, "w_test", 0), fps=25.0)
        joints = tuple(np.flatnonzero(m.hidden.any(axis=0)).tolist())
        seen_sets.add(joints)
        assert joints in {(8,), (6, 8), (4, 6, 8), (9,), (7, 9), (5, 7, 9)}
    assert len(seen_sets) >= 4


def test_motion_energy_events_and_madis_crop_indices():
    t = 100
    raw = np.zeros((t, 133), dtype=np.float32)
    # Create two clear motion bursts separated by a calm valley around frame 50.
    x = np.linspace(0, 2 * np.pi, t)
    burst = np.sin(x) ** 2
    raw[:, 30:120] = np.cumsum(burst)[:, None] * 0.05
    events, energy, smooth = motion_energy_and_events(
        raw, np.arange(t), source_fps=25.0, patch=1, threshold=0.35
    )
    assert len(energy) == t
    assert len(smooth) == t - 1
    assert len(events) >= 1

    idx_short, res_s = madis_crop_indices(25)
    assert len(idx_short) == 40 and res_s is True
    idx_mid, res_m = madis_crop_indices(75)
    assert len(idx_mid) == 72 and res_m is False
    idx_long, res_l = madis_crop_indices(450)
    assert len(idx_long) == 400 and res_l is True
