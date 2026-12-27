import pytest

from slp.evaluation import evaluate
from slp.evaluation.metrics import accuracy, macro_f1


def test_accuracy():
    assert accuracy([0, 1, 1, 2], [0, 1, 2, 2]) == pytest.approx(0.75)


def test_macro_f1_perfect_and_known():
    assert macro_f1([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    # class0: tp=1 fp=0 fn=1 -> 2/3 ; class1: tp=1 fp=1 fn=0 -> 2/3
    assert macro_f1([0, 1, 1], [0, 0, 1]) == pytest.approx(2 / 3)


def test_evaluate_length_mismatch():
    with pytest.raises(ValueError):
        evaluate([0, 1], [0], ["accuracy"])


# --------------------------------------------------------------- SLP metrics
import numpy as np  # noqa: E402

from slp.evaluation.metrics import (  # noqa: E402
    _dtw, _pairwise_jpe, dtw_cost, dtw_jpe, dtw_jpe_norm, sibleu4, sibleu_unigram)


def _seq(T, J=4, seed=0):
    return np.random.default_rng(seed).normal(size=(T, J, 3))


def test_dtw_identical_is_zero():
    x = _seq(10)
    assert dtw_jpe([x], [x]) == pytest.approx(0.0)
    assert dtw_jpe_norm([x], [x]) == pytest.approx(0.0)


def test_dtw_root_translation_invariant():
    x = _seq(8)
    assert dtw_jpe([x + np.array([1.0, -2.0, 3.0])], [x]) == pytest.approx(0.0, abs=1e-9)


def test_dtw_cost_known_example():
    # optimal path (0,0)->(1,1)->(2,1): 0 + 0 + 0 = 0 with 3 steps
    cost = np.array([[0.0, 5.0], [5.0, 0.0], [9.0, 0.0]])
    acc, n = dtw_cost(cost)
    assert acc == pytest.approx(0.0) and n == 3
    cost = np.array([[1.0, 2.0], [3.0, 4.0]])
    acc, n = dtw_cost(cost)  # diagonal 1+4=5 (vs 1+2+4, 1+3+4)
    assert acc == pytest.approx(5.0) and n == 2


@pytest.mark.parametrize("shape", [(1, 7), (12, 1), (15, 13), (13, 15)])
def test_dtw_rows_match_vectorized_trace_with_ties(shape):
    costs = np.random.default_rng(523).integers(0, 5, size=shape).astype(float)
    assert dtw_cost(costs) == _dtw(costs, trace=True)[:2]


def test_dtw_norm_equals_accumulated_over_path():
    x, y = _seq(6, seed=1), _seq(9, seed=2)
    acc, n = dtw_cost(_pairwise_jpe(x, y))
    assert dtw_jpe([x], [y]) == pytest.approx(acc)
    assert dtw_jpe_norm([x], [y]) == pytest.approx(acc / n)
    assert max(len(x), len(y)) <= n <= len(x) + len(y) - 1


def test_dtw_accumulated_scales_with_length_norm_does_not():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 4, 3))
    off = np.zeros((1, 4, 3)); off[0, 1:, 0] = 0.1  # constant 7.5 cm offset on 3 of 4 joints
    short_t, long_t = np.repeat(base, 10, 0), np.repeat(base, 40, 0)
    short_p, long_p = short_t + off, long_t + off
    assert dtw_jpe([long_p], [long_t]) == pytest.approx(4 * dtw_jpe([short_p], [short_t]))
    assert dtw_jpe_norm([long_p], [long_t]) == pytest.approx(dtw_jpe_norm([short_p], [short_t]))


def test_sibleu_unigram_matches_madis_formula_and_is_order_free():
    ref = [[1, 2, 3, 4]]
    assert sibleu_unigram([[1, 2, 3, 4]], ref) == pytest.approx(100.0)
    assert sibleu_unigram([[4, 3, 2, 1]], ref) == pytest.approx(100.0)  # order ignored
    # hyp shorter: overlap 2 / hyp 2, BP = exp(1 - 4/2)
    assert sibleu_unigram([[1, 9]], ref) == pytest.approx(100 * np.exp(-1) * 0.5)


def test_sibleu4_is_order_sensitive():
    ref = [[1, 2, 3, 4, 5, 6]]
    assert sibleu4([[1, 2, 3, 4, 5, 6]], ref) == pytest.approx(100.0)
    assert sibleu4([[6, 5, 4, 3, 2, 1]], ref) == pytest.approx(0.0)


# ------------------------------------------------------ SOKE protocol metrics
from slp.evaluation.metrics import pairwise_part_cost  # noqa: E402


def _soke_rigid_align(A, B):
    """Verbatim port of SOKE mGPT/utils/human_models.rigid_transform_3D + rigid_align."""
    n, _ = A.shape
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb) / n
    U, s, V = np.linalg.svd(H)
    R = V.T @ U.T
    if np.linalg.det(R) < 0:
        s[-1] = -s[-1]
        V[2] = -V[2]
        R = V.T @ U.T
    c = 1 / np.var(A, axis=0).sum() * np.sum(s)
    t = -(c * R) @ ca + cb
    return ((c * R) @ A.T).T + t


def _soke_l2_dist_align(x, y, wanted=None, align_idx=None):
    x = _soke_rigid_align(x, y) if align_idx is None else x - x[align_idx:align_idx + 1] + y[align_idx:align_idx + 1]
    if wanted is not None:
        x, y = x[wanted], y[wanted]
    return np.mean(np.sqrt(((x - y) ** 2).sum(axis=1)))


@pytest.mark.parametrize("align,idx", [("root", 0), ("procrustes", None)])
@pytest.mark.parametrize("wanted", [None, [1, 3, 4]])
def test_pairwise_part_cost_matches_soke(align, idx, wanted):
    g, r = _seq(5, J=6, seed=1), _seq(7, J=6, seed=2)
    ref = np.array([[_soke_l2_dist_align(a, b, wanted, idx) for b in r] for a in g])
    np.testing.assert_allclose(pairwise_part_cost(g, r, wanted, align), ref, rtol=1e-6, atol=1e-9)


def test_procrustes_cost_similarity_invariant():
    from scipy.spatial.transform import Rotation

    x = _seq(4, J=8, seed=3)
    R = Rotation.from_rotvec([0.3, -1.2, 0.7]).as_matrix()
    y = 2.5 * x @ R.T + np.array([1.0, -2.0, 0.5])
    assert np.allclose(np.diag(pairwise_part_cost(x, y, None, "procrustes")), 0, atol=1e-8)
    assert dtw_cost(pairwise_part_cost(x, y, None, "procrustes"))[0] == pytest.approx(0, abs=1e-7)


def _has_smplx():
    from slp.evaluation.smplx_fk import smplx_dir, stats_dir
    try:
        import smplx  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return (smplx_dir() / "smplx" / "SMPLX_NEUTRAL.npz").exists() and (stats_dir() / "mean.pt").exists()


@pytest.mark.skipif(not _has_smplx(), reason="licensed SMPL-X model / SOKE stats not available")
def test_soke_metrics_end_to_end():
    from slp.evaluation import evaluate
    from slp.evaluation.smplx_fk import default_fk

    rng = np.random.default_rng(0)
    gt = [rng.normal(scale=0.3, size=(12, 133)).astype(np.float32) for _ in range(2)]
    j, lh, rh = default_fk()(gt[0])
    assert j.shape == (12, 144, 3) and lh.shape == (12, 21, 3) and rh.shape == (12, 21, 3)
    names = ["soke_dtw_jpe_all", "soke_dtw_jpe_body", "soke_dtw_jpe_hand",
             "soke_dtw_pa_jpe_all", "soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_hand",
             "soke_dtw_pa_jpe_body_ua"]
    same = evaluate(gt, gt, names)
    assert all(v == pytest.approx(0, abs=1e-6) for v in same.values())
    noisy = [g + rng.normal(scale=0.5, size=g.shape).astype(np.float32) for g in gt]
    res = evaluate(noisy, gt, names)
    assert all(v > 0 for v in res.values())


@pytest.mark.skipif(not _has_smplx(), reason="licensed SMPL-X model / SOKE stats not available")
def test_soke_pa_body_upper_aligned_bounded_by_root_aligned():
    """Similarity fit on the evaluated joints (least squares) should not exceed root alignment here."""
    from slp.evaluation import evaluate

    rng = np.random.default_rng(1)
    gt = [rng.normal(scale=0.3, size=(10, 133)).astype(np.float32) for _ in range(2)]
    noisy = [g + rng.normal(scale=0.5, size=g.shape).astype(np.float32) for g in gt]
    r = evaluate(noisy, gt, ["soke_dtw_jpe_body", "soke_dtw_pa_jpe_body_ua"])
    assert 0 < r["soke_dtw_pa_jpe_body_ua"] <= r["soke_dtw_jpe_body"] + 1e-9


# ------------------------------------------------ calibration metrics (docs/proposal7 M1/M2)
from slp.evaluation.metrics import (  # noqa: E402
    frechet_distance, frontier_effect, lowpass_kinematics, paired_bootstrap_ci, r_precision,
    cluster_bootstrap_ci)


def test_lowpass_kinematics_constant_velocity_and_static():
    T = 300
    v = np.array([0.01, -0.02, 0.005])
    pts = (np.arange(T)[:, None, None] * v[None, None]).repeat(4, 1)  # [T,4,3]
    sp, ac = lowpass_kinematics(pts, sigma=2.0)
    assert sp == pytest.approx(np.linalg.norm(v), rel=0.02)  # borders flatten only a few frames
    assert ac < 0.05 * np.linalg.norm(v)
    assert lowpass_kinematics(np.ones((50, 3, 3)), 2.0) == (0.0, 0.0)
    # the low-pass removes frame-level jitter: raw speed of white noise >> filtered speed
    noise = np.random.default_rng(0).normal(scale=0.01, size=(400, 5, 3))
    assert lowpass_kinematics(noise, 2.0)[0] < 0.3 * lowpass_kinematics(noise, 0.0)[0]


def test_r_precision_perfect_and_chance():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(320, 16))
    r = r_precision(e, e)
    assert r["R@1"] == 1.0 and r["R@3"] == 1.0
    chance = r_precision(e, rng.normal(size=(320, 16)))
    assert chance["R@1"] < 0.12 and chance["R@3"] < 0.25  # 1/32 and 3/32 in expectation
    with pytest.raises(ValueError):
        r_precision(e[:10], e[:10])


def test_frechet_distance_known_values():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5000, 4))
    assert frechet_distance(a, a) == pytest.approx(0.0, abs=1e-6)
    shift = np.array([1.0, 0, 0, 0])
    assert frechet_distance(a, a + shift) == pytest.approx(1.0, abs=1e-6)  # covariance unchanged
    assert frechet_distance(a, 2 * a) == pytest.approx(4 * 1.0, rel=0.05)  # tr(C) + tr(4C) - 2 tr(2C) = tr(C)


def test_paired_bootstrap_ci():
    m, lo, hi = paired_bootstrap_ci(np.full(100, -0.2))
    assert m == lo == hi == pytest.approx(-0.2)
    d = np.random.default_rng(1).normal(loc=0.5, scale=1.0, size=400)
    m, lo, hi = paired_bootstrap_ci(d)
    assert lo < m < hi and lo > 0.3 and hi < 0.7


def test_frontier_effect_interpolates_at_matched_speed():
    # reference shrunk by a = 0, 0.1, 0.2: speeds 3, 2, 1 ; per-sequence scores (2 sequences)
    F = np.array([[10.0, 20.0], [9.0, 18.0], [8.5, 17.0]])
    speeds = np.array([3.0, 2.0, 1.0])
    eff, clamped = frontier_effect([8.0, 18.0], 1.5, F, speeds)  # halfway between a=0.1 and a=0.2
    assert not clamped and np.allclose(eff, [8.0 - 8.75, 18.0 - 17.5])
    eff, clamped = frontier_effect([9.0, 21.0], 3.5, F, speeds)  # faster than the reference
    assert clamped and np.allclose(eff, [-1.0, 1.0])
    with pytest.raises(ValueError):
        frontier_effect([1.0], 1.0, F[:1], speeds[:1])


@pytest.mark.skipif(not _has_smplx(), reason="licensed SMPL-X model / SOKE stats not available")
def test_kinematic_ratio_metrics():
    from slp.evaluation import evaluate

    rng = np.random.default_rng(2)
    base = np.cumsum(rng.normal(scale=0.05, size=(2, 60, 133)), 1).astype(np.float32)
    gt = [b for b in base]
    names = ["soke_speed_ratio_body", "soke_speed_ratio_hand", "soke_accel_ratio_body", "soke_accel_ratio_hand"]
    same = evaluate(gt, gt, names)
    assert all(v == pytest.approx(1.0) for v in same.values()), same
    still = [np.repeat(g[:1], len(g), 0) for g in gt]  # frozen pose: no motion at all
    frozen = evaluate(still, gt, names)
    assert all(v == pytest.approx(0.0, abs=1e-5) for v in frozen.values()), frozen  # FK float noise


from slp.evaluation.metrics import (  # noqa: E402
    directional_loadings, latent_spectrum, multilabel_average_precision)


def test_latent_spectrum_condition_number_and_tail():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 3)) * np.array([10.0, 1.0, 0.01])
    out = latent_spectrum(z)
    np.testing.assert_allclose(out["eigenvalues"], [100.0, 1.0, 1e-4], rtol=0.05)
    assert 0.8e6 < out["kappa"] < 1.2e6 and out["n_below"] == 1


def test_directional_loadings_single_direction_and_sum_to_r2():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(5000, 3)) * np.array([3.0, 2.0, 1.0])
    y = z[:, [1]] * 2.0  # explained entirely by the second principal direction
    lam, load = directional_loadings(z, y)
    assert lam[0] > lam[1] > lam[2]
    np.testing.assert_allclose(load, [0.0, 1.0, 0.0], atol=0.02)
    noisy = np.c_[z[:, 0] + rng.normal(size=5000), z[:, 2]]
    _, load2 = directional_loadings(z, noisy)
    r2 = 1 - (np.var(noisy[:, 0] - z[:, 0]) + 0) / (np.var(noisy[:, 0]) + np.var(noisy[:, 1]))
    np.testing.assert_allclose(load2.sum(), r2, atol=0.02)


def test_multilabel_average_precision_known_values():
    labels = np.array([[1, 0], [0, 1], [1, 0], [0, 0]])
    perfect = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.3], [0.1, 0.2]])
    assert multilabel_average_precision(perfect, labels) == 1.0
    scores = np.array([[0.1, 0.9], [0.2, 0.8], [0.9, 0.3], [0.5, 0.2]])
    # label 0: positives ranked 1 and 4 -> (1 + 2/4) / 2; label 1: positive ranked 2 -> 1/2
    np.testing.assert_allclose(multilabel_average_precision(scores, labels), (0.75 + 0.5) / 2)
    with pytest.raises(ValueError):
        multilabel_average_precision(scores, np.zeros_like(labels))


def test_cluster_bootstrap_ci():
    rng = np.random.default_rng(0)
    m, lo, hi, p = cluster_bootstrap_ci(np.full(60, -0.3))
    assert m == pytest.approx(-0.3) and lo == pytest.approx(-0.3) and hi == pytest.approx(-0.3)
    assert p == pytest.approx(1 / 4000)
    # Without clusters it matches the per-sequence bootstrap interval in spirit (same mean).
    d = rng.normal(0.0, 1.0, 200)
    m1, lo1, hi1, p1 = cluster_bootstrap_ci(d)
    assert lo1 < m1 < hi1 and 0 < p1 <= 1
    # Perfectly duplicated sequences (3 clips per sentence): clustering widens the interval
    # by about sqrt(3) relative to treating the copies as independent.
    base = rng.normal(0.1, 1.0, 100)
    dup = np.repeat(base, 3)
    clusters = np.repeat(np.arange(100), 3)
    _, lo_n, hi_n, _ = cluster_bootstrap_ci(dup)
    _, lo_c, hi_c, _ = cluster_bootstrap_ci(dup, clusters)
    assert (hi_c - lo_c) / (hi_n - lo_n) == pytest.approx(np.sqrt(3), rel=0.2)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(np.zeros(3), [0, 1])


def test_sign_recall_is_order_aware():
    from slp.evaluation.metrics import sign_matches, sign_recall

    assert sign_matches("ABC", "ABC") == (0, [0, 1, 2])
    assert sign_matches("AXC", "ABC") == (1, [0, 2])
    assert sign_matches("", "AB") == (2, [])
    assert len(sign_matches("CBA", "ABC")[1]) == 1  # right signs in the wrong order do not count
    assert sign_matches("AABB", "AB")[1] == [0, 1]
    assert sign_recall([["A"], ["B", "C"]], [["A", "B"], ["B", "D"]]) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        sign_recall([["A"]], [["A"], ["B"]])


# ------------------------------------------------ companions of DTW-JPE (does a motion sign its own sentence?)
def _person(rng, frames=40, bend=1.0):
    """joints [T,144,3] and two hands [T,21,3] of a smooth random clip; bend < 1 shortens the reach of the fingers"""
    from scipy.ndimage import gaussian_filter1d

    walk = lambda *shape: gaussian_filter1d(rng.normal(size=(frames, *shape)), 4, axis=0) * 0.3
    joints = rng.normal(size=(1, 144, 3)) * 0.2 + walk(144, 3)
    finger, joint = np.meshgrid(np.arange(5.0), np.arange(1.0, 5.0), indexing="ij")
    flat = np.stack([0.04 + 0.03 * joint * bend, 0.02 * (finger - 2), 0.01 * joint], -1).reshape(-1, 3)
    hand = np.concatenate([np.zeros((1, 3)), flat])[None] + walk(21, 3) * 0.05
    return joints, hand, hand * [1, -1, 1]


def test_palm_frame_is_a_rotation_and_carries_the_hand():
    from slp.evaluation.metrics import palm_frames

    _, hand, _ = _person(np.random.default_rng(0))
    f = palm_frames(hand)
    assert np.allclose(np.einsum("tab,tac->tbc", f, f), np.eye(3), atol=1e-9) and np.allclose(np.linalg.det(f), 1)
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    moved = hand @ turn.T + 0.3
    assert np.allclose((moved - moved[:, :1]) @ palm_frames(moved), (hand - hand[:, :1]) @ f, atol=1e-9)


def test_part_errors_are_zero_for_the_reference_and_one_for_another_clip():
    from slp.evaluation.metrics import part_errors, part_units, person_parts

    rng = np.random.default_rng(0)
    clips = [person_parts(*_person(rng, int(n))) for n in rng.integers(30, 60, size=24)]
    units = part_units(clips, pairs=200)
    assert np.allclose(part_errors(clips[0], clips[0], units), 0, atol=1e-9)
    other = np.mean([part_errors(clips[i], clips[(i + k) % 24], units) for i in range(24) for k in (1, 5, 9)], 0)
    assert np.allclose(other, 1, atol=0.12)
    twice = {k: np.repeat(v, 2, axis=0) for k, v in clips[3].items()}  # slower, or the same clip at half the frames: no gain, no loss
    assert np.allclose(part_errors(twice, clips[3], units), 0, atol=1e-9)


def test_bent_fingers_are_an_error_of_the_fingers_only():
    from slp.evaluation.metrics import part_errors, person_parts

    straight, bent = (person_parts(*_person(np.random.default_rng(3), bend=b)) for b in (1.0, 0.7))
    arms, palms, fingers = part_errors(bent, straight, dict(arms=0.05, palms=1.0, fingers=0.02))
    assert arms == pytest.approx(0, abs=1e-9) and fingers > 0.5 and palms < 0.2


def test_nearness_is_zero_for_the_reference_and_chance_for_others_whatever_the_length():
    from slp.evaluation.metrics import length_ratio, nearness, person_views

    rng = np.random.default_rng(0)
    people = [_person(rng, int(n)) for n in rng.integers(60, 120, size=20)]
    refs = [person_views(*p) for p in people]
    assert np.allclose(nearness(refs, refs), 0, atol=1e-5)
    wrong = nearness(refs[1:] + refs[:1], refs)
    assert wrong.shape == (20, 3) and np.allclose(wrong.mean(0), 100, atol=15)
    short = [person_views(*(x[::2] for x in p)) for p in people]  # half the frames
    assert (nearness(short, refs).mean(0) < 15).all()
    assert length_ratio([p[0][::2] for p in people], [p[0] for p in people]) == pytest.approx(0.5, abs=0.02)


def test_movement_within_a_sign_is_not_the_range_of_the_clip():
    from slp.evaluation.metrics import movement_within

    t = np.arange(96.0)
    raised = np.where((t > 8) & (t < 88), 1.0, 0.0)[:, None, None] * np.ones((1, 4, 3))
    signs = 0.3 * np.sin(2 * np.pi * t / 20)[:, None, None] * np.ones((1, 4, 3))
    ends = slice(16, 80)
    assert movement_within(raised[ends]) == 0 and movement_within(signs[ends]) > 0.3  # flat while the arms are up
    assert movement_within(2 * signs) == pytest.approx(2 * movement_within(signs)) and movement_within(signs + 5) == pytest.approx(movement_within(signs))
    assert movement_within(signs[:4]) > 0 and movement_within(signs[:1]) == 0


def test_a_beat_on_the_frame_grid_is_found_and_other_movement_is_not():
    from scipy.ndimage import gaussian_filter1d

    from slp.evaluation.metrics import grid_locked

    rng = np.random.default_rng(0)
    size = [int(n) for n in rng.integers(60, 200, size=200)]
    free = [gaussian_filter1d(rng.normal(size=(n, 7, 3)), 3, axis=0) for n in size]
    assert grid_locked(free) < 0.5
    pose = 0.4 * rng.normal(size=(16, 7, 3))
    beat = [pose[np.arange(n) % 16] for n in size]
    assert grid_locked(beat) > 95
    mixed = grid_locked([a + b for a, b in zip(free, beat)])
    share = 100 * np.square(pose - pose.mean(0)).mean() / (np.square(pose - pose.mean(0)).mean() + np.mean([(a - a.mean(0)).var() for a in free]))
    assert mixed == pytest.approx(share, abs=5)
    late = [pose[(np.arange(n) + rng.integers(16)) % 16] for n in size]  # the same beat, but every clip begins elsewhere: people may do that
    assert grid_locked(late) < 10
    with pytest.raises(ValueError):
        grid_locked([free[0][:12]])


def test_averages_are_near_every_clip_but_far_from_real_motion():
    from scipy.ndimage import gaussian_filter1d

    from slp.evaluation.metrics import motion_pieces, real_distance

    rng = np.random.default_rng(0)
    real, more = ([gaussian_filter1d(rng.normal(size=(int(n), 4, 3)), 5, axis=0) for n in rng.integers(60, 120, size=150)] for _ in range(2))
    floor = real_distance(more, real)
    assert real_distance(real[::-1], real) == pytest.approx(0, abs=1e-3)  # the same clips for other sentences
    half, still = [0.5 * x for x in more], [0 * x for x in more]
    spread = np.sqrt(np.mean([np.square(motion_pieces(x)).sum(1).mean() for x in real]))
    assert floor < 0.35 * spread and real_distance(half, real) == pytest.approx(0.5 * spread, rel=0.15) and real_distance(still, real) == pytest.approx(spread, rel=0.05)
    shaking = [x + 0.1 * spread * (-1.0) ** np.arange(len(x))[:, None, None] for x in more]  # to and fro from frame to frame
    assert real_distance(shaking, real) == pytest.approx(floor, rel=0.02)
    piece = motion_pieces(real[0] + 1.0) - motion_pieces(real[0])
    assert np.square(piece).sum(1) == pytest.approx(3)  # moved by (1, 1, 1): squared distance 3 per joint
    with pytest.raises(ValueError):
        real_distance([real[0][:20]], real)


def test_arms_lowered_at_the_ends_are_not_movement_inside_the_clip(monkeypatch):
    from slp.evaluation import metrics as M

    t = np.arange(100)
    signs = np.stack([np.sin(t / 5), np.cos(t / 7), 0 * t], -1)[:, None].repeat(2, 1)  # [T, two wrists, 3]
    ends = 0.6 * signs
    ends[:4, :, 1] -= 4  # small signs, but the clip begins and ends with the arms far down
    ends[-3:, :, 1] -= 4
    person = lambda w: ({"fingers": np.zeros((len(w), 42, 3))}, None, w)  # noqa: E731
    monkeypatch.setattr(M, "_persons", lambda clips: [person(w) for w in clips])
    whole, inner = (f([ends], [signs]) for f in (M.wrist_range_left, M.wrist_range_inside_left))
    assert whole > 0.95 and inner == pytest.approx(0.6, abs=1e-6) and M.movement_wrists([ends], [signs]) == pytest.approx(0.6, abs=1e-6)
    assert len(M.inside(np.zeros(100))) == 76 and len(M.inside(np.zeros(12))) == 6 and len(M.inside(np.zeros(3))) == 3


@pytest.mark.skipif(not _has_smplx(), reason="licensed SMPL-X model / SOKE stats not available")
def test_companion_metrics_end_to_end():
    from slp.evaluation import evaluate

    rng = np.random.default_rng(0)
    gt = [rng.normal(scale=0.3, size=(n, 133)).astype(np.float32) for n in (12, 15, 11)]
    names = ["length_ratio", "wrist_range_left", "wrist_range_right", "wrist_range_inside_left", "wrist_range_inside_right", "part_error_arms",
             "part_error_palms", "part_error_fingers", "part_error_all", "nearness_body", "nearness_arms", "nearness_hands"]
    same = evaluate(gt, gt, names)
    assert [same[k] for k in names[:5]] == pytest.approx([1] * 5, abs=1e-6) and all(same[k] == pytest.approx(0, abs=1e-3) for k in names[5:])
    small = evaluate([g.mean(0) + 0.5 * (g - g.mean(0)) for g in gt], gt, names)
    assert small["wrist_range_right"] < 0.75 and small["wrist_range_inside_right"] < 0.75 and small["part_error_all"] > 0 and small["nearness_body"] > 0
    more = evaluate(gt[:1] * 3, gt[:1] * 3, ["movement_wrists", "movement_fingers"])
    assert list(more.values()) == pytest.approx([1, 1])
    long = [np.tile(rng.normal(scale=0.3, size=(16, 133)), (4, 1)).astype(np.float32)] * 2
    assert all(v > 95 for v in evaluate(long, long, ["grid_locked_arms", "grid_locked_palms", "grid_locked_fingers"]).values())
    free = [np.cumsum(rng.normal(scale=0.03, size=(60, 133)), 0).astype(np.float32) for _ in range(12)]
    near = evaluate(free, free, ["real_distance_arms", "real_distance_fingers"])
    calm = evaluate([x.mean(0) + 0.5 * (x - x.mean(0)) for x in free], free, ["real_distance_arms", "real_distance_fingers"])
    assert max(near.values()) < 0.1 and min(calm.values()) > 0.1
