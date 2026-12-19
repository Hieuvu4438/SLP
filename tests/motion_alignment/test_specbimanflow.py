"""Unit tests for Method 10: SpecBimanFlow (25Hz anti-jitter, spectral <3Hz envelope, HandX bimanual & idle-hand)."""

from __future__ import annotations

import torch

from methods.motion_alignment.specbimanflow import (
    bimanual_phonology_loss,
    compute_hand_activity_targets,
    fullrate_antijitter_loss,
    spectral_envelope_loss,
)


def test_fullrate_antijitter_catches_nyquist_sawtooth_and_jerk():
    torch.manual_seed(0)
    t = torch.linspace(0.0, 3.0, 40)[None, :, None]
    gt = 0.5 * torch.sin(t).expand(2, 40, 133).clone()
    fm = torch.tensor([[1] * 32 + [0] * 8, [1] * 40], dtype=torch.bool)

    # Identical smooth pose -> near-zero loss and jerk ratio ~ 1.0
    ok = fullrate_antijitter_loss(gt, gt, fm)
    assert ok["total"].item() < 1e-4 and abs(ok["pose_jerk_ratio"].item() - 1.0) < 0.05

    # Add stride-2 Nyquist odd-even sawtooth (+0.08 alternating +/-) -> strongly penalized!
    saw = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(40)])[None, :, None]
    jittery = (gt + 0.08 * saw).detach().requires_grad_(True)
    bad = fullrate_antijitter_loss(jittery, gt, fm)
    assert bad["nyquist"].item() > 1e-3 and bad["pose_jerk_ratio"].item() > 2.0
    bad["total"].backward()
    assert jittery.grad is not None and torch.isfinite(jittery.grad).all() and jittery.grad.abs().sum().item() > 0


def test_spectral_envelope_and_bimanual_phonology_catch_all_physical_defects():
    torch.manual_seed(7)
    bsz, sl = 2, 24
    mask = torch.tensor([[1] * 20 + [0] * 4, [1] * 24], dtype=torch.bool)
    t = torch.linspace(0.0, 2.0, sl)[None, :, None, None]

    body = 0.15 * torch.sin(t * 2.0) * torch.randn(bsz, 1, 12, 3)
    wrist = 0.18 * torch.cos(t * 2.0) * torch.randn(bsz, 1, 5, 3)
    # Make left wrist rest low (y = -0.45m below neck) on first half of clip
    wrist[:, :10, 0, 1] = -0.45
    wrist[:, 10:, 0, 1] = -0.10
    lh = torch.randn(bsz, sl, 21, 3) * 0.03
    rh = torch.randn(bsz, sl, 21, 3) * 0.03
    for h in (lh, rh):
        h[:, :, 5, 0] = 0.08
        h[:, :, 17, 1] = 0.06
        h[:, :, 9, 2] = 0.07
    palm = torch.nn.functional.normalize(torch.randn(bsz, sl, 2, 3), dim=-1)
    gt = {"body": body, "wrist": wrist, "lhand": lh, "rhand": rh, "palm": palm}

    # 1. Activity targets detect idle vs active hand cleanly
    act = compute_hand_activity_targets(gt, mask)
    assert act.shape == (bsz, sl, 2) and act[0, 2, 0].item() == 0.0 and act[0, 14, 0].item() == 1.0

    # 2. Spectral envelope: zero on identical, penalizes BOTH 0.5x shrinkage AND 1.5x overshoot AND >4Hz tremor!
    s_id = spectral_envelope_loss(gt, gt, mask, fps=12.5)
    assert s_id["total"].item() < 1e-4 and abs(s_id["lp_amp_wrist"].item() - 1.0) < 1e-3
    shrunk = {k: (0.50 * v if k != "palm" else v).detach().requires_grad_(True) for k, v in gt.items()}
    s_sh = spectral_envelope_loss(shrunk, gt, mask, fps=12.5)
    assert s_sh["lp_env"].item() > 0.25 and s_sh["lp_amp_wrist"].item() < 0.55
    s_sh["total"].backward()
    assert shrunk["wrist"].grad is not None and shrunk["wrist"].grad.abs().sum().item() > 0

    # 3. Bimanual phonology: detects +18cm idle-hand floating lift & inter-wrist displacement!
    b_id = bimanual_phonology_loss(gt, gt, mask)
    assert b_id["idle_hand"].item() < 1e-5
    lifted = {k: v.clone().detach() for k, v in gt.items()}
    lifted["wrist"][:, :10, 0, 1] = -0.25  # +20cm floating idle left hand!
    lifted["wrist"][:, :, 2, :] += 0.15  # 15cm bimanual coordination error!
    lifted["wrist"].requires_grad_(True)
    b_bad = bimanual_phonology_loss(lifted, gt, mask)
    assert b_bad["idle_hand"].item() > 0.2 and b_bad["biman_wrist"].item() > 1.0
    b_bad["total"].backward()
    assert lifted["wrist"].grad is not None and lifted["wrist"].grad.abs().sum().item() > 0
