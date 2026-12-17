"""Unit tests verifying exact math of BridgePathField, Banded Soft-DTW, Reader, and Woodbury Bridge."""

from __future__ import annotations

import numpy as np
import torch

from methods.motion_alignment.a4_latent_flow import LatentStandardizer
from methods.motion_alignment.articulated_bridge_field import (
    BridgePathField,
    BridgeSigner,
    ContrastiveLinearPathReader,
    articulated_soft_dtw_divergence,
    banded_soft_dtw,
    bridge_moment_objective,
    condition_articulator_bridge,
    exact_gaussian_semantic_shortfall,
    fit_articulator_readouts,
    hand_canonical_frame,
    pack_bridge_checkpoint,
)
from methods.motion_alignment.core.codec import DurationPredictor, build_codec
from slp.evaluation.metrics import dtw_cost


def test_banded_soft_dtw_converges_to_hard_dtw_and_has_clean_gradients():
    torch.manual_seed(0)
    c = torch.rand(2, 12, 12, requires_grad=True)
    lengths = torch.tensor([9, 12])

    # With full band (>= 12) and tiny gamma, Soft-DTW converges to exact hard DTW / L
    sdtw_small = banded_soft_dtw(c, lengths, gamma=1e-3, band=12)
    for b in range(2):
        ln = int(lengths[b].item())
        hard_val, _ = dtw_cost(c[b, :ln, :ln].detach().numpy())
        assert abs(sdtw_small[b].item() - hard_val / ln) < 1e-2

    # Gradients must be 100% finite (no NaN from inf cells outside narrow band!)
    sdtw_narrow = banded_soft_dtw(c, lengths, gamma=0.1, band=3)
    sdtw_narrow.sum().backward()
    assert c.grad is not None and torch.isfinite(c.grad).all()
    assert c.grad[0, :9, :9].abs().sum().item() > 0.0
    assert c.grad[0, 9:, :].abs().max().item() == 0.0


def test_articulated_soft_dtw_divergence_zero_at_gt_and_differentiable():
    torch.manual_seed(1)
    mask = torch.arange(10)[None] < torch.tensor([[7], [10]])
    gt = {
        "body": torch.randn(2, 10, 12, 3) * 0.1,
        "lhand": torch.randn(2, 10, 21, 3) * 0.03,
        "rhand": torch.randn(2, 10, 21, 3) * 0.03,
        "wrist": torch.randn(2, 10, 5, 3) * 0.1,
        "palm": torch.nn.functional.normalize(torch.randn(2, 10, 2, 3), dim=-1),
    }
    res_gt = articulated_soft_dtw_divergence(gt, gt, mask, gamma=0.12, band=5, handshape_weight=0.25)
    assert res_gt["soft_dtw"].item() < 1e-4
    assert res_gt["handshape"].item() < 1e-4
    assert res_gt["dynamics"].item() < 1e-5
    assert res_gt["direct_3d"].item() < 1e-4

    pred = {k: (v + 0.02 * torch.randn_like(v)).detach().requires_grad_(True) for k, v in gt.items()}
    res = articulated_soft_dtw_divergence(pred, gt, mask, gamma=0.12, band=5, handshape_weight=0.25)
    total = res["soft_dtw"] + 0.3 * res["dynamics"] + 0.1 * res["direct_3d"]
    assert total.item() > 0.0
    assert res["handshape"].item() > 0.0
    total.backward()
    for k, v in pred.items():
        assert v.grad is not None and torch.isfinite(v.grad).all(), f"Bad grad on {k}"


def test_hand_canonical_frame_is_exact_so3_invariant():
    torch.manual_seed(42)
    h = torch.randn(3, 8, 21, 3) * 0.05
    h[..., 0, :] = 0.0  # wrist-centered
    # Ensure non-degenerate palm triad
    h[..., 5, :] = torch.tensor([0.08, 0.02, 0.0])
    h[..., 17, :] = torch.tensor([0.07, -0.04, 0.01])

    # Random proper 3D rotation R in SO(3) via QR with det(R) = +1
    a = torch.randn(3, 3)
    q, _ = torch.linalg.qr(a)
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    h_rot = h @ q.T

    c1 = hand_canonical_frame(h)
    c2 = hand_canonical_frame(h_rot)
    assert torch.allclose(c1, c2, atol=1e-5, rtol=1e-5)


def test_bridge_path_exact_gaussian_margin_law_vs_monte_carlo_and_padding_invariance():
    torch.manual_seed(7)
    net = BridgePathField(text_dim=32, width=64, heads=4, layers=2, k_global=4, k_local=2, radius=6, dropout=0.0).eval()
    # Padding independence check
    tokens = torch.randn(2, 8, 32)
    tm = torch.arange(8)[None] < torch.tensor([[5], [8]])
    lang = torch.tensor([0, 1])
    mm = torch.arange(14)[None] < torch.tensor([[10], [14]])

    with torch.no_grad():
        mu_b, load_b = net(tokens, tm, lang, mm)
        mu_s, load_s = net(tokens[:1, :5], tm[:1, :5], lang[:1], mm[:1, :10])
    assert (mu_b[0, :10] - mu_s[0]).abs().max().item() < 1e-5
    assert (load_b[0, :10] - load_s[0]).abs().max().item() < 1e-5

    # Exact Gaussian margin variance vs Monte Carlo draws (N = 20,000)
    mu1 = mu_s  # [1, 10, 96]
    load1 = load_s  # [1, 10, 96, 2*n_drivers]
    fields = torch.randn(1, 3, 10, 96)
    temp = 0.65
    coeffs = net.pullback(load1, fields)  # [1, 3, n_drivers, 10 + 2*r]
    exact_mean = torch.einsum("bsd,bksd->bk", mu1, fields)[0]
    exact_var = (temp**2) * coeffs.square().sum(dim=(-1, -2))[0]

    mc_n = 20000
    noise = torch.randn(mc_n, net.n_drivers, 10 + 2 * net.radius)
    h = net.drive_filters(noise)  # [mc_n, 10, 2*n_drivers]
    y_mc = mu1 + temp * torch.einsum("sde,nse->nsd", load1[0], h)
    scores_mc = torch.einsum("nsd,ksd->nk", y_mc, fields[0])
    mc_mean = scores_mc.mean(dim=0)
    mc_var = scores_mc.var(dim=0, unbiased=True)
    assert torch.allclose(mc_mean, exact_mean, atol=0.15, rtol=0.05)
    assert torch.allclose(mc_var, exact_var, rtol=0.06)

    # Verify ContrastiveLinearPathReader + exact_gaussian_semantic_shortfall backward
    reader = ContrastiveLinearPathReader(text_dim=32, latent_dim=96, bin_scales=(4, 8), embed_dim=32, hidden_dim=32, heads=4)
    labels = torch.tensor([0, 1])
    c_out = reader.contrastive_loss(mu_b.detach(), mm, tokens, tm, lang, labels)
    assert torch.isfinite(c_out["loss"])
    funcs = reader.text_to_path_functional(tokens, tm, lang).detach()

    net.train()
    mu_t, load_t = net(tokens, tm, lang, mm)
    sem = exact_gaussian_semantic_shortfall(
        mu_t, lambda f: net.pullback(load_t, f), mm, funcs, labels[:, None] == labels[None, :],
        bin_scales=(4, 8), temperature=0.55, top_k_neg=1,
    )
    assert torch.isfinite(sem["loss"]) and sem["loss"].item() >= 0.0
    sem["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_woodbury_articulator_bridge_reduces_sensor_integral_variance():
    torch.manual_seed(3)
    net = BridgePathField(text_dim=32, width=48, heads=4, layers=2, k_global=4, k_local=2, radius=6, dropout=0.0).eval()
    y_tr = torch.randn(300, 96)
    body_tr = torch.randn(300, 36) * 0.1
    hand_tr = torch.randn(300, 36) * 0.03
    readouts = fit_articulator_readouts(y_tr, body_tr, hand_tr)

    tokens = torch.randn(2, 6, 32)
    tm = torch.ones(2, 6, dtype=torch.bool)
    lang = torch.tensor([0, 0])
    mm = torch.ones(2, 16, dtype=torch.bool)
    with torch.no_grad():
        mu, load = net(tokens, tm, lang, mm)
        covs = net.lag_covariances((0, 1, 3))
        loss_m, _ = bridge_moment_objective(
            mu, load, torch.randn(2, 16, 96), torch.randn(2, 16, 36) * 0.1,
            torch.randn(2, 16, 36) * 0.03, mm, readouts, covs,
        )
        assert torch.isfinite(loss_m)

        # Bridge conditioning must strictly reduce coarse temporal integral energy of residuals
        noise = torch.randn(2, net.n_drivers, 16 + 2 * net.radius)
        h_raw = net.drive_filters(noise)
        h_cond = condition_articulator_bridge(
            load, mm, net.bank, noise, readouts, bins_body=3, bins_hand=2, slack_body=0.15, slack_hand=0.2
        )
        r_raw = (load @ h_raw.unsqueeze(-1)).squeeze(-1)
        r_cond = (load @ h_cond.unsqueeze(-1)).squeeze(-1)
        mean_raw = (r_raw.mean(dim=1) @ readouts["body"][0]).square().mean().item()
        mean_cond = (r_cond.mean(dim=1) @ readouts["body"][0]).square().mean().item()
        assert np.isfinite(mean_cond) and mean_cond < mean_raw


def test_pack_and_run_bridge_signer_roundtrip(tmp_path):
    torch.manual_seed(9)
    codec_cfg = {"name": "part_vae", "stride": 2, "latent_dim": 96, "width": 64, "depth": 1}
    codec = build_codec(codec_cfg)
    scale = LatentStandardizer(dim=96)
    dur_cfg = {"hidden": 32, "min_units": 4, "max_units": 16}
    dur = DurationPredictor(32, **dur_cfg)
    meta = {"dummy": "v1"}
    a4_pt = tmp_path / "a4.pt"
    torch.save(
        {
            "codec": codec.state_dict(),
            "standardizer": scale.state_dict(),
            "standardizer_meta": meta,
            "duration": dur.state_dict(),
            "hparams": {
                "text": {"backend": "bytes", "byte_dim": 32, "max_tokens": 32},
                "duration": dur_cfg,
                "codec": codec_cfg,
            },
        },
        a4_pt,
    )

    arch = {
        "text_dim": 32,
        "width": 48,
        "heads": 4,
        "layers": 1,
        "text_layers": 1,
        "k_global": 4,
        "k_local": 2,
        "radius": 6,
        "dropout": 0.0,
        "text_token_drop": 0.0,
    }
    net = BridgePathField(**arch).eval()
    readouts = fit_articulator_readouts(torch.randn(200, 96), torch.randn(200, 36), torch.randn(200, 36))
    br_pt = tmp_path / "bridge.pt"
    torch.save({"net": net.state_dict(), "arch": arch, "readouts": readouts, "stats": meta, "seed": 0}, br_pt)

    bundle_pt = tmp_path / "bundle.pt"
    pack_bridge_checkpoint(a4_pt, br_pt, bundle_pt, temperature=0.56, temp_hand=0.68, use_bridge=True)

    signer = BridgeSigner(bundle_pt, device="cpu")
    items = [
        {"name": "clip_a", "text": "hello sign", "src": "phoenix", "lang": "de_DGS"},
        {"name": "clip_b", "text": "weather tomorrow rain", "src": "phoenix", "lang": "de_DGS"},
    ]
    out1 = signer.generate(items, draw=0, batch_size=2)
    out2 = signer.generate(items, draw=0, batch_size=1)
    assert len(out1) == 2
    for a, b in zip(out1, out2, strict=True):
        assert a.ndim == 2 and a.shape[1] == 133 and np.isfinite(a).all()
        assert a.shape == b.shape
        assert np.allclose(a, b, atol=1e-4)
