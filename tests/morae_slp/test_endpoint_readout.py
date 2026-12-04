import torch

from methods.morae_slp.endpoint_readout import EndpointReadout, perturb_from_bank
from methods.morae_slp.receiver_slot_flow import PROXIMAL


def test_factored_decoder_isolates_body_without_changing_parameter_count():
    axes = torch.eye(8)[:, -3:]
    torch.manual_seed(30)
    full = EndpointReadout(axes, False, width=24, depth=1).eval()
    torch.manual_seed(30)
    factor = EndpointReadout(axes, True, width=24, depth=1).eval()
    settings = [sum(x.numel() for x in m.parameters()) for m in (factor, full)]
    assert settings[0] == settings[1]
    q = torch.randn(3, 12, 8)
    edited = q.clone()
    edited[..., -3:] += 1.
    keep = torch.ones(3, 12, dtype=torch.bool)
    a = factor.decode_chart(q, keep)
    b = factor.decode_chart(edited, keep)
    torch.testing.assert_close(a[..., PROXIMAL], b[..., PROXIMAL], rtol=0, atol=0)
    torch.testing.assert_close(a[..., 24:120], full.decode_chart(q, keep)[..., 24:120])
    assert not torch.allclose(a[..., 24:120], b[..., 24:120])


def test_marginal_noise_samples_each_frame_and_channel_from_empirical_support():
    bank = torch.arange(11 * 4 * 3, dtype=torch.float32).reshape(11, 4, 3)
    r = torch.Generator().manual_seed(817)
    indices = torch.arange(6)
    empirical = perturb_from_bank(bank, indices, "empirical", r)
    assert (empirical[:, None] == bank[None]).flatten(-2).all(-1).any(-1).all()
    marginal = perturb_from_bank(bank, indices, "marginal", r)
    assert (marginal[:, None] == bank[None]).any(dim=1).all()
    assert not (marginal[:, None] == bank[None]).flatten(-2).all(-1).all()
