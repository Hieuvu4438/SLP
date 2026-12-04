import numpy as np
import pytest
import torch

from configs.experiments.morae_slp.fit_rwth_timeline import rasterize
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import FrameHints
from methods.morae_slp.dit import LatentDiT


def test_rasterize_one_coherent_path_by_normalized_duration():
    assert rasterize([3, 4, 7], [2, 1, 1], frames=8).tolist() == [3, 3, 3, 3, 4, 4, 7, 7]
    np.testing.assert_equal(rasterize([3, 4], [10, 5]), rasterize([3, 4], [2, 1]))
    with pytest.raises(ValueError, match="duration"):
        rasterize([3, 4], [2])


def test_multipath_hint_is_mean_of_individual_hints_and_padding_is_zero():
    layer = FrameHints(8, 12)
    torch.nn.init.normal_(layer.project.weight)
    length = torch.tensor([7, 3])
    valid = torch.arange(7)[None] < length[:, None]
    paths = torch.randint(1, 8, (2, 4, 61))
    separate = [layer(paths[:, i], length, valid) for i in range(paths.shape[1])]
    result = layer(paths, length, valid)
    torch.testing.assert_close(result, torch.stack(separate).mean(dim=0))
    assert not result[~valid].any()
    assert not layer(torch.zeros_like(paths), length, valid).any()


def test_dit_frame_hint_preserves_null_path_and_respects_mask():
    net = LatentDiT(4, 8, width=16, depth=2, heads=4, ff=24, dropout=0.).eval()
    torch.nn.init.normal_(net.final.linear.weight)
    x = torch.randn(2, 5, 4)
    t = torch.rand(2)
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    z = net.condition(torch.randn(2, 3, 8), torch.ones(2, 3, dtype=torch.bool),
                      torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool))
    base = net(x, t, valid, z)
    hinted = torch.randn(2, 5, 16) * (~valid[..., None])
    torch.testing.assert_close(net(x, t, valid, z | {"frame_hints": hinted}), base,
                               rtol=0., atol=0.)
    changed = net(x, t, valid, z | {"frame_hints": torch.randn_like(hinted)})
    assert not torch.allclose(changed[valid], base[valid])
