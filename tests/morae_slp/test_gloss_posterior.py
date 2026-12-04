import numpy as np
import pytest
import torch

from methods.morae_slp.gloss_posterior import occurrence_posteriors


@pytest.mark.parametrize("gloss", [[1, 2], [1, 1], [2]])
def test_ctc_log_likelihood_and_occurrence_mass(gloss):
    x = torch.rand(7, 3, dtype=torch.float64).log_softmax(-1).requires_grad_()
    want = -torch.nn.functional.ctc_loss(x[:, None], torch.tensor(gloss),
                                         torch.tensor([7]), torch.tensor([len(gloss)]),
                                         reduction="sum")
    z, occ = occurrence_posteriors(x.detach().numpy(), gloss)
    assert z == pytest.approx(want.item(), abs=1e-10)
    want.backward()
    for token in set(gloss):
        mask = np.array(gloss) == token
        torch.testing.assert_close(torch.from_numpy(occ[:, mask].sum(-1)),
                                   x.grad[:, token] + x.detach().exp()[:, token])


def test_impossible_repeated_label_has_no_occupancy():
    z, p = occurrence_posteriors(np.zeros((2, 2)), [1, 1])
    assert z == -np.inf
    assert not p.any()
