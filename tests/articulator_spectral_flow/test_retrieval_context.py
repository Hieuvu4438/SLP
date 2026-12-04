import pytest
import torch

from methods.articulator_spectral_flow.retrieval_context import DonorAdapter, DonorBank


def test_bank_excludes_the_full_verbatim_group_and_restores_with_same_order():
    pytest.importorskip("sklearn")
    texts = ["BLUE COAT", " blue coat  ", "Blue jacket", "Red hat"]
    templates = torch.arange(4 * 2 * 3).reshape(4, 2, 3).half()
    bank = DonorBank(texts, templates)
    assert bank.select(["Blue Coat"]) == [2]
    assert bank.select(["blue jacket"])[0] in {0, 1}
    assert bank.select(["blue coat", "blue coat"]) == [2, 2]
    selected, active = bank.encode(["blue coat", "💡"], "cpu")
    assert active.tolist() == [True, False]
    torch.testing.assert_close(selected[0], templates[2].float())
    copy = DonorBank(**bank.state())
    assert copy.select(texts) == bank.select(texts)


def test_sentence_reranking_uses_distinct_nonverbatim_caption_groups():
    pytest.importorskip("sklearn")
    texts = ["BLUE COAT", " blue coat ", "blue coats", "Blue Coats", "Blue jacket", "Red hat"]
    templates = torch.arange(len(texts)).reshape(-1, 1, 1).float()
    bank = DonorBank(texts, templates)
    queries = ["blue coat", "BLUE COAT ", "💡"]
    assert bank.select(queries) == [2, 2, -1]

    def embed(captions):
        assert captions == ["blue coat", "blue coats", "blue jacket"]
        return torch.tensor([[1., 0.], [0., 1.], [3., 0.]])

    assert bank.rerank(queries, limit=2, embed=embed) == (2, 1, 1)
    selected, active = bank.encode(queries, "cpu")
    assert active.tolist() == [True, True, False]
    assert selected[:2, 0, 0].tolist() == [4., 4.]
    assert bank.rerank(queries, limit=2, embed=lambda captions: torch.ones(len(captions), 2)) == (2, 1, 0)
    assert bank.select(queries) == [2, 2, -1]
    assert bank.rerank(queries, limit=2, embed=embed, min_lexical_ratio=1.) == (2, 0, 0)
    assert bank.select(queries) == [2, 2, -1]


def test_adapter_init_is_identity_and_blocks_missing_donors():
    model = DonorAdapter(pose_size=6, width=8, heads=2, tokens=3)
    text, memory = torch.randn(2, 4, 8), torch.randn(2, 3, 6)
    present = torch.tensor([True, False])
    out = model(text, memory, present)
    assert torch.equal(out, text)
    out.square().mean().backward()
    assert model.context.out_proj.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.context.out_proj.weight.fill_(.5)
    changed = model(text, memory, present)
    assert not torch.equal(changed[0], text[0])
    assert torch.equal(changed[1], text[1])


def test_lift_project_and_mask_retrieval_source():
    from methods.articulator_spectral_flow.retrieval_context import donor_start, lift_templates
    from methods.articulator_spectral_flow.spectral import SpectralGrid

    lens = torch.tensor([48, 33])
    fps = torch.tensor([24., 25.])
    template = torch.randn(2, 8, 6)
    motion = lift_templates(template, torch.tensor([True, False]), lens, 50, fps, 3., SpectralGrid)
    grid = SpectralGrid(lens, 50, fps, 3.)
    _, high = grid.split(motion)
    assert high.abs().max() < 2e-6
    assert not motion[1].any() and not motion[~grid.mask].any()
    gaussian = torch.randn_like(motion)
    no_donor = donor_start(gaussian, None, .2)
    torch.testing.assert_close(donor_start(gaussian, motion, .2) - no_donor, .2 * motion)


def test_donor_proximal_attenuation_does_not_remove_hand_content():
    from methods.articulator_spectral_flow.representation import PART_CHANNELS, WIDTH
    from methods.articulator_spectral_flow.retrieval_context import lift_templates
    from methods.articulator_spectral_flow.spectral import SpectralGrid

    template = torch.ones(1, 16, WIDTH)
    motion = lift_templates(template, torch.tensor([True]), torch.tensor([48]), 48,
                            torch.tensor([24.]), 3., SpectralGrid, proximal_gain=.25)
    expected = torch.ones_like(motion)
    for group in PART_CHANNELS[:3]:
        expected[..., list(group)] = .25
    torch.testing.assert_close(motion, expected)


def test_donor_gains_separate_dc_and_dynamic_before_channel_scaling():
    from methods.articulator_spectral_flow.retrieval_context import lift_templates
    from methods.articulator_spectral_flow.spectral import SpectralGrid

    leng = torch.tensor([48, 41])
    fps = torch.tensor([24., 24.])
    template = torch.randn(2, 48, 2)
    active = torch.tensor([True, False])
    initial = lift_templates(template, active, leng, 48, fps, 3., SpectralGrid)
    grid = SpectralGrid(leng, 48, fps, 3.)
    dc = initial.sum(1, keepdim=True) / leng[:, None, None]
    dc = dc.expand_as(initial).masked_fill(~grid.mask[..., None], 0)
    slow = initial - dc
    only_dc = lift_templates(template, active, leng, 48, fps, 3., SpectralGrid,
                             dc_gain=1., dynamics_gain=0.)
    only_slow = lift_templates(template, active, leng, 48, fps, 3., SpectralGrid,
                               dc_gain=0., dynamics_gain=1.)
    mixed = lift_templates(template, active, leng, 48, fps, 3., SpectralGrid,
                           dc_gain=.25, dynamics_gain=1.)
    torch.testing.assert_close(only_dc, dc)
    torch.testing.assert_close(only_slow, slow)
    torch.testing.assert_close(mixed, slow + .25 * dc)
    assert not mixed[1].any()


def test_medoid_keeps_caption_retrieval_and_selects_a_real_representative():
    pytest.importorskip("sklearn")
    captions = ["Blue coat", "blue coat ", "BLUE COAT", "Round table"]
    templates = torch.tensor([10., 1., 0., 3.]).reshape(4, 1, 1)
    first = DonorBank(captions, templates)
    medoid = DonorBank(captions, templates, representative="medoid")
    assert first.select(["new blue coat"]) == [0]
    assert medoid.select(["new blue coat"]) == [1]
    assert medoid.select(["blue coat"]) == first.select(["blue coat"])
    assert medoid.select(["round dining table"]) == first.select(["round dining table"])
    restored = DonorBank(**medoid.state())
    assert restored.select(["new blue coat"]) == [1]
    assert torch.equal(restored.templates, templates)
