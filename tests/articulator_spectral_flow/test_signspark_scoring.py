import numpy as np
import pytest
import torch

from configs.experiments.articulator_spectral_flow.score_signspark import (
    features_for_signspark,
    native_reference,
    paired_bleu_bootstrap,
)
from methods.articulator_spectral_flow.representation import PoseCodec
from slp.geometry import aa_to_matrix
from slp.paths import PROJECT_ROOT


def test_adapter_uses_rows_and_preserves_physical_hand_offsets():
    offset = torch.zeros(41, 3)
    offset[10, 0] = 1.
    offset[25, 1] = .5
    codec = PoseCodec(np.zeros(133), np.ones(133), offset)
    sample = torch.zeros(2, 133)
    sample[0, 2] = .9
    sample[:, 120:] = 7
    actual = features_for_signspark(codec, sample)
    assert actual.shape == (2, 240)
    expected = aa_to_matrix(sample[..., :123].unflatten(-1, (41, 3)) + offset)
    torch.testing.assert_close(actual, expected[..., :40, :2, :].flatten(-3))


def test_native_calibration_matches_dev_ids_without_using_generated_pose(tmp_path):
    lmdb = pytest.importorskip("lmdb")
    db = lmdb.open(str(tmp_path), map_size=1048576)
    with db.begin(write=True) as tx:
        tx.put(b"__meta__", b"unused")
        tx.put(b"one.mp4", b"abc")
        tx.put(b"two", b"def")
    db.close()
    native = native_reference(tmp_path, ["dev__one", "dev__no_match"], 0,
                              lambda data: np.zeros((len(data), 240)),
                              lambda data: (data.decode(), "", len(data)))
    assert native["ids"] == ["dev__one"]
    assert native["texts"] == ["abc"]
    assert native["matched_total"] == 1 and native["native_total"] == 2


def test_paired_bleu_bootstrap_matches_official_corpus_bleu(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "third_party" / "SignSparK_BT"))
    from signspark_bt.metrics import score_translations

    refs = ["你 喜 欢 这 本 书", "你喜欢这本书", "他去买些水果"]
    base = ["你喜欢这本", "你喜欢这本书", "他去买些玩具"]
    candidate = ["你喜欢这本书", "你喜欢这本书", "他去买些水果"]
    version = "csldaily"
    result = paired_bleu_bootstrap(
        refs, {"base": base, "identity": base, "candidate": candidate},
        version=version, repetitions=100,
    )
    expected = score_translations(refs, candidate, version)["bleu"]["bleu4"]
    expected -= score_translations(refs, base, version)["bleu"]["bleu4"]
    assert result["clusters"] == 2
    assert result["deltas"]["candidate"]["delta"] == pytest.approx(expected)
    assert result["deltas"]["identity"] == {"delta": 0., "ci95": [0., 0.]}
