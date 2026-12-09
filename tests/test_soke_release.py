"""slp.data.soke_release matches the v2 cohort reader on synthetic release files."""

import csv
import gzip
import pickle

import pytest

from slp.data import soke_release


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(soke_release, "SPLIT_SIZES",
                        {"phoenix": (1, 2, 3), "csl": (1, 2, 2), "how2sign": (1, 2, 2)})


def _pickle(path, rows):
    with gzip.open(path, "wb") as stream:
        pickle.dump(rows, stream)


def test_phoenix_and_csl_rows_and_paths(tmp_path, small):
    _pickle(tmp_path / "phoenix14t.dev", [{"name": "a", "text": "x"}, {"name": "b", "text": "y"}])
    rows, path = soke_release.released_annotations(tmp_path, "phoenix", "val")
    assert [r["name"] for r in rows] == ["a", "b"] and path.name == "phoenix14t.dev"
    _pickle(tmp_path / "csl_clean.test", [{"name": "c"}, {"name": "c"}])
    with pytest.raises(ValueError):  # duplicate IDs
        soke_release.released_annotations(tmp_path, "csl", "test")
    with pytest.raises(ValueError):
        soke_release.released_annotations(tmp_path, "unknown", "test")


def test_how2sign_filters_bad_and_long_clips(tmp_path, small):
    bad = next(iter(soke_release.SOKE_BAD_HOW2SIGN_IDS))
    folder = tmp_path / "test" / "re_aligned"
    folder.mkdir(parents=True)
    with (folder / "how2sign_realigned_test_preprocessed_fps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["SENTENCE_NAME", "SENTENCE", "START_REALIGNED", "END_REALIGNED"])
        w.writeheader()
        for name, start, end in (("k1", 0, 5), (bad, 0, 5), ("long", 0, 31), ("k2", 1, 2)):
            w.writerow({"SENTENCE_NAME": name, "SENTENCE": name, "START_REALIGNED": start,
                        "END_REALIGNED": end})
    rows, _ = soke_release.released_annotations(tmp_path, "how2sign", "test")
    assert [r["name"] for r in rows] == ["k1", "k2"]


def test_same_split_sizes_as_v2():
    from methods.multimask_jepa_rae.v2 import data

    assert soke_release.SPLIT_SIZES == data.SPLIT_SIZES and soke_release.SPLITS == data.SPLITS
