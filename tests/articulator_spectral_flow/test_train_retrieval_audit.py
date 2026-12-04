from types import SimpleNamespace

import numpy as np
import pytest

from configs.experiments.articulator_spectral_flow.audit_train_retrieval import audit
from methods.text_retrieval.method import resample


def test_retrieval_audit_checks_archives_against_the_train_donor():
    train = SimpleNamespace(
        inputs=[{"name": "train/a", "text": "blue coat"},
                {"name": "train/b", "text": "red hat"}],
        targets=[np.arange(24, dtype=np.float32).reshape(8, 3),
                 np.zeros((8, 3), dtype=np.float32)],
    )
    dev = SimpleNamespace(inputs=[{"name": "dev/a", "text": "Blue Coat"},
                                  {"name": "dev/b", "text": "round red hat"}])
    predicted = {"dev__a": resample(train.targets[0], 10), "dev__b": resample(train.targets[1], 10)}
    result = audit(train, dev, predicted, seed=0, query_batch=1)
    assert result["verified_n"] == 2 and result["verbatim_donor_n"] == 1
    assert result["rows"][0]["train_donor"] == "train/a"
    assert result["rows"][1]["train_donor"] == "train/b"
    predicted["dev__a"] = predicted["dev__b"]
    with pytest.raises(ValueError, match="does not match train donor"):
        audit(train, dev, predicted, seed=0)
