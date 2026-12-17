"""Guards of the frozen evaluation CLI for MoRAE V3 + Multi-Mask checkpoints."""

from __future__ import annotations

import json

import pytest

from methods.morae_slp.multimask.evaluate import (append_test_access, file_sha256,
                                                  parse_args, refuse_dirty_test)


def test_test_split_refuses_dirty_tree_unless_allowed():
    with pytest.raises(SystemExit):
        refuse_dirty_test("test", dirty=True, allow_dirty=False)
    refuse_dirty_test("test", dirty=True, allow_dirty=True)
    refuse_dirty_test("test", dirty=False, allow_dirty=False)
    refuse_dirty_test("val", dirty=True, allow_dirty=False)


def test_default_split_is_val_and_test_is_explicit():
    assert parse_args(["--flow-dir", "x"]).split == "val"
    assert parse_args(["--flow-dir", "x", "--split", "test"]).split == "test"


def test_access_log_appends_one_json_line_per_call(tmp_path):
    log = tmp_path / "results" / "log.jsonl"
    append_test_access(log, {"a": 1})
    append_test_access(log, {"a": 2})
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows == [{"a": 1}, {"a": 2}]


def test_file_sha256_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "f.bin"
    path.write_bytes(b"abc" * 1000)
    assert file_sha256(path) == hashlib.sha256(b"abc" * 1000).hexdigest()
