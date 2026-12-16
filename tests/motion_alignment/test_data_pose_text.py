"""Tests for pose layout, union dataset/sampler, and SentencePiece->mBART text encoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from methods.motion_alignment.data import (
    BODY_PART_IDX,
    LHAND_PART_IDX,
    POSE_DIM,
    RHAND_PART_IDX,
    FrozenTextEncoder,
    MotionClipDataset,
    SentencePieceMBartTokenizer,
    TextFeatureCache,
    UnionBucketBatchSampler,
    append_deltas,
    collate_motion_clips,
    downsample_mask,
    frame_deltas,
    join_pose_parts,
    lang_to_id,
    load_soke_stats_tensors,
    make_length_mask,
    masked_text_mean,
    normalize_pose,
    normalize_sentence_text,
    split_pose_parts,
    unnormalize_pose,
)
from methods.motion_alignment.data.text import resolve_mbart_snapshot
from slp.data.base import Split


def _make_dummy_split(source: str, lang: str, lengths: list[int], split_name: str = "train") -> Split:
    inputs = [
        {"name": f"{source}_clip_{i}", "text": f"sample sentence {i} in {lang}", "src": source, "lang": lang}
        for i in range(len(lengths))
    ]
    rng = np.random.default_rng(42 + len(lengths))
    targets = [rng.standard_normal((t, POSE_DIM)).astype(np.float32) for t in lengths]
    return Split(inputs=inputs, targets=targets, meta={"source": source, "split": split_name})


def test_pose_split_join_roundtrip_and_no_hand_swap():
    torch.manual_seed(0)
    x = torch.randn(3, 16, POSE_DIM)
    # Tag distinct signatures on body, lhand, rhand, jaw, expr
    x[..., 0:30] += 10.0
    x[..., 30:75] += 20.0
    x[..., 75:120] += 30.0
    x[..., 120:133] += 40.0

    xb, xl, xr = split_pose_parts(x)
    assert xb.shape == (3, 16, 43)
    assert xl.shape == (3, 16, 45)
    assert xr.shape == (3, 16, 45)
    assert torch.equal(xb, x[..., list(BODY_PART_IDX)])
    assert torch.equal(xl, x[..., list(LHAND_PART_IDX)])
    assert torch.equal(xr, x[..., list(RHAND_PART_IDX)])
    # Ensure left and right hand are NOT swapped
    assert xl.mean() < xr.mean() - 5.0

    rebuilt = join_pose_parts(xb, xl, xr)
    assert torch.equal(rebuilt, x)

    # Also test 2D [T, 133]
    xb2, xl2, xr2 = split_pose_parts(x[0])
    assert torch.equal(join_pose_parts(xb2, xl2, xr2), x[0])


def test_frame_deltas_and_masking():
    x = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)
    mask = make_length_mask(torch.tensor([4, 6]), max_len=6)
    d = frame_deltas(x, mask)
    assert torch.all(d[:, 0] == 0)
    assert torch.allclose(d[0, 1:4], x[0, 1:4] - x[0, 0:3])
    assert torch.all(d[0, 4:] == 0)
    assert torch.allclose(d[1, 1:6], x[1, 1:6] - x[1, 0:5])

    app = append_deltas(x, mask)
    assert app.shape == (2, 6, 8)
    assert torch.all(app[0, 4:] == 0)

    dm2 = downsample_mask(mask, stride=2)
    assert dm2.tolist() == [[True, True, False], [True, True, True]]


def test_soke_stats_normalize_roundtrip():
    stats_path = Path("third_party/SOKE/deps/stats")
    if not (stats_path / "mean.pt").exists():
        pytest.skip("SOKE stats not present")
    mean, std = load_soke_stats_tensors(stats_path)
    assert mean.shape == (133,) and std.shape == (133,)
    assert torch.all(std > 0)
    x = torch.randn(4, 12, 133)
    raw = unnormalize_pose(x, mean, std)
    back = normalize_pose(raw, mean, std)
    assert torch.allclose(back, x, atol=1e-5)


def test_union_dataset_bucket_sampler_and_collate():
    sp_p = _make_dummy_split("phoenix", "de_DGS", [40, 44, 120, 200])
    sp_c = _make_dummy_split("csl", "zh_CSL", [52, 60, 100, 108, 180, 240, 300, 360, 400])
    sp_h = _make_dummy_split("how2sign", "en_ASL", [48] * 16)

    ds = MotionClipDataset([sp_p, sp_c, sp_h])
    assert len(ds) == 4 + 9 + 16
    assert lang_to_id("de_DGS") == 0
    assert lang_to_id("zh_CSL") == 1
    assert lang_to_id("en_ASL") == 2

    sampler = UnionBucketBatchSampler(
        ds,
        batch_size=4,
        sampler_exponent=0.5,
        bucket_ends=(64, 96, 128, 192, 256, 320, 400),
        epoch_size=2900,
        seed=7,
    )
    # Expected probs proportional to sqrt([9, 16, 4]) = [3, 4, 2] -> [3/9, 4/9, 2/9]
    expected_p = np.array([3.0, 4.0, 2.0]) / 9.0
    assert np.allclose(sampler.source_probs, expected_p, atol=1e-6)

    batches = list(sampler)
    total_yielded = sum(len(b) for b in batches)
    # Never drops rare tail buckets!
    assert total_yielded == 2900
    assert sum(sampler.frames_seen_per_source.values()) > 0
    # Verify all items in each batch belong to the same bucket ceiling
    for b in batches[:20]:
        bucket_ids = {sampler._bucket_id(ds.records[i].length) for i in b}
        assert len(bucket_ids) == 1

    # Verify collate pads to multiple of 4 and builds proper masks
    items = [ds[0], ds[2], ds[4]]
    batch = collate_motion_clips(items, multiple=4)
    assert batch.poses.shape == (3, 120, POSE_DIM)
    assert batch.mask.shape == (3, 120)
    assert batch.lengths.tolist() == [40, 120, 52]
    assert torch.all(batch.poses[0, 40:] == 0)
    assert torch.all(~batch.mask[0, 40:])
    assert torch.all(batch.mask[0, :40])


def test_text_encoder_bytes_and_cache(tmp_path):
    enc = FrozenTextEncoder(backend="bytes", max_tokens=32, byte_dim=64)
    assert all(not p.requires_grad for p in enc.parameters())
    out = enc(["Hallo Welt!", "你好世界", "Hello, world!"], [0, 1, 2])
    assert out["tokens"].shape[0] == 3
    assert out["tokens"].shape[2] == 64
    assert out["input_embeddings"].shape == out["tokens"].shape
    assert out["mask"].dtype == torch.bool
    mean_vec = masked_text_mean(out["tokens"], out["mask"])
    assert mean_vec.shape == (3, 64)
    assert torch.isfinite(mean_vec).all()

    # Unicode NFC normalization
    assert normalize_sentence_text("  Hallo   Welt \n") == "Hallo Welt"

    # Cache round-trip
    cache = TextFeatureCache(tmp_path / "tcache")
    records = [
        (("phoenix", "train", "c0"), "Hallo Welt!", 0),
        (("csl", "train", "c1"), "你好世界", 1),
    ]
    cache.build_and_save(enc, records, batch_size=2, device="cpu")
    assert len(cache) == 2

    cache2 = TextFeatureCache(tmp_path / "tcache")
    cache2.load()
    assert len(cache2) == 2
    assert cache2.metadata["token_ids_sha256"] == cache.metadata["token_ids_sha256"]


def test_mbart_sentencepiece_exact_tokenization_if_available():
    try:
        snap = resolve_mbart_snapshot()
    except FileNotFoundError:
        pytest.skip("Local mBART snapshot not available")
    tok = SentencePieceMBartTokenizer(snap, max_tokens=288)
    ids_de, cm_de = tok.encode_one("Hallo Welt", 0)
    ids_zh, cm_zh = tok.encode_one("你好", 1)
    ids_en, cm_en = tok.encode_one("Hello world", 2)
    assert ids_de[-2:] == [tok.eos_token_id, tok.lang_token_ids["de_DE"]]
    assert ids_zh[-2:] == [tok.eos_token_id, tok.lang_token_ids["zh_CN"]]
    assert ids_en[-2:] == [tok.eos_token_id, tok.lang_token_ids["en_XX"]]
    assert cm_de[-2:] == [False, False]
    assert any(cm_de) and any(cm_zh) and any(cm_en)

    # Verify truncation counter on long input
    tok_short = SentencePieceMBartTokenizer(snap, max_tokens=6)
    ids_long, _ = tok_short.encode_one("this is a much longer sentence with many tokens", 2)
    assert len(ids_long) == 6
    assert ids_long[-2:] == [tok_short.eos_token_id, tok_short.lang_token_ids["en_XX"]]
    assert tok_short.truncated_count == 1
