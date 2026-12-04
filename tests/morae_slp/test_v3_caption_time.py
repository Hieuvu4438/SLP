from configs.experiments.morae_slp.probe_v3_caption_time import lexical_pairs
from configs.experiments.morae_slp.score_completion_bt import caption_pairs


def test_gloss_pairs_only_use_one_substitution_and_unique_ids():
    rows = [
        {"text": "A", "gloss": "GOOD DAY"},
        {"text": "B", "gloss": "GOOD NIGHT"},
        {"text": "C", "gloss": "BAD DAY"},
        {"text": "D", "gloss": "BAD NIGHT"},
        {"text": "E", "gloss": "BAD NIGHT TODAY"},
    ]
    pairs, candidates = lexical_pairs(rows)
    assert candidates == 4
    assert len({i for pair in pairs for i in pair}) == 2 * len(pairs) == 4
    for i, j in pairs:
        left, right = (rows[n]["gloss"].split() for n in (i, j))
        assert sum(x != y for x, y in zip(left, right, strict=True)) == 1


def test_caption_assignment_supports_data_without_gloss_annotations():
    rows = [{"text": "one large hat"}, {"text": "one small hat"}, {"text": "a cat"}]
    assert caption_pairs(rows, [[0] * 40, [0] * 41, [0] * 90]) == [(0, 1)]
