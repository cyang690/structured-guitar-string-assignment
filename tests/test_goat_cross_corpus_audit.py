from scripts.s8_goat_cross_corpus_audit import shingles, symbolic_tokens


def events(pitches):
    return [{"onset": float(i), "pitch": pitch, "chord_group": i} for i, pitch in enumerate(pitches)]


def test_fingerprint_is_transposition_invariant():
    a = shingles(symbolic_tokens(events([60, 62, 64, 65, 67, 69, 71])))
    b = shingles(symbolic_tokens(events([65, 67, 69, 70, 72, 74, 76])))
    assert a == b


def test_fingerprint_distinguishes_interval_sequence():
    a = shingles(symbolic_tokens(events([60, 62, 64, 65, 67, 69, 71])))
    b = shingles(symbolic_tokens(events([60, 61, 63, 66, 70, 71, 72])))
    assert a != b
