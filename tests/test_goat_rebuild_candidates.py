from scripts.s8_goat_rebuild_candidates import join_events


def event(pitch, quarters, seconds):
    return {'pitch': pitch, 'onset_quarters': quarters, 'onset': seconds}


def test_missing_fine_note_does_not_shift_repeated_pitch_labels():
    score = [{'pitch': 64, 'onset_quarters': q, 'string': s} for q, s in
             [(0, 0), (1, 1), (2, 2)]]
    source = [event(64, q, .5*q) for q in (0, 1, 2)]
    aligned = [{'pitch': 64, 'onset': t} for t in (0, 1)]
    pairs, issues = join_events(score, source, aligned)
    assert not issues
    assert [label['string'] for label, _, _ in pairs] == [0, 2]


def test_same_pitch_unison_is_not_assigned_arbitrary_string():
    score = [{'pitch': 64, 'onset_quarters': 0, 'string': s} for s in (0, 1)]
    source = [event(64, 0, 0), event(64, 0, 0)]
    aligned = [{'pitch': 64, 'onset': 0}, {'pitch': 64, 'onset': 0}]
    assert join_events(score, source, aligned)[0] == []
