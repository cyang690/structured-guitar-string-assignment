from scripts.s8_goat_quality_screen import choose_events


def test_choose_events_is_deterministic_and_spans_track():
    events = [{"onset": float(i), "pitch": 60, "string": 2, "chord_group": i} for i in range(100)]
    picked = choose_events(events, 12)
    assert len(picked) == 12
    assert picked[0]["onset"] == 0 and picked[-1]["onset"] == 99
    assert picked == choose_events(list(reversed(events)), 12)


def test_choose_events_prefers_distinct_groups():
    events = [{"onset": i / 10, "pitch": 60 + i, "string": 2, "chord_group": i // 2} for i in range(10)]
    picked = choose_events(events, 4)
    assert len({e["chord_group"] for e in picked}) == 4
