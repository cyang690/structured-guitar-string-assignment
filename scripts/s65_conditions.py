"""Stage 6.5 frozen, event-ID-preserving diagnostic input transformations."""
from __future__ import annotations

from collections import Counter

TOL = 0.030
EPS = 1e-9


def regroup(events: list[dict]) -> list[dict]:
    """Return copies sorted by onset/original index, with rebuilt 30 ms groups."""
    out = [dict(e) for e in events]
    out.sort(key=lambda e: (float(e["onset"]), int(e["_source_index"])))
    first = None
    group = -1
    for e in out:
        if first is None or e["onset"] - first > TOL + EPS:
            group += 1
            first = e["onset"]
        e["chord_group"] = group
    sizes = Counter(e["chord_group"] for e in out)
    for e in out:
        e["chord_size"] = sizes[e["chord_group"]]
    assert len({e["_event_key"] for e in out}) == len(out)
    return out


def build_conditions(truth: list[dict], gaps_ds: list[dict], pairs: list[dict]) -> dict[str, list[dict]]:
    """Use fixed original indices; oracle values appear only in diagnostic branches."""
    t_of_g = {int(p["pred_index"]): int(p["truth_index"]) for p in pairs}
    matched_t = set(t_of_g.values())
    oracle = [{**e, "_source_index": i, "_event_key": f"t:{i}"}
              for i, e in enumerate(truth)]
    gaps = [{**e, "_source_index": i, "_event_key": f"g:{i}"}
            for i, e in enumerate(gaps_ds)]
    assert len({e["_event_key"] for e in gaps}) == len(gaps)
    assert [e["_source_index"] for e in gaps] == list(range(len(gaps)))
    conditions = {
        "O_full": oracle,
        "O_detected": regroup([e for e in oracle if e["_source_index"] in matched_t]),
        "G_base": gaps,
        "G_no_extra": regroup([e for e in gaps if e["_source_index"] in t_of_g]),
    }
    restored = [dict(e) for e in gaps]
    duration_only = [dict(e) for e in gaps]
    beat_only = [dict(e) for e in gaps]
    onset = [dict(e) for e in gaps]
    for gi, ti in t_of_g.items():
        restored[gi]["duration"] = truth[ti]["duration"]
        restored[gi]["beat_phase"] = truth[ti]["beat_phase"]
        duration_only[gi]["duration"] = truth[ti]["duration"]
        beat_only[gi]["beat_phase"] = truth[ti]["beat_phase"]
        onset[gi]["onset"] = truth[ti]["onset"]
    conditions["G_restore_features"] = restored
    conditions["G_restore_duration"] = duration_only
    conditions["G_restore_beat_phase"] = beat_only
    conditions["G_restore_onset"] = regroup(onset)
    for name, events in conditions.items():
        keys = {e["_event_key"] for e in events}
        expected = {f"t:{i}" for i in matched_t} if name.startswith("O_") else {
            f"g:{i}" for i in t_of_g}
        assert expected <= keys, (name, expected - keys)
    return conditions
