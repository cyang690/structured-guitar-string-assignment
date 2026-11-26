import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from s65_conditions import build_conditions, regroup


def test_regroup_preserves_ids_and_rebuilds_chord_size():
    events = [{"onset": .04, "_source_index": 2, "_event_key": "g:2"},
              {"onset": .00, "_source_index": 0, "_event_key": "g:0"},
              {"onset": .01, "_source_index": 1, "_event_key": "g:1"}]
    out = regroup(events)
    assert [e["_event_key"] for e in out] == ["g:0", "g:1", "g:2"]
    assert [e["chord_size"] for e in out] == [2, 2, 1]


def test_truth_features_are_confined_to_diagnostic_conditions():
    truth = [{"onset": .0, "duration": .2, "beat_phase": .25, "pitch": 60,
              "string": 2, "chord_group": 0, "chord_size": 1}]
    gaps = [{"onset": .01, "duration": .1, "beat_phase": 0., "pitch": 60,
             "string": -1, "chord_group": 0, "chord_size": 1}]
    pair = [{"truth_index": 0, "pred_index": 0}]
    out = build_conditions(truth, gaps, pair)
    assert out["G_base"][0]["duration"] == .1
    assert out["G_base"][0]["beat_phase"] == 0.
    assert out["G_restore_features"][0]["duration"] == .2
    assert out["G_restore_duration"][0]["duration"] == .2
    assert out["G_restore_duration"][0]["beat_phase"] == 0.
    assert out["G_restore_beat_phase"][0]["duration"] == .1
    assert out["G_restore_beat_phase"][0]["beat_phase"] == .25
    assert out["G_restore_onset"][0]["onset"] == .0
    assert gaps[0]["onset"] == .01
