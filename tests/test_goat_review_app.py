from copy import deepcopy

from scripts.s8_goat_review_app import FIELDS, clip_view, save_review, summarize


def manifest(n=2):
    return {"clips": [{"category": "single_note", "sample_index": i, "item": "x",
                       "source_onset": 1.0, "source_end": 1.2, "clip_start": .5,
                       "file": "clip.wav", "reference_file": "reference.wav",
                       "target_event_count": 1, "context_reference_event_count": 2,
                       "review": {"reviewer_note": ""}} for i in range(n)]}


def sample(n=2):
    event = {"pitch": 64, "string": 0, "fret": 0, "onset": 1.0, "duration": .2, "techniques": []}
    return {"single_note": [{"events": [event]} for _ in range(n)],
            "polyphonic_group": [], "cross_group_sustain": []}


def test_clip_view_has_audio_and_event_table():
    view = clip_view(manifest(), sample(), 0)
    assert view[0] == 0 and view[5][0][:3] == [64, "1弦/高E", 0]


def test_summary_incomplete_before_review():
    result = summarize(manifest())
    assert result["status"] == "INCOMPLETE"
    assert all(result["metrics"][field]["missing"] == 2 for field in FIELDS)


def test_summary_pass_and_fail_are_deterministic(monkeypatch, tmp_path):
    from scripts import s8_goat_review_app as app
    monkeypatch.setattr(app, "MANIFEST", tmp_path / "manifest.json")
    payload = manifest()
    for i in range(2):
        payload = save_review(payload, i, "通过", "通过", "通过", "通过", "ok")
    assert summarize(payload)["status"] == "PASS"
    failed = deepcopy(payload)
    failed["clips"][0]["review"]["pitch_ok"] = False
    assert summarize(failed)["status"] == "FAIL"
