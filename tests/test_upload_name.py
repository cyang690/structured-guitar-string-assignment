"""An identical recording uploaded under a new name must use its current label."""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web import app


def test_renamed_cached_upload_updates_result_header(monkeypatch, tmp_path):
    event = {"pitch": 60, "onset": 0., "duration": .2, "chord_group": 0}
    pred = {"pred_string": 2, "pred_fret": 5}
    cached = {
        "source_name": "333.m4a", "events": [event],
        "predictions": {method: [dict(pred)] for method in app.METHODS.values()},
        "probabilities": {}, "exports": {}, "runtime": {"cache_hit": True},
    }

    class CachedPipeline:
        def process(self, path):
            return deepcopy(cached)

    monkeypatch.setattr(app, "pipeline", lambda: CachedPipeline())
    for name in ["333.m4a", "stairway to heaven.m4a"]:
        audio = tmp_path / name
        audio.write_bytes(b"identical recording")
        result = app.analyse(str(audio), progress=lambda *args, **kwargs: None)
        state, _, header = result[:3]
        assert state["source_name"] == name
        assert name in header
        assert state["playback_path"] == str(audio.resolve())
        assert state["predictions"] == cached["predictions"]
        switched = app.switch_method(state, "Transformer")
        assert name in switched[0]
    assert cached["source_name"] == "333.m4a"
