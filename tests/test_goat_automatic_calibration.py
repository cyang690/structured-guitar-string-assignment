import wave
from pathlib import Path

import numpy as np

from scripts.s8_goat_automatic_calibration import audit_clip


def write_tone(path: Path, pitch=69, onset=.5, duration=.5, sr=22050):
    t = np.arange(int(1.5 * sr)) / sr
    y = np.zeros_like(t)
    mask = (t >= onset) & (t < onset + duration)
    y[mask] = .5 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t[mask])
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes((y * 32767).astype("<i2").tobytes())


def test_matching_tone_is_supported(tmp_path):
    path = tmp_path / "tone.wav"
    write_tone(path)
    event = {"pitch": 69, "string": 0, "fret": 5, "onset": 10.5, "duration": .5}
    result = audit_clip(path, {"clip_start": 10.0}, [event])
    assert result["checks"]["non_silent"]
    assert result["checks"]["onset_support"]
    assert result["checks"]["pitch_support"]
    assert result["checks"]["string_fret_physical"]


def test_wrong_pitch_is_flagged(tmp_path):
    path = tmp_path / "tone.wav"
    write_tone(path, pitch=60)
    event = {"pitch": 69, "string": 0, "fret": 5, "onset": .5, "duration": .5}
    result = audit_clip(path, {"clip_start": 0.0}, [event])
    assert not result["checks"]["pitch_support"]
