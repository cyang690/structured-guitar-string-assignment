"""Objective DSP audit for the frozen GOAT calibration sample.

This replaces infeasible millisecond/string human judgements. It does not run
the project's transcription or fretting models and does not inspect test scores.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/stage8/goat"
MANIFEST = BASE / "calibration_review_manifest.json"
SAMPLE = BASE / "calibration_sample.json"
EVENTS = BASE / "events_candidates.jsonl"
OUT = BASE / "automatic_calibration.json"

# Frozen before results are computed. These are gross-error QA gates, not a
# claim of sample-accurate ground truth.
THRESHOLDS = {
    "clip_min_rms_db": -50.0,
    "nearest_onset_max_seconds": 0.150,
    "fft_local_peak_tolerance_hz": 18.0,
    "event_min_pitch_salience_rate": 0.85,
    "event_min_onset_support_rate": 0.80,
    "clip_min_midpoint_energy_db_over_floor": 6.0,
    "sample_min_pass_rate": 0.90,
}


def _sample_lookup(sample: dict) -> dict[tuple[str, int], dict]:
    return {(category, i): row for category in ("single_note", "polyphonic_group", "cross_group_sustain")
            for i, row in enumerate(sample[category])}


def _target_events(row: dict) -> list[dict]:
    return row.get("events") or [row["event"]]


def audit_clip(path: Path, clip: dict, target_events: list[dict]) -> dict:
    sr, raw = wavfile.read(path)
    y = raw.astype(np.float64)
    if y.ndim == 2: y = y.mean(axis=1)
    scale = np.iinfo(raw.dtype).max if np.issubdtype(raw.dtype, np.integer) else max(1.0, float(np.max(np.abs(y))))
    y /= scale
    if not len(y):
        return {"status": "FAIL", "reasons": ["empty_audio"]}
    frame_length, hop = 2048, 256
    starts = np.arange(0, max(1, len(y) - frame_length + 1), hop)
    rms = np.array([np.sqrt(np.mean(y[s:s + frame_length] ** 2)) for s in starts])
    rms_db = 20 * np.log10(np.maximum(rms, 1e-12))
    clip_rms_db = float(20 * np.log10(np.sqrt(np.mean(y * y)) + 1e-12))
    floor_db = float(np.percentile(rms_db, 20))
    rises = np.diff(rms, prepend=rms[0])
    threshold = max(float(np.percentile(rises, 85)), float(np.max(rms)) * 0.015)
    peak_frames = [i for i in range(1, len(rises) - 1)
                   if rises[i] >= threshold and rises[i] >= rises[i - 1] and rises[i] >= rises[i + 1]]
    detected = np.asarray(peak_frames, dtype=float) * hop / sr
    rms_times = starts / sr
    per_event = []
    for event in target_events:
        relative = float(event["onset"] - clip["clip_start"])
        nearest = float(np.min(np.abs(detected - relative))) if len(detected) else None
        onset_ok = nearest is not None and nearest <= THRESHOLDS["nearest_onset_max_seconds"]
        center = int((relative + 0.08) * sr)
        half = 4096
        segment = y[max(0, center - half):min(len(y), center + half)]
        pitch_peak_distance = None
        pitch_ok = False
        if len(segment) >= 1024:
            spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
            frequencies = np.fft.rfftfreq(len(segment), 1 / sr)
            expected = 440.0 * 2 ** ((int(event["pitch"]) - 69) / 12)
            band = np.where((frequencies >= expected - 35) & (frequencies <= expected + 35))[0]
            if len(band):
                peak_frequency = float(frequencies[band[np.argmax(spectrum[band])]])
                pitch_peak_distance = abs(peak_frequency - expected)
                local_energy = float(np.max(spectrum[band]))
                pitch_ok = (pitch_peak_distance <= THRESHOLDS["fft_local_peak_tolerance_hz"]
                            and local_energy >= float(np.percentile(spectrum, 85)))
        midpoint = relative + min(float(event["duration"]), 1.0) / 2
        mid_frame = int(np.argmin(np.abs(rms_times - midpoint)))
        mid_over_floor = float(rms_db[mid_frame] - floor_db)
        duration_ok = mid_over_floor >= THRESHOLDS["clip_min_midpoint_energy_db_over_floor"]
        per_event.append({"pitch": event["pitch"], "string": event["string"], "fret": event["fret"],
                          "relative_onset": relative, "nearest_detected_onset_seconds": nearest,
                          "onset_supported": onset_ok, "fft_pitch_peak_distance_hz": pitch_peak_distance,
                          "pitch_supported": pitch_ok, "midpoint_db_over_floor": mid_over_floor,
                          "duration_midpoint_supported": duration_ok})
    onset_rate = sum(e["onset_supported"] for e in per_event) / max(1, len(per_event))
    pitch_rate = sum(e["pitch_supported"] for e in per_event) / max(1, len(per_event))
    duration_rate = sum(e["duration_midpoint_supported"] for e in per_event) / max(1, len(per_event))
    physical = all((64, 59, 55, 50, 45, 40)[e["string"]] + e["fret"] == e["pitch"] for e in target_events)
    checks = {"non_silent": clip_rms_db >= THRESHOLDS["clip_min_rms_db"],
              "onset_support": onset_rate >= THRESHOLDS["event_min_onset_support_rate"],
              "pitch_support": pitch_rate >= THRESHOLDS["event_min_pitch_salience_rate"],
              "duration_support": duration_rate >= THRESHOLDS["event_min_onset_support_rate"],
              "string_fret_physical": physical}
    return {"status": "PASS" if all(checks.values()) else "FLAG", "checks": checks,
            "clip_rms_db": clip_rms_db, "noise_floor_db": floor_db,
            "onset_support_rate": onset_rate, "pitch_support_rate": pitch_rate,
            "duration_support_rate": duration_rate, "events": per_event}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    lookup = _sample_lookup(sample)
    results = []
    for index, clip in enumerate(manifest["clips"]):
        row = lookup[(clip["category"], clip["sample_index"])]
        audit = audit_clip(ROOT / clip["file"], clip, _target_events(row))
        audit.update({"index": index, "category": clip["category"], "item": clip["item"], "file": clip["file"]})
        results.append(audit)
    pass_rate = sum(r["status"] == "PASS" for r in results) / len(results)
    check_counts = {name: dict(Counter("pass" if r["checks"][name] else "flag" for r in results))
                    for name in next(r for r in results if "checks" in r)["checks"]}
    payload = {"status": "PASS" if pass_rate >= THRESHOLDS["sample_min_pass_rate"] else "FLAG",
               "scope": "automatic gross-error calibration; not sample-accurate annotation proof",
               "model_predictions_run": False, "thresholds_frozen_before_run": THRESHOLDS,
               "clips": len(results), "clip_pass_rate": pass_rate, "check_counts": check_counts,
               "flagged_indices": [r["index"] for r in results if r["status"] != "PASS"],
               "results": results}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
