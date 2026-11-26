"""Read-only EGSet12 symbolic quality gate; never loads a model or predicts."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.chord_dp import enumerate_states
from features.event_features import featurize_events
from features.sequence import compute_gaps

RAW = ROOT / "data/raw/stage8/egset12"
EVENTS = ROOT / "data/processed/stage8/egset12_events_high_to_low_v2.jsonl"
OUT = ROOT / "outputs/stage8/egset12_quality_audit.json"
ADAPTED = ROOT / "data/processed/stage8/egset12_events_feature_ready_v3.jsonl"
OPEN_HIGH_TO_LOW = (64, 59, 55, 50, 45, 40)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    by_track = defaultdict(list)
    for line in EVENTS.open(encoding="utf-8"):
        event = json.loads(line)
        by_track[event["track_id"]].append(event)
    problems = []
    reports = []
    adapted_all = []
    if len(by_track) != 12 or sum(map(len, by_track.values())) != 1567:
        problems.append("Unexpected normalized population")
    for tid, rows in sorted(by_track.items()):
        source = RAW / f"{tid}.jams"
        audio = RAW / f"{tid}.wav"
        score = RAW / f"{tid}.gp"
        if not all(p.exists() for p in (source, audio, score)):
            problems.append(f"Missing source file for {tid}")
            continue
        jams = json.loads(source.read_text(encoding="utf-8"))
        note_rows = []
        for ann in jams["annotations"]:
            if ann["namespace"] == "note_midi":
                note_rows.extend(ann["data"] if isinstance(ann["data"], list) else ann["data"]["data"])
        with wave.open(str(audio), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            audio_meta = {"sample_rate": wav.getframerate(), "channels": wav.getnchannels(),
                          "duration_sec": duration}
        ordered = sorted(rows, key=lambda e: (e["onset"], e["pitch"], e["string"], e["duration"]))
        physical = sum(0 <= e["string"] < 6 and 0 <= e["fret"] <= 24 and
                       OPEN_HIGH_TO_LOW[e["string"]] + e["fret"] == e["pitch"] for e in ordered)
        outside = sum(e["onset"] < 0 or e["duration"] <= 0 or
                      e["onset"] + e["duration"] > duration + .05 for e in ordered)
        group = -1
        anchor = None
        adapted = []
        for event in ordered:
            if anchor is None or event["onset"] - anchor > .030000001:
                group += 1
                anchor = event["onset"]
            adapted.append({**event, "chord_group": group, "beat_phase": 0.0})
        sizes = Counter(e["chord_group"] for e in adapted)
        for event in adapted:
            event["chord_size"] = sizes[event["chord_group"]]
        group_pitches = defaultdict(list)
        for event in adapted:
            group_pitches[event["chord_group"]].append(event["pitch"])
        no_state = sum(not enumerate_states(pitches) for pitches in group_pitches.values())
        feature = featurize_events(adapted)
        gaps = compute_gaps(adapted)
        feature_ok = (len(feature["pitch_index"]) == len(adapted) == len(gaps) and
                      all(math.isfinite(float(x)) for row in feature["continuous"] for x in row) and
                      all(math.isfinite(float(x)) for x in gaps))
        if len(note_rows) != len(rows):
            problems.append(f"JAMS count mismatch {tid}")
        if physical != len(rows) or outside or no_state or not feature_ok:
            problems.append(f"Symbolic quality failure {tid}")
        adapted_all.extend(adapted)
        reports.append({"track_id": tid, "events": len(rows), "jams_events": len(note_rows),
                        "physical_valid": physical, "outside_audio_bounds": outside,
                        "groups": len(group_pitches), "dp_groups_without_state": no_state,
                        "feature_ok_with_missing_phase_fallback": feature_ok,
                        "jams_sha256": digest(source), "gp_sha256": digest(score),
                        "wav_sha256": digest(audio), **audio_meta})
    if not problems:
        ADAPTED.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in adapted_all), encoding="utf-8")
    result = {"status": "PASS_SCOPED_ORACLE_STRING_ONLY" if not problems else "FAIL",
              "source": "EGSet12 official 12 JAMS/WAV/GP triplets",
              "normalized_events_sha256": digest(EVENTS), "tracks": len(reports),
              "feature_ready_events": ADAPTED.relative_to(ROOT).as_posix() if not problems else None,
              "feature_ready_sha256": digest(ADAPTED) if not problems else None,
              "events": sum(r["events"] for r in reports), "problems": problems,
              "source_performer_groups": 1,
              "beat_phase": "JAMS has no beat grid; feature encoder uses explicit phase=0 fallback",
              "technique_labels_available": False, "acoustic_alignment_verified": False,
              "models_loaded": False, "predictions_accessed": False,
              "per_track": reports}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_track"}, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
