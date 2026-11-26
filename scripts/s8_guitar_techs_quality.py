"""Read-only Guitar-TECHS quality audit; never runs a model or opens GOAT."""
import json
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8b_external_data_audit import parse_midi, tick_converter

BASE = ROOT / "data/raw/stage8/guitar_techs/extracted/P3_music"
EVENTS = ROOT / "data/processed/stage8/guitar_techs_events_high_to_low_v2.jsonl"
OUT = ROOT / "outputs/stage8/guitar_techs_quality_audit.json"


def main():
    rows = [json.loads(line) for line in EVENTS.read_text(encoding="utf-8").splitlines()]
    by_track = defaultdict(list)
    for row in rows:
        by_track[row["track_id"]].append(row)
    reports = []
    for tid, events in sorted(by_track.items()):
        audio = BASE / "audio/directinput" / f"directinput_{tid}.wav"
        midi = BASE / "midi" / f"midi_{tid}.mid"
        with wave.open(str(audio), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            audio_meta = {"sample_rate": wav.getframerate(), "channels": wav.getnchannels(),
                          "duration_sec": duration}
        division, tracks = parse_midi(midi)
        tempos = [item for _, changes, _ in tracks for item in changes]
        beat = tick_converter(division, tempos)
        # MIDI events use exactly this tempo map. The beat grid is not inferred
        # from the sound or from string labels.
        quarter_sec = beat(division) - beat(0)
        max_end = max(e["onset"] + e["duration"] for e in events)
        outside = sum(e["onset"] < 0 or e["onset"] + e["duration"] > duration + .05 for e in events)
        out_of_domain = Counter(e["exclusion_reasons"][0] for e in events if not e["core_eligible"])
        reports.append({"track_id": tid, "midi": midi.relative_to(ROOT).as_posix(),
                        "di_audio": audio.relative_to(ROOT).as_posix(), **audio_meta,
                        "midi_end_sec": max_end, "events": len(events),
                        "core_events": sum(e["core_eligible"] for e in events),
                        "outside_audio_bounds": outside, "out_of_domain": dict(out_of_domain),
                        "initial_quarter_sec": quarter_sec,
                        "source_performer_group": "P3_music"})
    result = {"source": "Guitar-TECHS P3_music", "tracks": len(reports),
              "events": len(rows), "core_events": sum(e["core_eligible"] for e in rows),
              "outside_audio_bounds": sum(r["outside_audio_bounds"] for r in reports),
              "independent_performer_groups": 1,
              "technique_labels_in_midi": False,
              "acoustic_onset_alignment_verified": False,
              "note": "Bounds and MIDI tempo are necessary checks, not acoustic alignment or technique proof.",
              "per_track": reports}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_track"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
