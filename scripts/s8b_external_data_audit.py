"""Audit and normalize the public Stage 8 external datasets.

This script never runs a model. It converts EGSet12 JAMS and Guitar-TECHS
per-string MIDI into one event schema, verifies fretboard invariants, and writes
group-level manifests before any external prediction is allowed.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "stage8"
OUT = ROOT / "data" / "processed" / "stage8"
OPEN_PITCH = [40, 45, 50, 55, 59, 64]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def parse_track(data: bytes) -> tuple[str, list[tuple[int, int]], list[tuple[int, int, int]]]:
    """Return track name, tempo changes, and (tick, pitch, velocity-coded) events."""
    pos = tick = 0
    running = None
    name = ""
    tempos: list[tuple[int, int]] = []
    notes: list[tuple[int, int, int]] = []
    while pos < len(data):
        delta, pos = read_vlq(data, pos)
        tick += delta
        status = data[pos]
        if status < 0x80:
            if running is None:
                raise ValueError("running status without previous channel event")
            status = running
        else:
            pos += 1
            if status < 0xF0:
                running = status
        if status == 0xFF:
            meta_type = data[pos]
            pos += 1
            length, pos = read_vlq(data, pos)
            payload = data[pos : pos + length]
            pos += length
            if meta_type == 0x03:
                name = payload.decode("latin1")
            elif meta_type == 0x51 and length == 3:
                tempos.append((tick, int.from_bytes(payload, "big")))
            continue
        if status in (0xF0, 0xF7):
            length, pos = read_vlq(data, pos)
            pos += length
            continue
        kind = status & 0xF0
        ndata = 1 if kind in (0xC0, 0xD0) else 2
        payload = data[pos : pos + ndata]
        pos += ndata
        if kind == 0x90:
            pitch, velocity = payload
            notes.append((tick, pitch, velocity))
        elif kind == 0x80:
            pitch, _velocity = payload
            notes.append((tick, pitch, 0))
    return name, tempos, notes


def parse_midi(path: Path) -> tuple[int, list[tuple[str, list[tuple[int, int]], list[tuple[int, int, int]]]]]:
    raw = path.read_bytes()
    if raw[:4] != b"MThd":
        raise ValueError(f"not MIDI: {path}")
    header_len = struct.unpack(">I", raw[4:8])[0]
    _fmt, ntracks, division = struct.unpack(">HHH", raw[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE MIDI timing is not supported")
    pos = 8 + header_len
    tracks = []
    for _ in range(ntracks):
        if raw[pos : pos + 4] != b"MTrk":
            raise ValueError(f"missing MTrk in {path}")
        length = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        tracks.append(parse_track(raw[pos + 8 : pos + 8 + length]))
        pos += 8 + length
    return division, tracks


def tick_converter(division: int, tempos: list[tuple[int, int]]):
    changes = []
    for tick, tempo in sorted([(0, 500_000), *tempos], key=lambda row: row[0]):
        if changes and changes[-1][0] == tick:
            changes[-1] = (tick, tempo)
        else:
            changes.append((tick, tempo))

    def convert(tick: int) -> float:
        seconds = 0.0
        previous_tick, tempo = changes[0]
        for next_tick, next_tempo in changes[1:]:
            if tick <= next_tick:
                break
            seconds += (next_tick - previous_tick) * tempo / division / 1_000_000
            previous_tick, tempo = next_tick, next_tempo
        seconds += (tick - previous_tick) * tempo / division / 1_000_000
        return seconds

    return convert


def pair_notes(events: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    active: dict[int, list[int]] = defaultdict(list)
    paired = []
    for tick, pitch, velocity in events:
        if velocity:
            active[pitch].append(tick)
        elif active[pitch]:
            start = active[pitch].pop(0)
            paired.append((start, tick, pitch))
    if any(active.values()):
        raise ValueError(f"unclosed MIDI notes: {dict(active)}")
    return paired


def audit_egset12() -> tuple[list[dict], list[dict]]:
    events, groups = [], []
    base = RAW / "egset12"
    for jams_path in sorted(base.glob("*.jams")):
        track = jams_path.stem
        payload = json.loads(jams_path.read_text(encoding="utf-8"))
        count = 0
        for ann in payload["annotations"]:
            if ann["namespace"] != "note_midi":
                continue
            string = int(ann["annotation_metadata"]["data_source"])
            rows = ann["data"] if isinstance(ann["data"], list) else ann["data"]["data"]
            for row in rows:
                pitch = int(round(row["value"]))
                fret = pitch - OPEN_PITCH[string]
                events.append({
                    "source": "egset12", "group_id": f"egset12:{track}",
                    "track_id": track, "pitch": pitch, "onset": float(row["time"]),
                    "duration": float(row["duration"]), "string": string, "fret": fret,
                })
                count += 1
        groups.append({
            "group_id": f"egset12:{track}", "source": "egset12",
            "partition": "locked_external_test", "event_count": count,
            "annotation": str(jams_path.relative_to(ROOT)).replace("\\", "/"),
            "annotation_sha256": sha256(jams_path),
            "audio": f"data/raw/stage8/egset12/{track}.wav",
        })
    return events, groups


def audit_guitar_techs() -> tuple[list[dict], list[dict]]:
    events, groups = [], []
    midi_dir = RAW / "guitar_techs" / "extracted" / "P3_music" / "midi"
    name_to_string = {"E": 0, "A": 1, "D": 2, "G": 3, "B": 4, "e": 5}
    for midi_path in sorted(midi_dir.glob("*.mid")):
        track = midi_path.stem.split("_")[-1]
        division, tracks = parse_midi(midi_path)
        tempos = [item for _name, tempo, _notes in tracks for item in tempo]
        to_seconds = tick_converter(division, tempos)
        count = 0
        seen_names = set()
        for name, _tempo, raw_notes in tracks:
            if name not in name_to_string:
                continue
            if name in seen_names:
                raise ValueError(f"duplicate string track {name} in {midi_path}")
            seen_names.add(name)
            string = name_to_string[name]
            for start, end, pitch in pair_notes(raw_notes):
                onset = to_seconds(start)
                duration = to_seconds(end) - onset
                events.append({
                    "source": "guitar_techs", "group_id": f"guitar_techs:p3:{track}",
                    "track_id": track, "pitch": pitch, "onset": onset,
                    "duration": duration, "string": string,
                    "fret": pitch - OPEN_PITCH[string],
                })
                count += 1
        if seen_names != set(name_to_string):
            raise ValueError(f"expected six named string tracks in {midi_path}: {seen_names}")
        groups.append({
            "group_id": f"guitar_techs:p3:{track}", "source": "guitar_techs",
            "partition": "external_validation", "event_count": count,
            "annotation": str(midi_path.relative_to(ROOT)).replace("\\", "/"),
            "annotation_sha256": sha256(midi_path),
            "audio_variants": [
                f"data/raw/stage8/guitar_techs/extracted/P3_music/audio/directinput/directinput_{track}.wav",
                f"data/raw/stage8/guitar_techs/extracted/P3_music/audio/micamp/micamp_{track}.wav",
                f"data/raw/stage8/guitar_techs/extracted/P3_music/video/ego/ego_{track}.mp3",
                f"data/raw/stage8/guitar_techs/extracted/P3_music/video/exo/exo_{track}.mp3",
            ],
        })
    return events, groups


def structural_summary(events: list[dict], groups: list[dict]) -> dict:
    invalid = [e for e in events if not (0 <= e["string"] < 6 and 0 <= e["fret"] <= 24)]
    nonpositive = [e for e in events if e["duration"] <= 0 or e["onset"] < 0]
    for event in events:
        reasons = []
        if not 0 <= event["string"] < 6:
            reasons.append("invalid_string")
        if not 0 <= event["fret"] <= 24:
            reasons.append("outside_core_fret_range_or_pickup_artifact")
        if event["duration"] <= 0 or event["onset"] < 0:
            reasons.append("invalid_time")
        event["core_eligible"] = not reasons
        event["exclusion_reasons"] = reasons
    per_source = {}
    for source in sorted({g["source"] for g in groups}):
        source_events = [e for e in events if e["source"] == source]
        source_groups = [g for g in groups if g["source"] == source]
        per_source[source] = {
            "groups": len(source_groups), "events": len(source_events),
            "strings_present": sorted({e["string"] for e in source_events}),
            "pitch_range": [min(e["pitch"] for e in source_events), max(e["pitch"] for e in source_events)],
            "fret_range": [min(e["fret"] for e in source_events), max(e["fret"] for e in source_events)],
        }
    return {
        "status": "PASS" if not nonpositive else "FAIL",
        "group_count": len(groups), "event_count": len(events),
        "invalid_fretboard_events": len(invalid),
        "core_eligible_events": len(events) - len(invalid) - len(nonpositive),
        "policy_for_invalid_fretboard_events": "retained with core_eligible=false; excluded from the standard-tuning 0-24 fret core endpoint and reported separately",
        "nonpositive_time_events": len(nonpositive),
        "per_source": per_source,
        "interpretation": "24 public groups are available, but the locked test has only 12 groups; report as small-sample external validation, not a >=30-group confirmatory test.",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    eg_events, eg_groups = audit_egset12()
    gt_events, gt_groups = audit_guitar_techs()
    events = sorted(eg_events + gt_events, key=lambda x: (x["source"], x["track_id"], x["onset"], x["pitch"], x["string"]))
    groups = sorted(eg_groups + gt_groups, key=lambda x: x["group_id"])
    summary = structural_summary(events, groups)
    with (OUT / "external_events.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for event in events:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    (OUT / "external_groups.json").write_text(
        json.dumps({"groups": groups}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "external_schema_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
