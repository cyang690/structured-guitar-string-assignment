"""Build Guitar-TECHS features without model inference or test-set access."""
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s8b_external_data_audit import parse_midi, pair_notes, tick_converter
from features.event_features import featurize_events
from features.sequence import compute_gaps
from baselines.chord_dp import enumerate_states

BASE = ROOT / "data/processed/stage8"
RAW = ROOT / "data/raw/stage8/guitar_techs/extracted/P3_music/midi"
PITCH = [40, 45, 50, 55, 59, 64]
NAME = {"E": 0, "A": 1, "D": 2, "G": 3, "B": 4, "e": 5}


def main():
    rows = [json.loads(line) for line in (BASE / "guitar_techs_events_high_to_low_v2.jsonl").read_text(encoding="utf-8").splitlines()]
    by_track = defaultdict(list)
    for e in rows:
        by_track[e["track_id"]].append(e)
    adapted, report = [], []
    for tid, events in sorted(by_track.items()):
        division, tracks = parse_midi(RAW / f"midi_{tid}.mid")
        tempos = [item for _, changes, _ in tracks for item in changes]
        to_seconds = tick_converter(division, tempos)
        phases = defaultdict(deque)
        for name, _, notes in tracks:
            if name not in NAME:
                continue
            string = 5 - NAME[name]
            for start, _, pitch in pair_notes(notes):
                key = (round(to_seconds(start), 7), pitch, string)
                phases[key].append((start % division) / division)
        current_group, group_start = -1, None
        for event in events:
            key = (round(event["onset"], 7), event["pitch"], event["string"])
            if not phases[key]:
                raise ValueError(f"MIDI phase mapping missing {tid} {key}")
            e = dict(event)
            e["beat_phase"] = phases[key].popleft()
            # The external MIDI pickup contains rapid re-articulations. Use
            # 25 ms, based on onsets alone, to avoid merging successive notes.
            if group_start is None or e["onset"] - group_start > .025000001:
                current_group += 1
                group_start = e["onset"]
            e["chord_group"] = current_group
            adapted.append(e)
        if any(phases.values()):
            raise ValueError(f"MIDI phase mapping leftovers {tid}")
        selected = [e for e in adapted if e["track_id"] == tid]
        sizes = defaultdict(int)
        for e in selected:
            sizes[e["chord_group"]] += 1
        for e in selected:
            e["chord_size"] = sizes[e["chord_group"]]
        core = [dict(e) for e in selected if e["core_eligible"]]
        core_sizes = defaultdict(int)
        for e in core:
            core_sizes[e["chord_group"]] += 1
        for e in core:
            e["chord_size"] = core_sizes[e["chord_group"]]
        feature = featurize_events(core)
        gaps = compute_gaps(core)
        if len(feature["pitch_index"]) != len(core) or not len(gaps) == len(core):
            raise ValueError(f"Feature length mismatch {tid}")
        if not all(math.isfinite(float(v)) for row in feature["continuous"] for v in row):
            raise ValueError(f"Nonfinite feature {tid}")
        if not all(PITCH[5 - e["string"]] + e["fret"] == e["pitch"] for e in core):
            raise ValueError(f"Fretboard mismatch {tid}")
        report.append({"track_id": tid, "events": len(selected), "core_events": len(core),
                       "groups": len(sizes), "max_chord_size": max(sizes.values()),
                       "feature_rows": len(feature["pitch_index"])})
    target = BASE / "guitar_techs_events_feature_ready_v3.jsonl"
    target.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in adapted), encoding="utf-8")
    core_target = BASE / "guitar_techs_events_core_d_v3.jsonl"
    core_rows = [dict(e) for e in adapted if e["core_eligible"]]
    counts = defaultdict(int)
    for e in core_rows:
        counts[(e["track_id"], e["chord_group"])] += 1
    for e in core_rows:
        e["chord_size"] = counts[(e["track_id"], e["chord_group"])]
    group_pitches = defaultdict(list)
    for e in core_rows:
        group_pitches[(e["track_id"], e["chord_group"])].append(e["pitch"])
    no_state = [key for key, pitches in group_pitches.items() if not enumerate_states(pitches)]
    if no_state:
        raise ValueError(f"DP cannot enumerate {len(no_state)} chord groups: {no_state[:6]}")
    core_target.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in core_rows), encoding="utf-8")
    result = {"status": "FEATURE_ADAPTER_PASS_ONLY", "events": len(adapted),
              "core_events": sum(e["core_eligible"] for e in adapted), "tracks": report,
              "core_d_events": core_target.relative_to(ROOT).as_posix(),
              "dp_groups_without_state": len(no_state),
              "caution": "Does not certify acoustic onset alignment or exclude unlabelled techniques."}
    (ROOT / "outputs/stage8/guitar_techs_feature_adapter_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "tracks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
