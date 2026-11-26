"""Freeze model-blind GOAT annotation samples for later manual alignment review."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/stage8/goat"


def main() -> None:
    grouping = json.loads((BASE / "grouping_draft.json").read_text(encoding="utf-8"))
    selected = {row["selected_item"] for row in grouping["calibration_selection"]}
    events = []
    for line in (BASE / "events_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["item"] in selected and event["core_eligible"]:
            events.append(event)
    by_track_group = defaultdict(list)
    for event in events:
        by_track_group[(event["item"], event["chord_group"])].append(event)
    mono_pool, poly_pool, sustain_pool = defaultdict(list), defaultdict(list), defaultdict(list)
    for key in sorted(by_track_group):
        group = sorted(by_track_group[key], key=lambda e: (e["onset"], e["pitch"], e["string"]))
        target = mono_pool if len(group) == 1 else poly_pool
        target[key[0]].append({"item": key[0], "chord_group": key[1], "events": group})
    by_item = defaultdict(list)
    for event in events: by_item[event["item"]].append(event)
    for item in sorted(by_item):
        ordered = sorted(by_item[item], key=lambda e: (e["onset"], e["event_idx"]))
        for event in ordered:
            later = next((e for e in ordered if e["chord_group"] > event["chord_group"]), None)
            if later and event["onset"] + event["duration"] > later["onset"] + 0.03:
                sustain_pool[item].append({"item": item, "event": event,
                                           "next_group_onset": later["onset"],
                                           "next_chord_group": later["chord_group"]})

    def balanced(pool, limit):
        result = []
        for offset in range(max((len(v) for v in pool.values()), default=0)):
            for item in sorted(selected):
                if offset < len(pool[item]): result.append(pool[item][offset])
                if len(result) == limit: return result
        return result

    mono, poly, sustained = balanced(mono_pool, 30), balanced(poly_pool, 20), balanced(sustain_pool, 10)
    payload = {
        "status": "FROZEN_SAMPLE_PENDING_HUMAN_AUDIO_ALIGNMENT_REVIEW",
        "selection_uses_model_predictions": False,
        "calibration_items": sorted(selected),
        "requested": {"single_note": 30, "polyphonic_group": 20, "cross_group_sustain": 10},
        "available_in_sample": {"single_note": len(mono), "polyphonic_group": len(poly),
                                "cross_group_sustain": len(sustained)},
        "single_note": mono, "polyphonic_group": poly, "cross_group_sustain": sustained,
        "review_fields": ["audio_onset_ok", "audio_duration_ok", "pitch_ok", "string_fret_ok", "reviewer_note"],
    }
    (BASE / "calibration_sample.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in {"single_note", "polyphonic_group", "cross_group_sustain"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
