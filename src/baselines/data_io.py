"""Read symbolic note events grouped by recording."""

import json
from collections import defaultdict
from pathlib import Path

EVENTS_PATH = Path(__file__).resolve().parents[2] / "data/processed/events.jsonl"

def load_tracks() -> dict[str, list[dict]]:
    """读 ，返回 {track_id: [按 onset 排序的事件]}。"""
    tracks = defaultdict(list)
    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            tracks[ev["track_id"]].append(ev)
    for tid in tracks:
        tracks[tid].sort(key=lambda x: x["onset"])
    return dict(tracks)
