"""共用数据加载: 读 events_all.jsonl 和 split manifest，按 track 组织事件。"""
from __future__ import annotations

import json
import os
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
SPLITS_PLAYER_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "splits_player.json")
OUTPUT_STAGE3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")


def load_tracks() -> dict[str, list[dict]]:
    """读 events_all.jsonl，返回 {track_id: [按 onset 排序的事件]}。"""
    tracks = defaultdict(list)
    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            tracks[ev["track_id"]].append(ev)
    for tid in tracks:
        tracks[tid].sort(key=lambda x: x["onset"])
    return dict(tracks)


def load_player_split(fold: int) -> dict:
    """返回某一 fold 的 {train:[...], val:[...], test:[...]} track_id 列表。"""
    with open(SPLITS_PLAYER_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    fold_data = manifest["folds"][fold]
    return {
        "fold": fold,
        "test_player": fold_data["test_player"],
        "val_player": fold_data["val_player"],
        "train": fold_data["train_tracks"],
        "val": fold_data["val_tracks"],
        "test": fold_data["test_tracks"],
    }


def save_predictions(preds_by_track: dict, filename: str, method: str):
    """把 {track_id: [prediction,...]} 写到 outputs/stage3/。"""
    os.makedirs(OUTPUT_STAGE3, exist_ok=True)
    out = {
        tid: {"method": method, "predictions": preds}
        for tid, preds in preds_by_track.items()
    }
    path = os.path.join(OUTPUT_STAGE3, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return path
