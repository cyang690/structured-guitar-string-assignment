"""S6-C: 对 5 条 track 生成匹配审计, 供人工检查匹配对.

选择规则 (预注册, 不依据标签效果):
  - 两条 S6-A smoke track (solo/comp 各一, 已通过人工试听);
  - 三条按 track_id 字典序在各 player 起首取一条, 覆盖不同 player 与 mode,
    不检查匹配质量后再选.

对每条 track:
  - 从 data/processed/events_all.jsonl 取该 track 的 truth 事件;
  - 从 outputs/stage6/gaps_events/{cond}/{track_id}.json 取 GAPS 事件;
  - 用 src/evaluation/note_matching.match_notes 跑 50 ms 主协议匹配;
  - 输出每条匹配对的 pitch/onset/onset_error 与两侧 event_id, 以及
    未匹配 truth/pred 的 onset/pitch, 供人工核对.

不使用 test truth 调 threshold; 不删除空预测.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation.note_matching import match_notes  # noqa: E402

TRUTH_PATH = PROJECT_ROOT / "data/processed/events_all.jsonl"
GAPS_DIR = PROJECT_ROOT / "outputs/stage6/gaps_events"
OUT_PATH = PROJECT_ROOT / "outputs/stage6/matching_audit.json"

# 预注册选择规则: 两条 smoke + 三条按 player 字典序起首.
AUDIT_TRACKS = [
    "00_BN1-129-Eb_solo",
    "00_BN1-129-Eb_comp",
    "01_BN1-129-Eb_solo",
    "03_Jazz1-130-D_comp",
    "05_Funk3-112-C#_solo",
]


def load_truth_by_track(track_id: str) -> list[dict]:
    out = []
    with open(TRUTH_PATH, encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            if ev["track_id"] == track_id:
                out.append(ev)
    return out


def load_gaps_events(track_id: str) -> list[dict]:
    cond = "solo" if track_id.endswith("_solo") else "comp"
    path = GAPS_DIR / cond / f"{track_id}.json"
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return doc["events"]


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "stage": "S6-C",
        "onset_tolerance_sec": 0.05,
        "selection_rule": (
            "two S6-A smoke tracks (solo+comp) plus three first-by-"
            "track_id tracks covering distinct players and modes; "
            "no label- or quality-based selection"
        ),
        "tracks": [],
    }
    for tid in AUDIT_TRACKS:
        truth = load_truth_by_track(tid)
        gaps = load_gaps_events(tid)
        result = match_notes(truth, gaps, track_id=tid, onset_tolerance=0.05)
        audit["tracks"].append({
            "track_id": tid,
            "truth_count": result.truth_count,
            "pred_count": result.pred_count,
            "matched_count": result.n_matched,
            "matched": [
                {
                    "pitch": m.pitch,
                    "truth_onset": round(m.truth_onset, 4),
                    "pred_onset": round(m.pred_onset, 4),
                    "onset_error_ms": round(m.onset_error * 1000, 2),
                    "truth_event_id": m.truth_event_id,
                    "pred_event_id": m.pred_event_id,
                }
                for m in result.matched
            ],
            "unmatched_truth": [
                {"pitch": truth[i]["pitch"],
                 "onset": round(truth[i]["onset"], 4)}
                for i in result.unmatched_truth
            ],
            "unmatched_pred": [
                {"pitch": gaps[i]["pitch"],
                 "onset_sec": round(gaps[i]["onset_sec"], 4)}
                for i in result.unmatched_pred
            ],
        })
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    # 摘要打印.
    print(f"wrote {OUT_PATH}")
    for t in audit["tracks"]:
        print(f"  {t['track_id']}: truth={t['truth_count']} "
              f"pred={t['pred_count']} matched={t['matched_count']} "
              f"unmatched_t={len(t['unmatched_truth'])} "
              f"unmatched_p={len(t['unmatched_pred'])}")


if __name__ == "__main__":
    main()
