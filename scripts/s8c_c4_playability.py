"""Duration-aware playability proxy audit, with evaluation-only and DP regrouping."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.chord_dp import predict_track
from baselines.data_io import load_tracks
from evaluation.stage55_stats import paired_cluster_bootstrap

OUT = ROOT / "outputs/stage8/experiments/playability_audit"
THRESHOLDS = (0.02, 0.03, 0.05)


def groups(events, threshold):
    result = []
    anchor = None
    group = -1
    for event in events:
        onset = float(event["onset"])
        if anchor is None or onset - anchor > threshold:
            group += 1
            anchor = onset
        result.append(group)
    return result


def metrics(events, strings, grouping):
    if len(events) != len(strings) or len(events) != len(grouping):
        raise RuntimeError("Event alignment failed")
    by_group = defaultdict(list)
    for i, group in enumerate(grouping):
        by_group[group].append(i)
    poly_groups = [ids for ids in by_group.values() if len(ids) >= 2]
    group_conflicts = sum(len({strings[i] for i in ids}) < len(ids)
                          for ids in poly_groups)
    frets = [int(event["pitch"]) - (64, 59, 55, 50, 45, 40)[int(string)]
             for event, string in zip(events, strings)]
    spans = [max(frets[i] for i in ids) - min(frets[i] for i in ids)
             for ids in poly_groups]
    hand_positions = [float(np.median([frets[i] for i in ids]))
                      for ids in by_group.values()]
    hand_shifts = [abs(b - a) for a, b in zip(hand_positions, hand_positions[1:])]
    # Any simultaneous occupancy of one string; retriggers are tracked separately.
    overlap_pairs = 0
    retriggers = 0
    sustain_conflicts = 0
    large_jumps = 0
    same_pitch_switch = 0
    last_pos = None
    last_pitch = None
    last_string = None
    active = [[] for _ in range(6)]
    for event, string in zip(events, strings):
        onset = float(event["onset"])
        end = onset + max(0.0, float(event["duration"]))
        string = int(string)
        for prior_onset, prior_end in active[string]:
            if prior_end > onset + 1e-9:
                overlap_pairs += 1
                if onset - prior_onset <= 0.05:
                    retriggers += 1
                else:
                    sustain_conflicts += 1
        active[string] = [(a, b) for a, b in active[string] if b > onset + 1e-9]
        active[string].append((onset, end))
        fret = int(event["pitch"]) - (64, 59, 55, 50, 45, 40)[string]
        if last_pos is not None and abs(fret - last_pos) > 5 and onset - last_onset < 0.15:
            large_jumps += 1
        if last_pitch == event["pitch"] and string != last_string:
            same_pitch_switch += 1
        last_pos, last_pitch, last_string, last_onset = fret, event["pitch"], string, onset
    return {"group_conflict_rate": group_conflicts / len(poly_groups) if poly_groups else None,
            "span_violation_rate": sum(span > 4 for span in spans) / len(spans) if spans else None,
            "mean_hand_shift": float(np.mean(hand_shifts)) if hand_shifts else 0.0,
            "large_hand_shift_rate": sum(shift > 5 for shift in hand_shifts) / max(1, len(hand_shifts)),
            "overlap_pairs_per_event": overlap_pairs / max(1, len(events)),
            "retriggers_per_event": retriggers / max(1, len(events)),
            "sustain_conflicts_per_event": sustain_conflicts / max(1, len(events)),
            "fast_large_jumps_per_event": large_jumps / max(1, len(events)),
            "same_pitch_switch_per_event": same_pitch_switch / max(1, len(events))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    tracks = load_tracks()
    pred_path = ROOT / "outputs/stage5_5/song_soft_pred.json"
    pred = json.loads(pred_path.read_text(encoding="utf-8"))["methods"]
    weights_doc = json.loads((ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json").read_text(encoding="utf-8"))
    weights = {row["fold"]: row["best_weights"] for row in weights_doc["folds"]}
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    fold_of = {tid: fold["fold"] for fold in split["folds"] for tid in fold["test_tracks"]}
    tids = sorted(pred["soft"])
    if args.limit:
        tids = tids[:args.limit]
    if set(tids) - set(fold_of):
        raise RuntimeError("Prediction track not in song split")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    historical_group_mismatch_events = 0
    for n, tid in enumerate(tids, 1):
        events = tracks[tid]
        historical_group_mismatch_events += sum(
            a != event["chord_group"] for a, event in zip(groups(events, .03), events))
        for method in ("transformer", "soft"):
            records = pred[method][tid]
            if len(records) != len(events) or any(record["event_idx"] != i for i, record in enumerate(records)):
                raise RuntimeError(f"Misaligned prediction: {tid} {method}")
            strings = [record["pred_string"] for record in records]
            rows.append({"track_id": tid, "method": method, "arm": "historical_30ms",
                         "threshold_ms": 30, "events": len(events),
                         "metrics": metrics(events, strings, [event["chord_group"] for event in events])})
            for threshold in THRESHOLDS:
                rows.append({"track_id": tid, "method": method, "arm": "evaluation_only",
                             "threshold_ms": int(threshold * 1000), "events": len(events),
                             "metrics": metrics(events, strings, groups(events, threshold))})
        for threshold in THRESHOLDS:
            grouping = groups(events, threshold)
            grouped = [{**event, "chord_group": grouping[i],
                        "chord_size": grouping.count(grouping[i])}
                       for i, event in enumerate(events)]
            try:
                result = predict_track(grouped, weights[fold_of[tid]])
                strings = [record["pred_string"] for record in result]
                rows.append({"track_id": tid, "method": "dp", "arm": "full_regroup_dp",
                             "threshold_ms": int(threshold * 1000), "events": len(events),
                             "status": "scored", "metrics": metrics(events, strings, grouping)})
            except (ValueError, IndexError) as exc:
                rows.append({"track_id": tid, "method": "dp", "arm": "full_regroup_dp",
                             "threshold_ms": int(threshold * 1000), "events": len(events),
                             "status": "unscorable", "reason": str(exc)})
        if n % 60 == 0:
            print(f"audited {n}/{len(tids)} tracks", flush=True)
    out = {"stage": "S8-C4", "status": "EXPLORATORY_GUITARSET_ONLY",
           "seed_scope": "frozen seed-0 predictions", "tracks": len(tids),
           "historical_vs_recomputed_30ms_group_mismatch_events": historical_group_mismatch_events,
           "definitions": {"grouping": "onset within threshold of first onset of group",
                           "overlap": "same string occupied until annotated note end",
                           "retriggers": "overlap with onset gap <=50ms; separately counted",
                           "fast_jump": "adjacent event fret change >5 within 150ms (crude proxy)",
                           "same_pitch_switch": "adjacent same-pitch events on different strings",
                           "excluded_techniques": "not annotated in GuitarSet; cannot score"},
           "rows": rows}
    (OUT / "c4_track_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.limit:
        summary = {}
        for arm, method in (("historical_30ms", "transformer"), ("historical_30ms", "soft"),
                            ("evaluation_only", "transformer"), ("evaluation_only", "soft"),
                            ("full_regroup_dp", "dp")):
            for threshold in ((30,) if arm == "historical_30ms" else (20, 30, 50)):
                selected = [r for r in rows if r["arm"] == arm and r["method"] == method
                            and r["threshold_ms"] == threshold and "metrics" in r]
                key = f"{arm}_{method}_{threshold}ms"
                summary[key] = {"scored_tracks": len(selected),
                                "unscorable_tracks": len(tids) - len(selected),
                                "track_macro": {m: float(np.mean([r["metrics"][m] for r in selected
                                                            if r["metrics"][m] is not None]))
                                                for m in selected[0]["metrics"]} if selected else {}}
        (OUT / "c4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tracks": len(tids), "rows": len(rows), "output": str(OUT)}), flush=True)


if __name__ == "__main__":
    main()
