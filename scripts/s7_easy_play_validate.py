"""Validate and log the deployment-only Easy Play route on frozen demo inputs."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.legal_strings import legal_strings  # noqa: E402
from web.app import CASE_MAP, load_case  # noqa: E402
from web.easy_play import EASY_PLAY_VERSION, EASY_PLAY_WEIGHTS, predict_easy_play  # noqa: E402


def metrics(events, predictions):
    by_group = {}
    for event, pred in zip(events, predictions):
        by_group.setdefault(event["chord_group"], []).append(pred)
    conflicts = sum(len(rows) - len({p["pred_string"] for p in rows})
                    for rows in by_group.values())
    spans = []
    positions = []
    for rows in by_group.values():
        frets = [p["pred_fret"] for p in rows if p["pred_fret"] >= 0]
        if frets:
            spans.append(max(frets) - min(frets))
            positions.append(statistics.median(frets))
    shifts = [abs(b - a) for a, b in zip(positions, positions[1:])]
    return {
        "mean_fret": statistics.mean(p["pred_fret"] for p in predictions
                                     if p["pred_fret"] >= 0),
        "mean_group_span": statistics.mean(spans) if spans else 0.0,
        "mean_hand_shift": statistics.mean(shifts) if shifts else 0.0,
        "string_conflicts": conflicts,
    }


records = []
checks = {}
for slug in CASE_MAP:
    _, payload = load_case(slug)
    events = payload["events"]
    soft = payload["predictions"]["soft_dp_prior"]
    easy = payload["predictions"]["easy_play"]
    again, metadata = predict_easy_play(events, soft)
    legal = all((p["pred_string"], p["pred_fret"]) in legal_strings(e["pitch"])
                for e, p in zip(events, easy))
    checks[f"{slug}_deterministic"] = easy == again
    checks[f"{slug}_all_legal"] = legal
    checks[f"{slug}_all_events_covered"] = len(easy) == len(events)
    records.append({"slug": slug, "events": len(events),
                    "changed_from_soft": sum(a["pred_string"] != b["pred_string"]
                                             for a, b in zip(soft, easy)),
                    "soft": metrics(events, soft), "easy_play": metrics(events, easy),
                    "metadata": metadata})

report = {
    "stage": "S7-Easy-Play", "status": "PASS" if all(checks.values()) else "FAIL",
    "role": "deployment ergonomic post-processor; no held-out score claimed",
    "version": EASY_PLAY_VERSION, "weights": EASY_PLAY_WEIGHTS,
    "selection": "fixed product profile; not selected on test labels",
    "checks": checks, "cases": records,
}
out = ROOT / "outputs/stage7/easy_play_validation.json"
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
raise SystemExit(0 if report["status"] == "PASS" else 1)
