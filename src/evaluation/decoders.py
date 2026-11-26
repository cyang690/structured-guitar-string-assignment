"""Shared decoder settings and prediction records."""

import json
from pathlib import Path

from baselines.legal_strings import OPEN_PITCH

ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_ONLY_WEIGHTS = {
    "w_move": 0.0, "w_jump": 0.0, "w_span": 0.0, "w_high": 0.0,
    "w_open": 0.0, "w_string": 0.0, "allowed_span": 4, "jump_thresh": 5.0,
}


def load_fold_configs():
    records = json.loads((ROOT / "configs/guitarset_decoders.json").read_text())["folds"]
    return (
        {row["fold"]: row["dp_weights"] for row in records},
        {row["fold"]: {key: row[key] for key in ("alpha", "tau")} for row in records},
    )


def prediction_rows(events, strings):
    return [
        {"event_idx": index, "chord_group": event["chord_group"], "pitch": event["pitch"],
         "true_string": event["string"], "pred_string": int(string),
         "pred_fret": int(event["pitch"] - OPEN_PITCH[string])}
        for index, (event, string) in enumerate(zip(events, strings, strict=True))
    ]
