"""Exploratory paired solo/comp interaction for Stage 6.5-I."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLO = ROOT / "outputs/stage6_5/condition_per_track.csv"
COMP = ROOT / "outputs/stage6_5_i/condition_per_track.csv"
OUT = ROOT / "outputs/stage6_5_i/solo_comp_interaction.json"
CONDITIONS = ("O_full", "O_detected", "G_base", "G_no_extra",
              "G_restore_features", "G_restore_duration",
              "G_restore_beat_phase", "G_restore_onset")


def lead_sheet(track_id: str) -> str:
    stem = track_id.rsplit("_", 1)[0]
    return stem[3:] if len(stem) > 3 and stem[2] == "_" else stem


def load_gain(path: Path) -> dict[str, dict[str, float]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    values: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        values[(row["track_id"], row["condition"])][row["method"]] = float(
            row["string_accuracy"])
    result: dict[str, dict[str, float]] = defaultdict(dict)
    for (track, condition), methods in values.items():
        result[condition][track] = (methods["soft_dp_prior"] -
                                    methods["transformer"])
    return result


def main() -> None:
    solo, comp = load_gain(SOLO), load_gain(COMP)
    rng = np.random.default_rng(0)
    results = {}
    for condition in CONDITIONS:
        s_group: dict[str, list[float]] = defaultdict(list)
        c_group: dict[str, list[float]] = defaultdict(list)
        for track, value in solo[condition].items():
            s_group[lead_sheet(track)].append(value)
        for track, value in comp[condition].items():
            c_group[lead_sheet(track)].append(value)
        keys = sorted(set(s_group) & set(c_group))
        assert len(keys) == 30, (condition, len(keys))
        s = np.array([np.mean(s_group[k]) for k in keys])
        c = np.array([np.mean(c_group[k]) for k in keys])
        interaction = c - s
        indices = rng.integers(len(keys), size=(10_000, len(keys)))
        boot = interaction[indices].mean(axis=1)
        results[condition] = {
            "solo_soft_minus_transformer": float(s.mean()),
            "comp_soft_minus_transformer": float(c.mean()),
            "comp_minus_solo_interaction": float(interaction.mean()),
            "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "n_paired_lead_sheets": len(keys),
        }
    doc = {
        "scope": "exploratory; Stage 6 and Stage 6.5 results were seen before protocol",
        "metric": "track-balanced matched-note string accuracy; three-seed track means",
        "pairing": "mode means within each of 30 lead sheets",
        "bootstrap": "10000 paired lead-sheet resamples, seed 0",
        "conditions": results,
    }
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
