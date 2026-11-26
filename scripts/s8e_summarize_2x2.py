"""Summarize the frozen S8-E decoder factorial without test access."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/stage8/s8e_decoder_v1.json"
BASE = ROOT / "outputs/stage8/experiments/symbolic_pretraining/long_v1/decoder"
CELLS = ("E0", "E1", "E2", "E3")


def defined_mean(values):
    kept = [value for value in values if value is not None]
    return mean(kept) if kept else None


def main(partition):
    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    by_track = defaultdict(lambda: defaultdict(list))
    per_run = []
    missing = []
    for fold in range(5):
        for seed in range(3):
            path = BASE / partition / f"fold{fold}_seed{seed}.json"
            if not path.exists():
                missing.append(path.name)
                continue
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc["protocol_sha256"] != config_hash or doc["test_loaded"] or doc["goat_predictions_accessed"]:
                raise RuntimeError(f"Protocol or test isolation failure: {path}")
            for row in doc["rows"]:
                by_track[row["track_id"]][row["cell"]].append(row)
            per_run.append({"fold": fold, "seed": seed, "metrics": {
                cell: {metric: defined_mean(r[metric] for r in doc["rows"] if r["cell"] == cell)
                       for metric in ("string_accuracy", "track_macro_f1", "group_conflict_rate")}
                for cell in CELLS}})
    if missing:
        result = {"status": "INCOMPLETE", "missing": missing, "runs": 15 - len(missing)}
    else:
        tracks = []
        for track_id, cells in sorted(by_track.items()):
            if set(cells) != set(CELLS):
                raise RuntimeError(f"Missing cell for {track_id}")
            tracks.append({"track_id": track_id, "metrics": {
                cell: {metric: defined_mean(r[metric] for r in cells[cell])
                       for metric in ("string_accuracy", "track_macro_f1", "group_conflict_rate")}
                for cell in CELLS}})
        aggregation = per_run if partition == "development" else tracks
        means = {cell: {metric: defined_mean(row["metrics"][cell][metric] for row in aggregation)
                        for metric in ("string_accuracy", "track_macro_f1", "group_conflict_rate")}
                 for cell in CELLS}
        result = {"status": "COMPLETE_DEVELOPMENT_ONLY" if partition == "development" else "COMPLETE_SCOPED_EXTERNAL_VALIDATION",
                  "partition": partition, "protocol_sha256": config_hash,
                  "runs": 15, "tracks": len(tracks),
                  "aggregation": "mean of 15 fold/seed track means" if partition == "development" else "mean of 12 source-track means after averaging 15 models",
                  "cell_means": means,
                  "contrasts_string_accuracy": {
                      "pretraining_fixed_E2_minus_E0": means["E2"]["string_accuracy"] - means["E0"]["string_accuracy"],
                      "pretraining_adaptive_E3_minus_E1": means["E3"]["string_accuracy"] - means["E1"]["string_accuracy"],
                      "adaptive_control_E1_minus_E0": means["E1"]["string_accuracy"] - means["E0"]["string_accuracy"],
                      "adaptive_pretrained_E3_minus_E2": means["E3"]["string_accuracy"] - means["E2"]["string_accuracy"]},
                  "per_run": per_run, "per_track": tracks, "test_loaded": False, "goat_predictions_accessed": False}
    out = BASE / partition / "summary.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_track", "per_run")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", choices=("development", "external_validation"), required=True)
    main(ap.parse_args().partition)
