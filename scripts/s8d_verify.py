"""Verify S8-D cross-fitting, fixed candidate budget and no locked-test access."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/stage8/experiments/adaptive_fusion"
GATES = ROOT / "checkpoints/stage8/adaptive_gates"


def read(path):
    if not path.exists():
        raise RuntimeError(f"Missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    split = read(ROOT / "data/processed/splits_song_v2.json")
    for fold in split["folds"]:
        k = fold["fold"]
        outer_train = set(fold["train_tracks"])
        outer_val = set(fold["val_tracks"])
        outer_test = set(fold["test_tracks"])
        for seed in range(3):
            held_total = set()
            for inner in range(3):
                name = f"fold{k}_seed{seed}_inner{inner}"
                graph = read(BASE / "oof" / f"{name}.json")
                data_path = BASE / "oof" / f"{name}.npz"
                if not data_path.exists():
                    raise RuntimeError(f"Missing {data_path}")
                training = set(graph["train_tracks"])
                validation = set(graph["val_tracks"])
                held = set(graph["held_tracks"])
                if (training & validation or training & held or validation & held or
                    held & (outer_val | outer_test) or training | validation | held != outer_train):
                    raise RuntimeError(f"OOF split leakage: {name}")
                if held_total & held:
                    raise RuntimeError(f"OOF duplicate held track: {name}")
                held_total |= held
                with np.load(data_path, allow_pickle=True) as data:
                    if set(data["track_ids"].tolist()) != held or len(data["labels"]) != graph["held_events"]:
                        raise RuntimeError(f"OOF data mismatch: {name}")
            if held_total != outer_train:
                raise RuntimeError(f"OOF coverage incomplete fold={k} seed={seed}")
            for cap in (.5, 1.0, 2.0):
                for method in ("adaptive_full", "adaptive_structure", "global_lambda"):
                    name = f"fold{k}_seed{seed}_{method}_cap{cap:g}"
                    card = read(BASE / "gates" / f"{name}.json")
                    if card["normalization_source"] != "outer training-zone OOF only" or not (GATES / f"{name}.pt").exists():
                        raise RuntimeError(f"Bad gate card/checkpoint: {name}")
            val = read(BASE / "validation" / f"fold{k}_seed{seed}_candidate_scores.json")
            if {r["track_id"] for r in val["per_track"]} != outer_val:
                raise RuntimeError("Validation track mismatch")
    choice = read(ROOT / "configs/stage8/adaptive_selection_dev.json")
    if choice["goat_used"] or choice["status"] != "GUITARSET_DEVELOPMENT_CHOICE_ONLY":
        raise RuntimeError("Invalid choice status")
    for fold in split["folds"]:
        for seed in range(3):
            doc = read(BASE / "historical_test" / f"fold{fold['fold']}_seed{seed}.json")
            if doc["selected_method"] != choice["selected_method"] or doc["goat_used"]:
                raise RuntimeError("Selected method changed after test")
            if {r["track_id"] for r in doc["per_track"]} != set(fold["test_tracks"]):
                raise RuntimeError("Historical test track mismatch")
    read(BASE / "d_historical_test_summary.json")
    registry = read(ROOT / "configs/stage8/data_registry_v3.json")
    techs = next(row for row in registry["datasets"] if row["id"] == "guitar_techs")
    goat = next(row for row in registry["datasets"] if row["id"] == "goat")
    if goat["predictions_allowed"] or not techs["predictions_allowed"] or \
       techs["allowed_prediction_scopes"] != ["S8_D_oracle_MIDI_note_to_string_validation"]:
        raise RuntimeError("External scope/GOAT lock mismatch")
    external = read(BASE / "guitar_techs_validation" / "summary.json")
    if external["status"] != "EXTERNAL_SYMBOLIC_VALIDATION_COMPLETE" or external["goat_used"]:
        raise RuntimeError("External validation incomplete")
    for fold in range(5):
        for seed in range(3):
            doc = read(BASE / "guitar_techs_validation" / f"fold{fold}_seed{seed}.json")
            if doc["goat_used"] or doc["audio_e2e_evaluated"] or len(doc["per_track"]) != 12:
                raise RuntimeError("External scope violation")
    print(json.dumps({"status": "PASS_D_WITH_SCOPED_EXTERNAL_VALIDATION", "oof_backbones": 45,
                      "gate_candidates": 135, "historical_test_jobs": 15,
                      "external_validation_jobs": 15, "goat_used": False}))


if __name__ == "__main__":
    main()
