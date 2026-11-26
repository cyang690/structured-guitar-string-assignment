"""Evaluate the frozen S8-E 2x2 on development or scoped external validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.chord_dp import DEFAULT_WEIGHTS
from baselines.data_io import load_tracks
from baselines.dp_marginal import min_marginal_costs
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from models.adaptive_prior import centered_costs, gate_features
from models.transformer import TransformerClassifier
from scripts.s8a_scientific_audit import pred_rows
from scripts.s8c_c4_playability import metrics as play_metrics
from scripts.s8d_evaluate_validation import candidate_lambda

BASE = ROOT / "outputs/stage8/experiments/symbolic_pretraining/long_v1"
CONFIG = ROOT / "configs/stage8/s8e_decoder_v1.json"
TECHS = ROOT / "data/processed/stage8/guitar_techs_events_core_d_v3.jsonl"


def external_tracks():
    registry = json.loads((ROOT / "configs/stage8/data_registry_v3.json").read_text(encoding="utf-8"))
    entry = next(row for row in registry["datasets"] if row["id"] == "guitar_techs")
    if not entry["predictions_allowed"] or "S8_D_oracle_MIDI_note_to_string_validation" not in entry["allowed_prediction_scopes"]:
        raise RuntimeError("Guitar-TECHS symbolic validation is not authorized")
    if entry["core_d_events"] != TECHS.relative_to(ROOT).as_posix():
        raise RuntimeError("Guitar-TECHS population changed")
    tracks = defaultdict(list)
    for line in TECHS.open(encoding="utf-8"):
        event = json.loads(line)
        tracks[event["track_id"]].append(event)
    if len(tracks) != 12 or sum(map(len, tracks.values())) != 1941:
        raise RuntimeError("Guitar-TECHS event count changed")
    return tracks


def run(fold, seed, partition):
    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    trained = json.loads((BASE / f"fold{fold}_seed{seed}.json").read_text(encoding="utf-8"))
    selected = json.loads((ROOT / "configs/stage8/adaptive_selection_dev.json").read_text(encoding="utf-8"))
    if selected["candidate_only_choice"] != "adaptive_structure_cap0.5" or selected["goat_used"]:
        raise RuntimeError("Frozen S8-D gate selection changed")
    fixed_rows = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))["folds"]
    fixed = next(row for row in fixed_rows if row["fold"] == fold)
    weight_rows = json.loads((ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json").read_text(encoding="utf-8"))["folds"]
    weights = next(row["best_weights"] for row in weight_rows if row["fold"] == fold)
    if partition == "development":
        split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))["folds"][fold]
        all_tracks = load_tracks()
        tracks = {tid: all_tracks[tid] for tid in sorted(split["val_tracks"])}
    else:
        tracks = external_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate = ROOT / f"checkpoints/stage8/adaptive_gates/fold{fold}_seed{seed}_adaptive_structure_cap0.5.pt"
    rows = []
    for source_arm, pair in (("guitarset_steps_control", ("E0", "E1")),
                             ("animetab_pretrain", ("E2", "E3"))):
        arm_doc = trained["arms"][source_arm]
        checkpoint = ROOT / arm_doc["checkpoint"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != arm_doc["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed: {checkpoint}")
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state["protocol_sha256"] != trained["protocol_sha256"]:
            raise RuntimeError("Training protocol hash mismatch")
        model = TransformerClassifier().to(device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        with torch.no_grad():
            for tid, events in sorted(tracks.items()):
                neural = neural_log_prob_track(model, events, device)
                c_fixed, legal_fixed, _ = min_marginal_costs(events, weights)
                c_default, legal_default, _ = min_marginal_costs(events, DEFAULT_WEIGHTS)
                q = gate_features(events, neural, c_default, legal_default)
                strength = candidate_lambda(gate, q, device)
                strings = {
                    pair[0]: np.where(legal_fixed, neural - fixed["alpha"] / fixed["tau"] * centered_costs(c_fixed, legal_fixed), -np.inf).argmax(1),
                    pair[1]: np.where(legal_default, neural - strength[:, None] * centered_costs(c_default, legal_default), -np.inf).argmax(1),
                }
                for cell, predicted in strings.items():
                    m = track_metrics_v2(pred_rows(events, predicted))
                    p = play_metrics(events, predicted, [e["chord_group"] for e in events])
                    rows.append({"track_id": tid, "cell": cell, "events": len(events),
                                 "string_accuracy": m["string_accuracy"],
                                 "track_macro_f1": m["supported_class_track_macro_f1"],
                                 "group_conflict_rate": p["group_conflict_rate"]})
    out = BASE / "decoder" / partition
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"fold{fold}_seed{seed}.json"
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite decoder result: {target}")
    target.write_text(json.dumps({"status": "FROZEN_2X2", "partition": partition,
        "fold": fold, "seed": seed, "protocol_sha256": config_hash,
        "training_protocol_sha256": trained["protocol_sha256"],
        "guitar_techs_sha256": hashlib.sha256(TECHS.read_bytes()).hexdigest() if partition == "external_validation" else None,
        "test_loaded": False, "goat_predictions_accessed": False, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(target.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", choices=("development", "external_validation"), required=True)
    ap.add_argument("--fold", type=int, choices=range(5), required=True)
    ap.add_argument("--seed", type=int, choices=range(3), required=True)
    args = ap.parse_args()
    run(args.fold, args.seed, args.partition)
