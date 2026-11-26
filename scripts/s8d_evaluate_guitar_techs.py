"""Scoped external validation: oracle per-string MIDI notes -> string only.

Never evaluates audio onset detection and never opens GOAT/EGSet12.
"""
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
from scripts.s8a_scientific_audit import pred_rows
from scripts.s8c_c4_playability import metrics as play_metrics
from scripts.s8d_evaluate_validation import candidate_lambda, hard_strings
from baselines.chord_dp import DEFAULT_WEIGHTS
from baselines.dp_marginal import min_marginal_costs
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from models.adaptive_prior import centered_costs, gate_features
from models.transformer import TransformerClassifier

EVENTS = ROOT / "data/processed/stage8/guitar_techs_events_core_d_v3.jsonl"
OUT = ROOT / "outputs/stage8/experiments/adaptive_fusion/guitar_techs_validation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    args = ap.parse_args()
    registry = json.loads((ROOT / "configs/stage8/data_registry_v3.json").read_text(encoding="utf-8"))
    entry = next(row for row in registry["datasets"] if row["id"] == "guitar_techs")
    scope = "S8_D_oracle_MIDI_note_to_string_validation"
    if not entry["predictions_allowed"] or scope not in entry["allowed_prediction_scopes"] or \
       entry["core_d_events"] != EVENTS.relative_to(ROOT).as_posix():
        raise RuntimeError("Guitar-TECHS D symbolic validation scope is not approved")
    choice = json.loads((ROOT / "configs/stage8/adaptive_selection_dev.json").read_text(encoding="utf-8"))
    if choice["goat_used"] or choice["selected_method"] != "validation_selected_fixed_soft":
        raise RuntimeError("Development selection changed; do not tune on TECHS")
    by_track = defaultdict(list)
    for line in EVENTS.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        by_track[e["track_id"]].append(e)
    if len(by_track) != 12 or sum(map(len, by_track.values())) != 1941:
        raise RuntimeError("Unexpected TECHS population")
    dp_fold = json.loads((ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json").read_text(encoding="utf-8"))
    weights = {row["fold"]: row["best_weights"] for row in dp_fold["folds"]}
    fixed_doc = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))
    fixed = {row["fold"]: row for row in fixed_doc["folds"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(k, s) for k in range(5) for s in range(3)] if args.all else [(args.fold, args.seed)]
    for fold, seed in jobs:
        name = f"fold{fold}_seed{seed}"
        target = OUT / f"{name}.json"
        if target.exists():
            old = json.loads(target.read_text(encoding="utf-8"))
            if old["events_sha256"] != digest(EVENTS):
                raise RuntimeError("Stale external result; event population changed")
            print(f"verified existing {target.name}", flush=True)
            continue
        checkpoint = ROOT / f"checkpoints/stage5_5/song_transformer_{name}.pt"
        model_doc = torch.load(checkpoint, map_location=device, weights_only=False)
        model = TransformerClassifier().to(device)
        model.load_state_dict(model_doc["model_state"])
        model.eval()
        rows = []
        with torch.no_grad():
            for tid, events in sorted(by_track.items()):
                neural = neural_log_prob_track(model, events, device)
                c_default, legal, _ = min_marginal_costs(events, DEFAULT_WEIGHTS)
                c_fixed, fixed_legal, _ = min_marginal_costs(events, weights[fold])
                q = gate_features(events, neural, c_default, legal)
                candidate = choice["candidate_only_choice"]
                ckp = ROOT / f"checkpoints/stage8/adaptive_gates/{name}_{candidate}.pt"
                strength = candidate_lambda(ckp, q, device)
                full_name = choice["best_full_adaptive"]
                full_strength = candidate_lambda(ROOT / f"checkpoints/stage8/adaptive_gates/{name}_{full_name}.pt", q, device)
                fixed_strength = fixed[fold]["alpha"] / fixed[fold]["tau"]
                scores = {
                    "pure_transformer": neural.argmax(1),
                    "mask_only": np.where(legal, neural, -np.inf).argmax(1),
                    "validation_selected_fixed_soft": np.where(fixed_legal, neural - fixed_strength * centered_costs(c_fixed, fixed_legal), -np.inf).argmax(1),
                    candidate: np.where(legal, neural - strength[:, None] * centered_costs(c_default, legal), -np.inf).argmax(1),
                    full_name: np.where(legal, neural - full_strength[:, None] * centered_costs(c_default, legal), -np.inf).argmax(1),
                }
                hard, _ = hard_strings(events, neural)
                scores["hard_structure"] = hard
                metrics = {}
                for method, strings in scores.items():
                    m = track_metrics_v2(pred_rows(events, strings))
                    p = play_metrics(events, strings, [e["chord_group"] for e in events])
                    metrics[method] = {"string_accuracy": m["string_accuracy"],
                                       "supported_class_track_macro_f1": m["supported_class_track_macro_f1"],
                                       "group_conflict_rate": p["group_conflict_rate"],
                                       "overlap_pairs_per_event": p["overlap_pairs_per_event"]}
                rows.append({"track_id": tid, "events": len(events), "metrics": metrics,
                             "truth_supported_by_dp": int(fixed_legal[np.arange(len(events)), [e["string"] for e in events]].sum())})
        doc = {"stage": "S8-D", "scope": scope, "fold": fold, "seed": seed,
               "events_sha256": digest(EVENTS), "selected_method": choice["selected_method"],
               "candidate_only_choice": choice["candidate_only_choice"],
               "best_full_adaptive": choice["best_full_adaptive"],
               "goat_used": False, "audio_e2e_evaluated": False, "per_track": rows}
        target.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"completed {target.name}", flush=True)


if __name__ == "__main__":
    main()
