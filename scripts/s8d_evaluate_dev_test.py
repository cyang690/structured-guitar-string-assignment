"""One-pass historical GuitarSet test audit after validation-only D choice."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s8a_scientific_audit import indices, load_npz, pred_rows
from scripts.s8c_c4_playability import metrics as play_metrics
from scripts.s8d_evaluate_validation import candidate_lambda, hard_strings
from baselines.chord_dp import DEFAULT_WEIGHTS
from baselines.data_io import load_tracks
from baselines.dp_marginal import min_marginal_costs
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from models.adaptive_prior import centered_costs, gate_features
from models.transformer import TransformerClassifier

BASE = ROOT / "outputs/stage8/experiments/adaptive_fusion"
PRIOR = ROOT / "outputs/stage5_5/song_soft_priors"


def run(fold, seed, tracks, choice, candidate, fixed, device):
    name = f"fold{fold['fold']}_seed{seed}"
    out = BASE / "historical_test" / f"{name}.json"
    if out.exists():
        print(f"verified existing {out.name}", flush=True)
        return
    ckpt = torch.load(ROOT / f"checkpoints/stage5_5/song_transformer_{name}.pt",
                      map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    old_prior = load_npz(PRIOR / f"fold{fold['fold']}_test_costs.npz")
    methods = list(dict.fromkeys(["pure_transformer", "mask_only", "validation_selected_fixed_soft",
                                  "hard_structure", candidate, choice]))
    rows, fallback = [], 0
    with torch.no_grad():
        for tid in sorted(fold["test_tracks"]):
            events = tracks[tid]
            neural = neural_log_prob_track(model, events, device)
            costs, legal, _ = min_marginal_costs(events, DEFAULT_WEIGHTS)
            centered = centered_costs(costs, legal)
            q = gate_features(events, neural, costs, legal)
            old_idx = indices(old_prior, tid)
            old_legal = old_prior["legal_mask"][old_idx]
            old_centered = centered_costs(old_prior["costs"][old_idx], old_legal)
            scores = {"pure_transformer": neural.argmax(1),
                      "mask_only": np.where(legal, neural, -np.inf).argmax(1),
                      "validation_selected_fixed_soft": np.where(old_legal,
                          neural - fixed["alpha"] / fixed["tau"] * old_centered,
                          -np.inf).argmax(1)}
            hard, failures = hard_strings(events, neural)
            scores["hard_structure"] = hard
            fallback += failures
            if candidate.startswith("simple_rule_"):
                cap = float(candidate.rsplit("cap", 1)[1])
                strength = cap * np.minimum(1, q[:, 0] / 3) * (1 - q[:, 1] / 6)
            else:
                checkpoint = ROOT / f"checkpoints/stage8/adaptive_gates/{name}_{candidate}.pt"
                strength = candidate_lambda(checkpoint, q, device)
            scores[candidate] = np.where(legal, neural - strength[:, None] * centered,
                                      -np.inf).argmax(1)
            metrics = {}
            for method in methods:
                string_metrics = track_metrics_v2(pred_rows(events, scores[method]))
                play = play_metrics(events, scores[method], [e["chord_group"] for e in events])
                metrics[method] = {"string_accuracy": string_metrics["string_accuracy"],
                    "supported_class_track_macro_f1": string_metrics["supported_class_track_macro_f1"],
                    "group_conflict_rate": play["group_conflict_rate"],
                    "overlap_pairs_per_event": play["overlap_pairs_per_event"]}
            rows.append({"track_id": tid, "events": len(events), "metrics": metrics,
                         "selected_lambda_mean": float(np.mean(strength))})
    out.write_text(json.dumps({"stage": "S8-D", "partition": "historical_GuitarSet_test_exploratory",
        "fold": fold["fold"], "seed": seed, "selection_file": "configs/stage8/adaptive_selection_dev.json",
        "selected_method": choice, "candidate_only_choice": candidate,
        "hard_fallback_groups": fallback, "goat_used": False,
        "per_track": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed {out.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    args = ap.parse_args()
    choice_doc = json.loads((ROOT / "configs/stage8/adaptive_selection_dev.json").read_text(encoding="utf-8"))
    if choice_doc["status"] != "GUITARSET_DEVELOPMENT_CHOICE_ONLY" or choice_doc["goat_used"]:
        raise RuntimeError("Invalid development selection")
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    selected = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))
    fixed = {row["fold"]: row for row in selected["folds"]}
    tracks = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (BASE / "historical_test").mkdir(parents=True, exist_ok=True)
    jobs = [(fold, seed) for fold in split["folds"] for seed in range(3)] if args.all else [
        (split["folds"][args.fold], args.seed)]
    for fold, seed in jobs:
        run(fold, seed, tracks, choice_doc["selected_method"],
            choice_doc["candidate_only_choice"], fixed[fold["fold"]], device)


if __name__ == "__main__":
    main()
