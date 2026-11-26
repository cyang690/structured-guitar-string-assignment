"""Evaluate the fixed S8-D candidate budget on outer validation only."""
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
from baselines.chord_dp import enumerate_states
from baselines.data_io import load_tracks
from evaluation.stage55_stats import track_metrics_v2
from models.adaptive_prior import AdaptivePrior, centered_costs, gate_features

BASE = ROOT / "outputs/stage8/experiments/adaptive_fusion"
PRIOR = ROOT / "outputs/stage5_5/song_soft_priors"
CAPS = (.5, 1.0, 2.0)


def candidate_lambda(checkpoint, q, device):
    doc = torch.load(checkpoint, map_location=device, weights_only=False)
    x = torch.tensor((q[:, doc["columns"]] - np.asarray(doc["mean"])) /
                     np.asarray(doc["std"]), dtype=torch.float32, device=device)
    if doc["method"] == "global_lambda":
        return np.full(len(q), doc["lambda_max"] / (1 + np.exp(-doc["global_logit"])))
    model = AdaptivePrior(len(doc["columns"]), lambda_max=doc["lambda_max"]).to(device)
    model.load_state_dict(doc["state"])
    model.eval()
    with torch.no_grad():
        return model(x).cpu().numpy()


def hard_strings(events, neural):
    groups = {}
    for i, event in enumerate(events):
        groups.setdefault(event["chord_group"], []).append(i)
    result = np.zeros(len(events), dtype=int)
    fallback = 0
    for ids in groups.values():
        states = enumerate_states([events[i]["pitch"] for i in ids])
        if not states:
            fallback += 1
            result[ids] = neural[ids].argmax(1)
            continue
        chosen = max(states, key=lambda state: sum(neural[i, string]
                     for i, string in zip(ids, state["strings"])))
        for i, string in zip(ids, chosen["strings"]):
            result[i] = string
    return result, fallback


def run(fold, seed, tracks, selected, device):
    out = BASE / "validation" / f"fold{fold['fold']}_seed{seed}_candidate_scores.json"
    cache = load_npz(BASE / "validation" / f"fold{fold['fold']}_seed{seed}.npz")
    historical_prior = load_npz(PRIOR / f"fold{fold['fold']}_val_costs.npz")
    p = selected[fold["fold"]]
    rows = []
    fallback = 0
    for tid in sorted(fold["val_tracks"]):
        events = tracks[tid]
        idx = indices(cache, tid)
        old_idx = indices(historical_prior, tid)
        neural, costs, legal = (cache[key][idx] for key in ("neural", "costs", "legal"))
        q = gate_features(events, neural, costs, legal)
        centered = centered_costs(costs, legal)
        old_cost = centered_costs(historical_prior["costs"][old_idx],
                                  historical_prior["legal_mask"][old_idx])
        old_mask = historical_prior["legal_mask"][old_idx]
        scores = {"pure_transformer": neural.argmax(1),
                  "mask_only": np.where(legal, neural, -np.inf).argmax(1),
                  "validation_selected_fixed_soft": np.where(old_mask,
                      neural - p["alpha"] / p["tau"] * old_cost, -np.inf).argmax(1)}
        hard, failures = hard_strings(events, neural)
        scores["hard_structure"] = hard
        fallback += failures
        strengths = {}
        for cap in CAPS:
            rule = cap * np.minimum(1, q[:, 0] / 3) * (1 - q[:, 1] / 6)
            strengths[f"simple_rule_cap{cap:g}"] = rule
            for method in ("adaptive_full", "adaptive_structure", "global_lambda"):
                name = f"{method}_cap{cap:g}"
                checkpoint = ROOT / f"checkpoints/stage8/adaptive_gates/fold{fold['fold']}_seed{seed}_{name}.pt"
                strengths[name] = candidate_lambda(checkpoint, q, device)
        for name, strength in strengths.items():
            scores[name] = np.where(legal, neural - strength[:, None] * centered, -np.inf).argmax(1)
        metrics = {}
        for name, strings in scores.items():
            accuracy = track_metrics_v2(pred_rows(events, strings))
            play = play_metrics(events, strings, [e["chord_group"] for e in events])
            metrics[name] = {"string_accuracy": accuracy["string_accuracy"],
                             "supported_class_track_macro_f1": accuracy["supported_class_track_macro_f1"],
                             "group_conflict_rate": play["group_conflict_rate"],
                             "overlap_pairs_per_event": play["overlap_pairs_per_event"]}
        rows.append({"track_id": tid, "events": len(events), "metrics": metrics,
                     "lambda_summary": {name: {"mean": float(np.mean(value)),
                        "min": float(np.min(value)), "max": float(np.max(value))}
                        for name, value in strengths.items()}})
    out.write_text(json.dumps({"stage": "S8-D", "partition": "outer_validation",
        "fold": fold["fold"], "seed": seed, "hard_fallback_groups": fallback,
        "fixed_soft_source": "historical validation-selected params and prior; descriptive reference",
        "gate_dp_source": "DEFAULT_WEIGHTS fixed without validation label tuning",
        "per_track": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed {out.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold-all-seeds", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    args = ap.parse_args()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    selected_doc = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))
    selected = {row["fold"]: row for row in selected_doc["folds"]}
    tracks = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = ([(fold, seed) for fold in split["folds"] for seed in range(3)] if args.all
            else [(split["folds"][args.fold], seed) for seed in range(3)]
            if args.fold_all_seeds else [(split["folds"][args.fold], args.seed)])
    for fold, seed in jobs:
        run(fold, seed, tracks, selected, device)


if __name__ == "__main__":
    main()
