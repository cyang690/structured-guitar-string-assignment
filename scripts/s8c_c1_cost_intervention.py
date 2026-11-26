"""S8-C1 exploratory DP cost interventions on frozen GuitarSet song models.

This reuses previously opened GuitarSet folds. It is a mechanism/stability
analysis, not new external generalization evidence. No model is trained here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.s8_data_entry import resolve
from scripts.s8a_scientific_audit import corrupt_costs, indices, load_npz, pred_rows
from baselines.data_io import load_tracks
from baselines.dp_marginal import costs_to_log_p_dp
from baselines.chord_dp import enumerate_states
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from models.prior_fusion import soft_fuse
from models.transformer import TransformerClassifier

OUT = ROOT / "outputs/stage8/experiments/interventions"
CKPT = ROOT / "checkpoints/stage5_5"
PRIOR = ROOT / "outputs/stage5_5/song_soft_priors"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_mean(rows: list[dict], metric: str) -> float | None:
    values = [row[metric] for row in rows if row[metric] is not None]
    return float(np.mean(values)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--all", action="store_true", help="run all 5 folds x 3 frozen training seeds")
    args = parser.parse_args()
    source = resolve("guitarset")
    split_path = ROOT / "data/processed/splits_song_v2.json"
    selected_path = ROOT / "outputs/stage5_5/song_soft_selected_params.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    if selected.get("status") != "frozen_before_test":
        raise RuntimeError("Fixed fusion parameters are not frozen")
    params = {row["fold"]: row for row in selected["folds"]}
    tracks = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = [(fold["fold"], seed) for fold in split["folds"] for seed in range(3)] if args.all \
        else [(args.fold, args.seed)]
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for fold, seed in jobs:
        tids = sorted(next(row for row in split["folds"] if row["fold"] == fold)["test_tracks"])
        prior_path = PRIOR / f"fold{fold}_test_costs.npz"
        ckpt_path = CKPT / f"song_transformer_fold{fold}_seed{seed}.pt"
        prior = load_npz(prior_path)
        costs, legal = prior["costs"], prior["legal_mask"]
        if not np.all(legal.any(axis=1)):
            raise RuntimeError("Empty DP support is not covered by this experiment")
        p = params[fold]
        true_dp = costs_to_log_p_dp(costs, p["tau"])
        random_dp = [costs_to_log_p_dp(corrupt_costs(costs, legal,
                     np.random.default_rng(8100 + 100 * fold + repeat)), p["tau"])
                     for repeat in range(3)]
        shuffled_costs = corrupt_costs(costs, legal,
                                      np.random.default_rng(9100 + fold))
        graded_dp = {f"noise_{int(level * 100):02d}": costs_to_log_p_dp(
            (1 - level) * costs + level * shuffled_costs, p["tau"])
            for level in (.25, .50, .75)}
        doc = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = TransformerClassifier().to(device)
        model.load_state_dict(doc["model_state"])
        model.eval()
        methods = ("neural", "mask_only", "fixed_soft", "cost_half", "cost_double",
                   "random_cost_0", "random_cost_1", "random_cost_2",
                   "noise_25", "noise_50", "noise_75", "hard_structure")
        by_method = {method: [] for method in methods}
        per_track = []
        event_count = 0
        hard_fallback_groups = 0
        with torch.no_grad():
            for tid in tids:
                events = tracks[tid]
                idx = indices(prior, tid)
                if len(events) != len(idx):
                    raise RuntimeError(f"Event count mismatch: {tid}")
                neural = neural_log_prob_track(model, events, device)
                mask = legal[idx]
                mask_scores = np.where(mask, neural, -np.inf)
                scores = {
                    "neural": neural,
                    "mask_only": mask_scores,
                    "fixed_soft": soft_fuse(neural, true_dp[idx], p["alpha"], mask),
                    "cost_half": soft_fuse(neural, true_dp[idx], .5 * p["alpha"], mask),
                    "cost_double": soft_fuse(neural, true_dp[idx], 2 * p["alpha"], mask),
                }
                hard = np.full_like(neural, -np.inf)
                groups = {}
                for event_idx, event in enumerate(events):
                    groups.setdefault(event["chord_group"], []).append(event_idx)
                for event_indices in groups.values():
                    states = enumerate_states([events[i]["pitch"] for i in event_indices])
                    if states:
                        selected = max(states, key=lambda state: sum(
                            neural[i, string] for i, string in zip(event_indices, state["strings"])))
                        strings = selected["strings"]
                    else:
                        hard_fallback_groups += 1
                        strings = [int(np.argmax(scores["mask_only"][i])) for i in event_indices]
                    for i, string in zip(event_indices, strings):
                        hard[i, string] = 0.0
                scores["hard_structure"] = hard
                for repeat, randomized in enumerate(random_dp):
                    scores[f"random_cost_{repeat}"] = soft_fuse(
                        neural, randomized[idx], p["alpha"], mask)
                for name, noisy in graded_dp.items():
                    scores[name] = soft_fuse(neural, noisy[idx], p["alpha"], mask)
                if not np.array_equal(scores["mask_only"].argmax(1),
                                      soft_fuse(neural, true_dp[idx], 0, mask).argmax(1)):
                    raise AssertionError("zero-cost condition differs from mask-only")
                metrics = {}
                for method, values in scores.items():
                    metric = track_metrics_v2(pred_rows(events, values.argmax(1)))
                    by_method[method].append(metric)
                    metrics[method] = {name: metric[name] for name in
                                       ("string_accuracy", "supported_class_track_macro_f1")}
                per_track.append({"track_id": tid, "metrics": metrics, "events": len(events)})
                event_count += len(events)
        aggregate = {method: {name: finite_mean(rows, name) for name in
                     ("string_accuracy", "supported_class_track_macro_f1")}
                     for method, rows in by_method.items()}
        output = {
            "stage": "S8-C1", "status": "EXPLORATORY_GUITARSET_ONLY",
            "fold": fold, "training_seed": seed, "tracks": len(tids), "events": event_count,
            "selected_alpha": p["alpha"], "selected_tau": p["tau"],
            "cost_randomization_seeds": [8100 + 100 * fold + r for r in range(3)],
            "hard_structure_fallback_groups": hard_fallback_groups,
            "hard_structure_definition": "enumerate feasible chord states, choose neural joint score per group, no motion cost",
            "graded_noise_seed": 9100 + fold,
            "graded_noise_definition": "convex blend of true and within-event legal-cost permutation; support fixed",
            "interpretation": "Same frozen model, events, and DP support; random permutations preserve each event's legal cost multiset",
            "source_hashes": {"events": sha256(source), "split": sha256(split_path),
                              "selected_params": sha256(selected_path), "prior": sha256(prior_path),
                              "checkpoint": sha256(ckpt_path)},
            "aggregate_track_macro": aggregate, "per_track": per_track,
            "elapsed_sec_from_run_start": time.time() - started,
        }
        path = OUT / f"c1_fold{fold}_seed{seed}.json"
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"file": str(path.relative_to(ROOT)), "fold": fold,
                          "seed": seed, "tracks": len(tids), "events": event_count,
                          "accuracy": {k: v["string_accuracy"] for k, v in aggregate.items()}}),
              flush=True)


if __name__ == "__main__":
    main()
