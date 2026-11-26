"""Verify locked evaluator invariants using only open Guitar-TECHS validation."""
from __future__ import annotations

import json
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from models.transformer import TransformerClassifier
from scripts.s8g_evaluate_locked import (locked_gate, paired_group_summary,
                                         precompute_priors, score_track,
                                         structural_signature)


def main():
    try:
        locked_gate()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Locked gate unexpectedly opened during preflight")
    toy = []
    for gid, fixed, adaptive in (("g1", .5, .6), ("g2", .7, .65), ("g3", .8, .9)):
        for method, accuracy in (("fixed_soft", fixed),
                                 ("adaptive_structure_cap0.5", adaptive),
                                 ("pure_transformer", .4)):
            toy.append({"work_group_id": gid, "method": method,
                        "metrics": {"string_accuracy": accuracy}})
    result = paired_group_summary(toy, "work_group_id", n_boot=1000, seed=27)
    expected = np.mean([.1, -.05, .1])
    if result["groups"] != 3 or abs(result["adaptive_minus_fixed"] - expected) > 1e-12:
        raise AssertionError("Group pairing failed")
    if result["paired_group_bootstrap_ci95"] != paired_group_summary(
            toy, "work_group_id", n_boot=1000, seed=27)["paired_group_bootstrap_ci95"]:
        raise AssertionError("Bootstrap seed is not deterministic")
    events = defaultdict(list)
    source = ROOT / "data/processed/stage8/guitar_techs_events_core_d_v3.jsonl"
    for line in source.open(encoding="utf-8"):
        event = json.loads(line)
        events[event["track_id"]].append(event)
    historical = json.loads((ROOT / "outputs/stage8/experiments/adaptive_fusion/guitar_techs_validation/fold0_seed0.json").read_text(encoding="utf-8"))
    old = {row["track_id"]: row["metrics"] for row in historical["per_track"]}
    fixed = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))["folds"][0]
    weights = json.loads((ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json").read_text(encoding="utf-8"))["folds"][0]["best_weights"]
    all_weights = {row["fold"]: row["best_weights"] for row in json.loads(
        (ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json").read_text(encoding="utf-8"))["folds"]}
    prior_cache = precompute_priors({"open_validation": events}, all_weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    doc = torch.load(ROOT / "checkpoints/stage5_5/song_transformer_fold0_seed0.pt",
                     map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(doc["model_state"])
    model.eval()
    gate = ROOT / "checkpoints/stage8/adaptive_gates/fold0_seed0_adaptive_structure_cap0.5.pt"
    for tid, track in sorted(events.items()):
        fresh = score_track(model, gate, track, weights, fixed, device)
        cached = prior_cache[structural_signature(track)]
        reused = score_track(model, gate, track, weights, fixed, device,
                             priors=(cached["fixed"][0], cached["default"]))
        for new, previous in (("fixed_soft", "validation_selected_fixed_soft"),
                              ("adaptive_structure_cap0.5", "adaptive_structure_cap0.5"),
                              ("pure_transformer", "pure_transformer")):
            for metric in ("string_accuracy", "group_conflict_rate"):
                earlier = old[tid][previous][metric]
                current = fresh[new][metric]
                if earlier is None or current is None:
                    if earlier != current:
                        raise AssertionError(f"Undefined metric changed: {tid} {new} {metric}")
                elif abs(earlier - current) > 1e-9:
                    raise AssertionError(f"Decoder differs from S8-D: {tid} {new} {metric}")
                if fresh[new][metric] != reused[new][metric]:
                    raise AssertionError(f"Cached DP changed the prediction: {tid} {new} {metric}")
    result = {"status": "PASS_PRE_RELEASE_NO_LOCKED_PREDICTIONS",
              "validation_tracks": len(events), "toy_groups": 3,
              "checked_methods": 3,
              "evaluator_sha256": hashlib.sha256((ROOT / "scripts/s8g_evaluate_locked.py").read_bytes()).hexdigest(),
              "validation_events_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    (ROOT / "outputs/stage8/s8g_preflight_validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
