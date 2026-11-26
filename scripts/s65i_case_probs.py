"""Attach seed-0 GAPS neural/prior/fused probabilities to diagnostic cases."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from baselines.chord_dp import enumerate_states
from baselines.dp_marginal import costs_to_log_p_dp, min_marginal_costs
from baselines.legal_strings import is_playable
from evaluation.evaluate_transdp import neural_log_prob_track
from models.prior_fusion import soft_fuse
from models.transformer import TransformerClassifier
from s6e_downstream_eval import (build_fold_of_track, convert_gaps_to_downstream,
                                 load_fold_configs, load_gaps_events)

OUT = ROOT / "outputs/stage6_5_i/cases"


def normalized(logits):
    a = np.asarray(logits, dtype=float)
    a = np.exp(a - np.max(a))
    return (a / a.sum()).tolist()


def main():
    manifest = json.loads((OUT / "case_manifest.json").read_text(encoding="utf-8"))
    fold_of = build_fold_of_track()
    dp_weights, params = load_fold_configs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for item in manifest["selected"]:
        tid, gi = item["track_id"], item["pred_index"]
        fold = fold_of[tid]
        if fold not in models:
            model = TransformerClassifier().to(device)
            ckpt = ROOT / "checkpoints/stage5_5" / f"song_transformer_fold{fold}_seed0.pt"
            model.load_state_dict(torch.load(ckpt, map_location=device,
                                             weights_only=False)["model_state"])
            model.eval(); models[fold] = model
        events = convert_gaps_to_downstream(load_gaps_events(tid))
        neural = neural_log_prob_track(models[fold], events, device)
        playable = defaultdict(list)
        for i, e in enumerate(events):
            if is_playable(e["pitch"]):
                playable[e["chord_group"]].append(i)
        dp_idx = []
        for idxs in playable.values():
            first = idxs[:6]
            if enumerate_states([events[i]["pitch"] for i in first]):
                dp_idx.extend(first)
        dp_idx.sort()
        probs = {"neural": normalized(neural[gi]), "dp_handled": gi in dp_idx}
        if gi in dp_idx:
            subset = [events[i] for i in dp_idx]
            costs, legal, _ = min_marginal_costs(subset, dp_weights[fold])
            prior = costs_to_log_p_dp(costs, params[fold]["tau"])
            fused = soft_fuse(neural[dp_idx], prior, params[fold]["alpha"], legal)
            k = dp_idx.index(gi)
            probs["prior"] = normalized(prior[k])
            probs["fused"] = normalized(fused[k])
        else:
            probs["prior"] = None
            probs["fused"] = probs["neural"]
            probs["note"] = "Stage 6 fallback; no DP prior for this event"
        path = OUT / f"{item['kind']}_{tid}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["g_base_seed0_probabilities_by_string_0_to_5"] = probs
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("attached probabilities to", len(manifest["selected"]), "cases")


if __name__ == "__main__":
    main()

