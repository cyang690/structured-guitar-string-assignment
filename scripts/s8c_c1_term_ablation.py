"""Fixed-weight DP term ablations on the frozen song-split models."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.s8c_c1_cost_intervention import OUT, CKPT, PRIOR, sha256
from scripts.s8a_scientific_audit import indices, load_npz, pred_rows
from baselines.data_io import load_tracks
from baselines.dp_marginal import build_track_prior, costs_to_log_p_dp
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import paired_cluster_bootstrap, track_metrics_v2
from models.prior_fusion import soft_fuse
from models.transformer import TransformerClassifier

TERMS = {
    "no_span": ("w_span",),
    "no_high": ("w_high",),
    "no_open": ("w_open",),
    "no_motion": ("w_move", "w_jump", "w_string"),
}
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=range(5))
    args = ap.parse_args()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    weights_doc = ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json"
    weights = {row["fold"]: row["best_weights"] for row in json.loads(weights_doc.read_text(encoding="utf-8"))["folds"]}
    params_path = ROOT / "outputs/stage5_5/song_soft_selected_params.json"
    params_doc = json.loads(params_path.read_text(encoding="utf-8"))
    if params_doc.get("status") != "frozen_before_test":
        raise RuntimeError("Fusion parameters are not frozen")
    params = {row["fold"]: row for row in params_doc["folds"]}
    tracks = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    folds = [args.fold] if args.fold is not None else range(5)
    for fold in folds:
        tids = sorted(split["folds"][fold]["test_tracks"])
        prior_path = PRIOR / f"fold{fold}_test_costs.npz"
        prior = load_npz(prior_path)
        base = prior["costs"]
        legal = prior["legal_mask"]
        p = params[fold]
        variant_costs = {}
        for name, fields in TERMS.items():
            altered = dict(weights[fold])
            for field in fields:
                altered[field] = 0.0
            pieces = []
            for tid in tids:
                result = build_track_prior(tracks[tid], altered, tau=1.0)
                idx = indices(prior, tid)
                if not np.array_equal(result["legal_mask"], legal[idx]):
                    raise RuntimeError(f"Legal support changed: fold={fold} term={name} track={tid}")
                pieces.append(result["costs"])
            variant_costs[name] = np.concatenate(pieces)
        if not np.array_equal(np.isfinite(base), legal):
            raise RuntimeError("Baseline finite mask differs from legal support")
        variant_logp = {name: costs_to_log_p_dp(costs, p["tau"])
                        for name, costs in variant_costs.items()}
        base_logp = costs_to_log_p_dp(base, p["tau"])
        for seed in range(3):
            ckpt = CKPT / f"song_transformer_fold{fold}_seed{seed}.pt"
            doc = torch.load(ckpt, map_location=device, weights_only=False)
            model = TransformerClassifier().to(device)
            model.load_state_dict(doc["model_state"])
            model.eval()
            per_track = []
            with torch.no_grad():
                for tid in tids:
                    events = tracks[tid]
                    idx = indices(prior, tid)
                    neural = neural_log_prob_track(model, events, device)
                    scores = {"fixed_soft": soft_fuse(neural, base_logp[idx], p["alpha"], legal[idx])}
                    scores.update({name: soft_fuse(neural, cost[idx], p["alpha"], legal[idx])
                                   for name, cost in variant_logp.items()})
                    metrics = {name: {m: track_metrics_v2(pred_rows(events, value.argmax(1)))[m]
                                      for m in METRICS} for name, value in scores.items()}
                    per_track.append({"track_id": tid, "events": len(events), "metrics": metrics})
            out = OUT / f"c1_terms_fold{fold}_seed{seed}.json"
            out.write_text(json.dumps({"stage": "S8-C1-TERMS", "status": "EXPLORATORY_GUITARSET_ONLY",
                "fold": fold, "training_seed": seed, "weights": weights[fold],
                "ablated_fields": TERMS, "alpha": p["alpha"], "tau": p["tau"],
                "source_hashes": {"weights": sha256(weights_doc), "selected_params": sha256(params_path),
                                  "prior": sha256(prior_path), "checkpoint": sha256(ckpt)},
                "support_preserved": True, "per_track": per_track}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"completed {out.name}", flush=True)


if __name__ == "__main__":
    main()
