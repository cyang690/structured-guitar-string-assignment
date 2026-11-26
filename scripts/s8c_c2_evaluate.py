"""Evaluate S8-C2 nested-subset models with fixed, fold-local DP fusion."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s8c_c1_cost_intervention import PRIOR, sha256
from scripts.s8a_scientific_audit import indices, load_npz, pred_rows
from baselines.data_io import load_tracks
from baselines.dp_marginal import costs_to_log_p_dp
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from models.prior_fusion import soft_fuse
from models.transformer import TransformerClassifier

OUT = ROOT / "outputs/stage8/experiments/data_efficiency"
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def run(manifest: Path, tracks: dict, split: dict, params: dict, device: str):
    source = json.loads(manifest.read_text(encoding="utf-8"))
    out = OUT / manifest.name.replace(".json", "_test.json")
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old["checkpoint_sha256"] == source["checkpoint_sha256"]:
            print(f"verified existing {out.name}", flush=True)
            return
    fold = source["fold"]
    tids = sorted(split["folds"][fold]["test_tracks"])
    prior_path = PRIOR / f"fold{fold}_test_costs.npz"
    prior = load_npz(prior_path)
    logdp = costs_to_log_p_dp(prior["costs"], params[fold]["tau"])
    legal = prior["legal_mask"]
    checkpoint = ROOT / source["checkpoint"]
    if sha256(checkpoint) != source["checkpoint_sha256"]:
        raise RuntimeError(f"Checkpoint hash changed: {checkpoint}")
    model_doc = torch.load(checkpoint, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(model_doc["model_state"])
    model.eval()
    rows = []
    with torch.no_grad():
        for tid in tids:
            events = tracks[tid]
            idx = indices(prior, tid)
            if len(events) != len(idx):
                raise RuntimeError(f"Event alignment mismatch: {tid}")
            neural = neural_log_prob_track(model, events, device)
            scores = {"neural": neural,
                      "mask_only": np.where(legal[idx], neural, -np.inf),
                      "fixed_soft": soft_fuse(neural, logdp[idx], params[fold]["alpha"], legal[idx])}
            metrics = {}
            for name, values in scores.items():
                metric = track_metrics_v2(pred_rows(events, values.argmax(1)))
                metrics[name] = {k: metric[k] for k in METRICS}
            rows.append({"track_id": tid, "events": len(events), "metrics": metrics})
    output = {"stage": "S8-C2", "status": "EXPLORATORY_GUITARSET_ONLY",
              "fold": fold, "percent": source["percent"], "subset_seed": source["subset_seed"],
              "training_seed": source["training_seed"], "train_event_count": source["train_event_count"],
              "train_track_count": source["train_track_count"], "train_lead_sheets": source["train_lead_sheets"],
              "checkpoint_sha256": source["checkpoint_sha256"], "prior_sha256": sha256(prior_path),
              "selected_alpha": params[fold]["alpha"], "selected_tau": params[fold]["tau"],
              "per_track": rows}
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed {out.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--percent", type=int, choices=(10, 25, 50, 100), default=10)
    ap.add_argument("--subset-seed", type=int, choices=range(3), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    args = ap.parse_args()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    selected = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))
    if selected.get("status") != "frozen_before_test":
        raise RuntimeError("Fusion parameters not frozen")
    params = {row["fold"]: row for row in selected["folds"]}
    tracks = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifests = sorted(p for p in OUT.glob("fold*_p*_subset*_seed*.json")
                       if not p.stem.endswith("_test")) if args.all else [
        OUT / f"fold{args.fold}_p{args.percent}_subset{args.subset_seed}_seed{args.seed}.json"]
    for manifest in manifests:
        run(manifest, tracks, split, params, device)


if __name__ == "__main__":
    main()
