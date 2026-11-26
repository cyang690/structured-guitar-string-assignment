"""Cache outer validation neural scores and DP costs for S8-D selection."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.chord_dp import DEFAULT_WEIGHTS
from baselines.data_io import load_tracks
from baselines.dp_marginal import min_marginal_costs
from evaluation.evaluate_transdp import neural_log_prob_track
from models.transformer import TransformerClassifier

OUT = ROOT / "outputs/stage8/experiments/adaptive_fusion/validation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    tracks = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = [(fold, seed) for fold in split["folds"] for seed in range(3)] if args.all else [
        (split["folds"][args.fold], args.seed)]
    for fold, seed in jobs:
        name = f"fold{fold['fold']}_seed{seed}"
        path = OUT / f"{name}.npz"
        if path.exists():
            print(f"verified existing {path.name}", flush=True)
            continue
        ckpt = torch.load(ROOT / f"checkpoints/stage5_5/song_transformer_fold{fold['fold']}_seed{seed}.pt",
                          map_location=device, weights_only=False)
        model = TransformerClassifier().to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        tids, eidx, neural, costs, legal, labels = [], [], [], [], [], []
        with torch.no_grad():
            for tid in sorted(fold["val_tracks"]):
                events = tracks[tid]
                score = neural_log_prob_track(model, events, device)
                cost, mask, _ = min_marginal_costs(events, DEFAULT_WEIGHTS)
                tids.extend([tid] * len(events))
                eidx.extend(range(len(events)))
                neural.append(score)
                costs.append(cost)
                legal.append(mask)
                labels.extend(event["string"] for event in events)
        np.savez_compressed(path, track_ids=np.asarray(tids, dtype=object),
                            event_idx=np.asarray(eidx, dtype=np.int32),
                            neural=np.concatenate(neural), costs=np.concatenate(costs),
                            legal=np.concatenate(legal), labels=np.asarray(labels, dtype=np.int64))
        (OUT / f"{name}.json").write_text(json.dumps({
            "fold": fold["fold"], "seed": seed, "tracks": len(fold["val_tracks"]),
            "events": len(labels), "dp_weights": "DEFAULT_WEIGHTS fixed without validation labels",
            "model": "frozen Stage 5.5 song Transformer", "partition": "outer_validation_not_test"},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"completed {path.name}", flush=True)


if __name__ == "__main__":
    main()
