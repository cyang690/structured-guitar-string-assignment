"""Three-way song-group cross-fit for S8-D gate training, per outer model seed."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s55e_train_song import train_transformer
from baselines.chord_dp import DEFAULT_WEIGHTS
from baselines.data_io import load_tracks
from baselines.dp_marginal import min_marginal_costs
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import lead_sheet_id

OUT = ROOT / "outputs/stage8/experiments/adaptive_fusion/oof"
CKPT = ROOT / "checkpoints/stage8/adaptive_oof"


def group_partition(fold, inner):
    groups = sorted(fold["train_lead_sheets"])
    rng = np.random.default_rng(85000 + fold["fold"])
    parts = np.array_split(rng.permutation(groups), 3)
    held = set(parts[inner].tolist())
    remaining = sorted(set(groups) - held)
    validation = set(remaining[:2])
    training = set(remaining[2:])
    return training, validation, held


def run(fold, seed, inner, tracks, args):
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"fold{fold['fold']}_seed{seed}_inner{inner}.npz"
    manifest = OUT / f"fold{fold['fold']}_seed{seed}_inner{inner}.json"
    if path.exists() and manifest.exists():
        print(f"verified existing {manifest.name}", flush=True)
        return
    training, validation, held = group_partition(fold, inner)
    if training & validation or training & held or validation & held:
        raise RuntimeError("Inner group overlap")
    ids = lambda groups: sorted(tid for tid in fold["train_tracks"]
                                if lead_sheet_id(tid) in groups)
    train_ids, val_ids, held_ids = ids(training), ids(validation), ids(held)
    if set(train_ids + val_ids + held_ids) != set(fold["train_tracks"]):
        raise RuntimeError("Inner partition does not cover outer training tracks")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    local = argparse.Namespace(seed=seed, fold=fold["fold"], epochs=args.epochs,
                               patience=args.patience, lr=1e-3, weight_decay=1e-4,
                               trans_batch_windows=32)
    split = {**fold, "train_tracks": train_ids, "val_tracks": val_ids}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, state, best_epoch, final, curve, _ = train_transformer(local, split, tracks, device)
    torch.save({"model_state": state, "config": model.config(), "outer_fold": fold["fold"],
                "seed": seed, "inner": inner, "training_groups": sorted(training),
                "validation_groups": sorted(validation), "held_groups": sorted(held),
                "test_used_during_training": False},
               CKPT / f"fold{fold['fold']}_seed{seed}_inner{inner}.pt")
    tid_rows, event_idx, neural_rows, costs_rows, legal_rows, labels = [], [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for tid in held_ids:
            events = tracks[tid]
            neural = neural_log_prob_track(model, events, device)
            costs, legal, _ = min_marginal_costs(events, DEFAULT_WEIGHTS)
            if not legal.any(axis=1).all():
                raise RuntimeError(f"No valid DP state for {tid}")
            tid_rows.extend([tid] * len(events))
            event_idx.extend(range(len(events)))
            neural_rows.append(neural)
            costs_rows.append(costs)
            legal_rows.append(legal)
            labels.extend(event["string"] for event in events)
    np.savez_compressed(path, track_ids=np.asarray(tid_rows, dtype=object),
                        event_idx=np.asarray(event_idx, dtype=np.int32),
                        neural=np.concatenate(neural_rows), costs=np.concatenate(costs_rows),
                        legal=np.concatenate(legal_rows), labels=np.asarray(labels, dtype=np.int64))
    manifest.write_text(json.dumps({"outer_fold": fold["fold"], "seed": seed, "inner": inner,
        "training_groups": sorted(training), "validation_groups": sorted(validation),
        "held_groups": sorted(held), "train_tracks": train_ids, "val_tracks": val_ids,
        "held_tracks": held_ids, "held_events": len(labels),
        "dp_weights": "src.baselines.chord_dp.DEFAULT_WEIGHTS; fixed, no held-out labels",
        "best_epoch": best_epoch, "validation_macro_f1": final[2],
        "held_out_labels_used_for_backbone_or_dp": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed {manifest.name} held_events={len(labels)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    ap.add_argument("--inner", type=int, choices=range(3), default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    tracks = load_tracks()
    jobs = [(fold, seed, inner) for fold in split["folds"] for seed in range(3)
            for inner in range(3)] if args.all else [(split["folds"][args.fold], args.seed, args.inner)]
    for fold, seed, inner in jobs:
        run(fold, seed, inner, tracks, args)


if __name__ == "__main__":
    main()
