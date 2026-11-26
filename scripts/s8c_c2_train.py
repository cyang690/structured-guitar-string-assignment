"""S8-C2 nested lead-sheet data-efficiency training, isolated from test labels.

Reuses the original 100% song checkpoints. New runs are 10/25/50% for
subset seed 0 and two additional independent 10% subset orders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.s8_data_entry import resolve
from scripts.s55e_train_song import train_transformer
from baselines.data_io import load_tracks
from evaluation.stage55_stats import lead_sheet_id

SPLIT = ROOT / "data/processed/splits_song_v2.json"
OUT = ROOT / "outputs/stage8/experiments/data_efficiency"
CKPT = ROOT / "checkpoints/stage8/data_efficiency"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subset_for(fold: dict, percent: int, subset_seed: int) -> tuple[list[str], list[str]]:
    group_ids = sorted(fold["train_lead_sheets"])
    rng = np.random.default_rng(82100 + 100 * fold["fold"] + subset_seed)
    order = rng.permutation(group_ids).tolist()
    n = math.ceil(len(group_ids) * percent / 100)
    chosen = set(order[:n])
    tracks = sorted(tid for tid in fold["train_tracks"] if lead_sheet_id(tid) in chosen)
    if {lead_sheet_id(tid) for tid in tracks} != chosen:
        raise RuntimeError("Lead-sheet group selection did not match tracks")
    if set(tracks) & (set(fold["val_tracks"]) | set(fold["test_tracks"])):
        raise RuntimeError("Data leakage in nested subset")
    return sorted(chosen), tracks


def run(fold: dict, percent: int, subset_seed: int, seed: int, tracks: dict,
        source_hashes: dict, args: argparse.Namespace) -> None:
    chosen, train_tids = subset_for(fold, percent, subset_seed)
    out = OUT / f"fold{fold['fold']}_p{percent}_subset{subset_seed}_seed{seed}.json"
    checkpoint = CKPT / f"fold{fold['fold']}_p{percent}_subset{subset_seed}_seed{seed}.pt"
    if out.is_file() and (percent == 100 or checkpoint.is_file()) and not args.force:
        old = json.loads(out.read_text(encoding="utf-8"))
        if old["source_hashes"] != source_hashes or old["train_lead_sheets"] != chosen:
            raise RuntimeError(f"Existing result has different inputs: {out}")
        print(f"verified existing {out.name}", flush=True)
        return
    train_events = sum(len(tracks[tid]) for tid in train_tids)
    if percent == 100:
        frozen = ROOT / f"checkpoints/stage5_5/song_transformer_fold{fold['fold']}_seed{seed}.pt"
        doc = torch.load(frozen, map_location="cpu", weights_only=False)
        row = {"status": "REUSED_FROZEN_FULL_DATA", "checkpoint": frozen.relative_to(ROOT).as_posix(),
               "checkpoint_sha256": sha(frozen), "best_epoch": doc["best_epoch"],
               "validation_metrics": doc["val_metrics"]}
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        local = argparse.Namespace(seed=seed, fold=fold["fold"], epochs=args.epochs,
                                   patience=args.patience, lr=1e-3, weight_decay=1e-4,
                                   trans_batch_windows=32)
        split = {**fold, "train_tracks": train_tids}
        start = time.time()
        model, state, best_epoch, final, curve, _ = train_transformer(
            local, split, tracks, args.device)
        torch.save({"stage": "S8-C2", "fold": fold["fold"], "percent": percent,
                    "subset_seed": subset_seed, "training_seed": seed,
                    "model_state": state, "config": model.config(),
                    "source_hashes": source_hashes, "train_lead_sheets": chosen,
                    "validation_used": True, "test_used_during_training": False}, checkpoint)
        row = {"status": "TRAINED", "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
               "checkpoint_sha256": sha(checkpoint), "best_epoch": best_epoch,
               "validation_metrics": {"loss": final[0], "accuracy": final[1],
                                      "legacy_macro_f1": final[2]},
               "elapsed_sec": time.time() - start, "curve": curve}
        del model
    output = {"stage": "S8-C2", "fold": fold["fold"], "percent": percent,
              "subset_seed": subset_seed, "training_seed": seed,
              "train_lead_sheets": chosen, "train_tracks": train_tids,
              "train_track_count": len(train_tids), "train_event_count": train_events,
              "validation_track_count": len(fold["val_tracks"]), "source_hashes": source_hashes,
              **row}
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"file": out.name, "status": row["status"], "train_events": train_events,
                      "best_epoch": row["best_epoch"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--percent", type=int, choices=(10, 25, 50, 100), default=10)
    parser.add_argument("--subset-seed", type=int, choices=range(3), default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    event_path = resolve("guitarset")
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    source_hashes = {"events": sha(event_path), "split": sha(SPLIT)}
    tracks = load_tracks()
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    jobs = ([(fold, p, subset, seed) for fold in split["folds"]
             for p, subset in ((10, 0), (25, 0), (50, 0), (100, 0),
                               (10, 1), (10, 2), (100, 1), (100, 2))
             for seed in range(3)] if args.all else
            [(split["folds"][args.fold], args.percent, args.subset_seed, args.seed)])
    for fold, percent, subset_seed, seed in jobs:
        run(fold, percent, subset_seed, seed, tracks, source_hashes, args)


if __name__ == "__main__":
    main()
