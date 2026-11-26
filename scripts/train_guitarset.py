"""Train one GuitarSet MLP or Transformer checkpoint.

Optimization uses only training tracks. Early stopping uses the fold's
four validation lead sheets.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from evaluation.metrics import confusion_strings, macro_f1, string_accuracy  # noqa: E402
from evaluation.statistics import lead_sheet_id
from features.event_features import featurize_events, feature_spec  # noqa: E402
from features.sequence import (  # noqa: E402
    EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS, collate_windows,
    merge_window_predictions, prepare_track_windows, split_windows,
)
from models.mlp import MLPModel  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402


def load_fold(fold: int) -> dict:
    data = json.loads((ROOT / "configs/guitarset_splits.json").read_text(encoding="utf-8"))
    return data["folds"][fold]


def evaluate_mlp(model, events, device):
    feats = featurize_events(events)
    pitch = torch.from_numpy(feats["pitch_index"]).to(device)
    cont = torch.from_numpy(feats["continuous"]).to(device)
    labels = torch.tensor([e["string"] for e in events], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(pitch, cont)
    C = confusion_strings(labels.cpu().tolist(), logits.argmax(-1).cpu().tolist())
    return F.cross_entropy(logits, labels).item(), string_accuracy(C), macro_f1(C)


@torch.no_grad()
def evaluate_transformer(model, tracks, tids, device):
    model.eval()
    all_true, all_pred = [], []
    loss_sum, n_events = 0.0, 0
    for tid in tids:
        events = tracks[tid]
        windows = prepare_track_windows(events, max_events=MAX_WINDOW_EVENTS,
                                        stride=EVAL_STRIDE_EVENTS)
        probabilities = []
        for window in windows:
            batch = collate_windows([window])
            pitch, cont = batch["pitch_index"].to(device), batch["continuous"].to(device)
            gap, mask = batch["gap"].to(device), batch["mask"].to(device)
            labels = batch["string"].to(device)
            logits = model(pitch, cont, gap, mask)
            probabilities.append(torch.softmax(logits, -1)[0, :len(window["pitch_index"])].cpu().numpy())
            valid = mask.reshape(-1)
            loss_sum += F.cross_entropy(logits.reshape(-1, 6)[valid],
                                        labels.reshape(-1)[valid], reduction="sum").item()
            n_events += int(valid.sum())
        ranges = split_windows(len(events), [e["chord_group"] for e in events],
                               MAX_WINDOW_EVENTS, EVAL_STRIDE_EVENTS)
        pred = merge_window_predictions(probabilities, ranges, len(events)).argmax(-1)
        all_pred.extend(pred.tolist())
        all_true.extend(e["string"] for e in events)
    C = confusion_strings(all_true, all_pred)
    return loss_sum / n_events, string_accuracy(C), macro_f1(C)


def train_mlp(args, split, tracks, device):
    train_events = [e for tid in split["train_tracks"] for e in tracks[tid]]
    val_events = [e for tid in split["val_tracks"] for e in tracks[tid]]
    ft, fv = featurize_events(train_events), featurize_events(val_events)
    pitch = torch.from_numpy(ft["pitch_index"]).to(device)
    cont = torch.from_numpy(ft["continuous"]).to(device)
    labels = torch.tensor([e["string"] for e in train_events], dtype=torch.long, device=device)
    model = MLPModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    best, best_state, best_epoch, stale = -1.0, None, 0, 0
    curve = []
    for epoch in range(1, args.epochs + 1):
        model.train(); total = batches = 0.0
        permutation = torch.randperm(len(labels), generator=generator)
        for start in range(0, len(labels), args.mlp_batch_size):
            idx = permutation[start:start + args.mlp_batch_size].to(device)
            loss = F.cross_entropy(model(pitch[idx], cont[idx]), labels[idx])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item(); batches += 1
        vl, va, vf = evaluate_mlp(model, val_events, device)
        curve.append({"epoch": epoch, "train_loss": total / batches,
                      "val_loss": vl, "val_acc": va, "val_macro_f1": vf})
        if vf > best:
            best, best_state, best_epoch, stale = vf, copy.deepcopy(model.state_dict()), epoch, 0
        else: stale += 1
        if epoch <= 5 or epoch % 10 == 0 or stale == 0:
            print(f"mlp fold={args.fold} epoch={epoch} val_f1={vf:.4f} best={best:.4f} stale={stale}", flush=True)
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    final = evaluate_mlp(model, val_events, device)
    return model, best_state, best_epoch, final, curve, feature_spec()


def train_transformer(args, split, tracks, device):
    windows = [w for tid in split["train_tracks"]
               for w in prepare_track_windows(tracks[tid], stride=None)]
    model = TransformerClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    best, best_state, best_epoch, stale = -1.0, None, 0, 0
    curve = []
    for epoch in range(1, args.epochs + 1):
        model.train(); total = batches = 0.0
        permutation = torch.randperm(len(windows), generator=generator)
        for start in range(0, len(windows), args.trans_batch_windows):
            chosen = [windows[i] for i in permutation[start:start + args.trans_batch_windows].tolist()]
            batch = collate_windows(chosen)
            pitch, cont = batch["pitch_index"].to(device), batch["continuous"].to(device)
            gap, mask = batch["gap"].to(device), batch["mask"].to(device)
            labels = batch["string"].to(device)
            logits = model(pitch, cont, gap, mask); valid = mask.reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, 6)[valid], labels.reshape(-1)[valid])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item(); batches += 1
        vl, va, vf = evaluate_transformer(model, tracks, split["val_tracks"], device)
        curve.append({"epoch": epoch, "train_loss": total / batches,
                      "val_loss": vl, "val_acc": va, "val_macro_f1": vf})
        if vf > best:
            best, best_state, best_epoch, stale = vf, copy.deepcopy(model.state_dict()), epoch, 0
        else: stale += 1
        if epoch <= 5 or epoch % 10 == 0 or stale == 0:
            print(f"transformer fold={args.fold} epoch={epoch} val_f1={vf:.4f} best={best:.4f} stale={stale}", flush=True)
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    final = evaluate_transformer(model, tracks, split["val_tracks"], device)
    return model, best_state, best_epoch, final, curve, None


def main(args):
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    split, tracks, started = load_fold(args.fold), load_tracks(), time.time()
    suffix = ""
    if args.percent != 100:
        rng = np.random.default_rng(82100 + 100 * args.fold + args.subset)
        ordered = rng.permutation(sorted(split["train_lead_sheets"]))
        keep = set(ordered[:math.ceil(len(ordered) * args.percent / 100)])
        split = {**split, "train_tracks": [tid for tid in sorted(split["train_tracks"])
                                         if lead_sheet_id(tid) in keep]}
        suffix = f"_p{args.percent}_subset{args.subset}"
    if args.model == "mlp": result = train_mlp(args, split, tracks, args.device)
    else: result = train_transformer(args, split, tracks, args.device)
    model, state, epoch, (loss, acc, f1), curve, features = result
    checkpoint = {
        "model": args.model, "fold": args.fold, "seed": args.seed,
        "split_file": "configs/guitarset_splits.json", "test_used_during_training": False,
        "model_state": state, "config": model.config(), "feature_spec": features,
        "best_epoch": epoch, "val_metrics": {"loss": loss, "accuracy": acc, "legacy_macro_f1": f1},
        "train_args": vars(args), "elapsed_sec": time.time() - started,
    }
    ckpt_dir = ROOT / "checkpoints/guitarset"; ckpt_dir.mkdir(parents=True, exist_ok=True)
    curve_dir = ROOT / "runs/training_curves"; curve_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, ckpt_dir / f"song_{args.model}_fold{args.fold}_seed{args.seed}{suffix}.pt")
    (curve_dir / f"{args.model}_fold{args.fold}_seed{args.seed}{suffix}.json").write_text(
        json.dumps({"meta": {k: checkpoint[k] for k in ("model", "fold", "seed", "best_epoch", "val_metrics", "elapsed_sec")},
                    "epochs": curve}, indent=2), encoding="utf-8")
    print(f"saved {args.model} fold={args.fold} seed={args.seed}: epoch={epoch} val_f1={f1:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("mlp", "transformer"), required=True)
    p.add_argument("--fold", type=int, required=True, choices=range(5))
    p.add_argument("--seed", type=int, default=0, choices=range(3))
    p.add_argument("--percent", type=int, choices=(10, 25, 50, 100), default=100)
    p.add_argument("--subset", type=int, choices=range(3), default=0)
    p.add_argument("--epochs", type=int, default=200); p.add_argument("--patience", type=int, default=20)
    p.add_argument("--mlp_batch_size", type=int, default=4096)
    p.add_argument("--trans_batch_windows", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.percent != 100 and args.model != "transformer":
        p.error("training-budget comparisons use the Transformer")
    main(args)
