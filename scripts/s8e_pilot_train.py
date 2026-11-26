"""Small, step-matched S8-E feasibility pilot; validation only, never test.

Both arms start from the same initialization, receive the same number of
pretraining and GuitarSet fine-tuning updates, and differ only in the source
of pretraining windows. This is not the complete E0--E3 experiment.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.data_io import load_tracks
from features.sequence import collate_windows, prepare_track_windows
from models.transformer import TransformerClassifier
from scripts.s55e_train_song import evaluate_transformer

EVENTS = ROOT / "data/processed/stage8/animetab/events_training_candidate_v2.jsonl"
ACCEPT = ROOT / "outputs/stage8/S8E_ANIMETAB_DATA_ACCEPTANCE.json"
SPLIT = ROOT / "data/processed/splits_song_v2.json"
OUT = ROOT / "outputs/stage8/experiments/symbolic_pretraining"


def load_source():
    acceptance = json.loads(ACCEPT.read_text(encoding="utf-8"))
    actual = hashlib.sha256(EVENTS.read_bytes()).hexdigest()
    if acceptance["status"] != "PASS_SCOPED_INTERNAL_NONCOMMERCIAL_SYMBOLIC_TRAINING" or actual != acceptance["event_sha256"]:
        raise RuntimeError("S8-E source data gate or hash changed")
    tracks = defaultdict(list)
    for line in EVENTS.open(encoding="utf-8"):
        event = json.loads(line)
        tracks[event["track_id"]].append(event)
    if len(tracks) != acceptance["works"]:
        raise RuntimeError("Source work count changed")
    return dict(tracks), actual


def make_windows(tracks, ids):
    result = {}
    for tid in ids:
        windows = prepare_track_windows(tracks[tid], stride=None)
        if windows:
            result[tid] = windows
    if not result:
        raise RuntimeError("No usable windows")
    return result


def update(model, optimizer, windows, rng, device, batch_size):
    ids = list(windows)
    chosen = [rng.choice(windows[rng.choice(ids)]) for _ in range(batch_size)]
    batch = collate_windows(chosen)
    model.train()
    logits = model(batch["pitch_index"].to(device), batch["continuous"].to(device),
                   batch["gap"].to(device), batch["mask"].to(device))
    valid = batch["mask"].to(device)
    labels = batch["string"].to(device)
    loss = F.cross_entropy(logits[valid], labels[valid])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def run(args):
    source, source_hash = load_source()
    splits = json.loads(SPLIT.read_text(encoding="utf-8"))
    fold = splits["folds"][args.fold]
    clean = load_tracks()
    train = make_windows(clean, fold["train_tracks"])
    external = make_windows(source, sorted(source))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    initial = copy.deepcopy(TransformerClassifier().state_dict())
    results = {}
    start = time.time()
    for arm, pre_windows in (("guitarset_steps_control", train), ("animetab_pretrain", external)):
        model = TransformerClassifier().to(device)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        rng = random.Random(80000 + args.fold * 100 + args.seed)
        pre_losses = [update(model, optimizer, pre_windows, rng, device, args.batch_windows)
                      for _ in range(args.pretrain_steps)]
        # Reset optimizer at the domain boundary in both arms, identically.
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        tune_losses = [update(model, optimizer, train, rng, device, args.batch_windows)
                       for _ in range(args.finetune_steps)]
        val_loss, val_acc, val_f1 = evaluate_transformer(model, clean, fold["val_tracks"], device)
        results[arm] = {"pretrain_loss_last": pre_losses[-1], "finetune_loss_last": tune_losses[-1],
                        "val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1,
                        "pretrain_works": len(pre_windows), "guitarset_train_tracks": len(train)}
        print(f"{arm}: val_f1={val_f1:.4f}, val_acc={val_acc:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"status": "PILOT_ONLY_NO_TEST", "fold": args.fold, "seed": args.seed,
              "source_sha256": source_hash, "source_works": len(source), "device": device,
              "pretrain_steps_each": args.pretrain_steps, "finetune_steps_each": args.finetune_steps,
              "batch_windows": args.batch_windows, "learning_rate": args.lr,
              "same_initialization": True, "same_backbone": True,
              "source_track_uniform_sampling": True, "test_loaded": False,
              "goat_predictions_accessed": False, "elapsed_sec": time.time() - start,
              "limitations": ["Short fixed-budget feasibility pilot only", "No fixed-soft or adaptive decoding",
                              "Validation is historical GuitarSet development data, not blind external evidence"],
              "arms": results}
    path = OUT / f"pilot_fold{args.fold}_seed{args.seed}.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        signature = ("source_sha256", "pretrain_steps_each", "finetune_steps_each", "batch_windows", "learning_rate")
        if any(previous.get(key) != record.get(key) for key in signature):
            raise RuntimeError(f"Refusing to overwrite pilot with different protocol: {path}")
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain-steps", type=int, default=30)
    parser.add_argument("--finetune-steps", type=int, default=20)
    parser.add_argument("--batch-windows", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    run(parser.parse_args())
