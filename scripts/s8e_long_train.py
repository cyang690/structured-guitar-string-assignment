"""Frozen longer-budget S8-E matched training; development validation only."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.data_io import load_tracks
from models.transformer import TransformerClassifier
from scripts.s55e_train_song import evaluate_transformer
from scripts.s8e_pilot_train import SPLIT, load_source, make_windows, update

CONFIG = ROOT / "configs/stage8/s8e_long_v1.json"
OUT = ROOT / "outputs/stage8/experiments/symbolic_pretraining/long_v1"


def main(fold_index: int, seed: int) -> None:
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    if fold_index not in config["folds"] or seed not in config["seeds"]:
        raise ValueError("fold/seed is outside the frozen protocol")
    source, source_hash = load_source()
    fold = json.loads(SPLIT.read_text(encoding="utf-8"))["folds"][fold_index]
    clean = load_tracks()
    train = make_windows(clean, fold["train_tracks"])
    external = make_windows(source, sorted(source))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    initial = copy.deepcopy(TransformerClassifier().state_dict())
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"fold{fold_index}_seed{seed}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("protocol_sha256") != hashlib.sha256(config_bytes).hexdigest():
            raise RuntimeError(f"Existing run uses a different protocol: {path}")
        print(f"Already complete: {path}", flush=True)
        return
    arms = {}
    start = time.time()
    for name, pre_windows in (("guitarset_steps_control", train), ("animetab_pretrain", external)):
        model = TransformerClassifier().to(device)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        rng = random.Random(80000 + fold_index * 100 + seed)
        for step in range(config["pretrain_steps_each"]):
            pre_loss = update(model, optimizer, pre_windows, rng, device, config["batch_windows"])
            if (step + 1) % 100 == 0:
                print(f"fold={fold_index} seed={seed} {name} pre={step + 1} loss={pre_loss:.4f}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        for step in range(config["finetune_steps_each"]):
            tune_loss = update(model, optimizer, train, rng, device, config["batch_windows"])
            if (step + 1) % 100 == 0:
                print(f"fold={fold_index} seed={seed} {name} tune={step + 1} loss={tune_loss:.4f}", flush=True)
        val_loss, val_acc, val_f1 = evaluate_transformer(model, clean, fold["val_tracks"], device)
        checkpoint = OUT / f"fold{fold_index}_seed{seed}_{name}.pt"
        torch.save({"model_state_dict": model.cpu().state_dict(), "model_config": model.config(),
                    "fold": fold_index, "seed": seed, "arm": name,
                    "protocol_sha256": hashlib.sha256(config_bytes).hexdigest(),
                    "source_sha256": source_hash}, checkpoint)
        arms[name] = {"val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1,
                      "pretrain_loss_last": pre_loss, "finetune_loss_last": tune_loss,
                      "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                      "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        print(f"{name}: validation macro-F1={val_f1:.4f}, accuracy={val_acc:.4f}", flush=True)
    result = {"status": "LONG_DEVELOPMENT_ONLY_NO_TEST", "fold": fold_index, "seed": seed,
              "protocol_sha256": hashlib.sha256(config_bytes).hexdigest(),
              "source_sha256": source_hash, "source_works": len(source), "device": device,
              "pretrain_steps_each": config["pretrain_steps_each"],
              "finetune_steps_each": config["finetune_steps_each"],
              "batch_windows": config["batch_windows"], "learning_rate": config["learning_rate"],
              "same_initialization": True, "test_loaded": False,
              "goat_predictions_accessed": False, "elapsed_sec": time.time() - start,
              "arms": arms}
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    main(args.fold, args.seed)
