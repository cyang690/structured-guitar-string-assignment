"""Train matched-backbone models with train-fold GAPS input augmentation.

Clean-only controls are the frozen Stage 5.5 song checkpoints. Each epoch
uses clean input for half the training tracks and actual train-fold GAPS
events for half. Unmatched inserted GAPS notes have label -100, which
torch.cross_entropy ignores; missed truth events are absent, not relabeled.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s55e_train_song import evaluate_transformer
from scripts.s8c_c1_cost_intervention import sha256
from baselines.data_io import load_tracks
from baselines.legal_strings import legal_strings
from evaluation.note_matching import match_notes
from features.sequence import collate_windows, prepare_track_windows
from models.transformer import TransformerClassifier

OUT = ROOT / "outputs/stage8/experiments/noise_robustness"
CKPT = ROOT / "checkpoints/stage8/noise_robustness"
SPLIT = ROOT / "data/processed/splits_song_v2.json"


def gaps_track(tid, truth):
    mode = tid.rsplit("_", 1)[1]
    path = ROOT / "outputs/stage6/gaps_events" / mode / f"{tid}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))["events"]
    result = match_notes(truth, raw, track_id=tid, onset_tolerance=.05)
    match_by_pred = {pair.pred_index: pair.truth_index for pair in result.matched}
    events = []
    excluded_pitch = 0
    for i, item in enumerate(raw):
        pitch = int(item["pitch"])
        if not legal_strings(pitch):
            excluded_pitch += 1
            continue
        onset = float(item["onset_sec"])
        duration = max(.001, float(item["offset_sec"]) - onset)
        events.append({"track_id": tid, "pitch": pitch, "onset": onset,
                       "duration": duration, "beat_phase": 0.0,
                       "string": int(truth[match_by_pred[i]]["string"]) if i in match_by_pred else -100,
                       "truth_index": match_by_pred.get(i),
                       "source_pred_index": i})
    events.sort(key=lambda e: (e["onset"], e["pitch"], e["source_pred_index"]))
    group = -1
    anchor = None
    for event in events:
        if anchor is None or event["onset"] - anchor > .03:
            group += 1
            anchor = event["onset"]
        event["chord_group"] = group
    sizes = {}
    for event in events:
        sizes[event["chord_group"]] = sizes.get(event["chord_group"], 0) + 1
    for event in events:
        event["chord_size"] = sizes[event["chord_group"]]
    counts = {"truth": len(truth), "raw_gaps": len(raw), "kept_gaps": len(events),
              "matched": sum(e["string"] >= 0 for e in events),
              "unlabeled_inserted": sum(e["string"] < 0 for e in events),
              "excluded_unplayable_pitch": excluded_pitch,
              "missed_truth": len(result.unmatched_truth)}
    return events, counts


def train(fold, seed, clean, noisy, args, device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = TransformerClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(83000 + 100 * fold["fold"] + seed)
    train_ids = sorted(fold["train_tracks"])
    windows_clean = {tid: prepare_track_windows(clean[tid], stride=None) for tid in train_ids}
    windows_noisy = {tid: prepare_track_windows(noisy[tid], stride=None) for tid in train_ids}
    best = -1.0
    best_state = None
    best_epoch = stale = 0
    curve = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        noisy_ids = set(rng.choice(train_ids, size=len(train_ids) // 2, replace=False).tolist())
        windows = [w for tid in train_ids
                   for w in (windows_noisy[tid] if tid in noisy_ids else windows_clean[tid])]
        perm = rng.permutation(len(windows))
        losses = []
        for begin in range(0, len(windows), 32):
            batch = collate_windows([windows[i] for i in perm[begin:begin + 32]])
            pitch = batch["pitch_index"].to(device)
            cont = batch["continuous"].to(device)
            gap = batch["gap"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["string"].to(device)
            logits = model(pitch, cont, gap, mask)
            valid = mask & (labels >= 0)
            if not valid.any():
                continue
            loss = F.cross_entropy(logits[valid], labels[valid])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        val_loss, val_acc, val_f1 = evaluate_transformer(model, clean, fold["val_tracks"], device)
        curve.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1})
        if val_f1 > best:
            best, best_state, best_epoch, stale = val_f1, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch <= 5 or epoch % 10 == 0 or stale == 0:
            print(f"noiseaug fold={fold['fold']} seed={seed} epoch={epoch} val_f1={val_f1:.4f} best={best:.4f} stale={stale}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    final = evaluate_transformer(model, clean, fold["val_tracks"], device)
    return model, best_state, best_epoch, final, curve, time.time() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    clean = load_tracks()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = split["folds"] if args.all else [split["folds"][args.fold]]
    for fold in folds:
        noisy = {}
        counts = {}
        for tid in fold["train_tracks"]:
            noisy[tid], counts[tid] = gaps_track(tid, clean[tid])
        for seed in (range(3) if args.all else [args.seed]):
            ckpt = CKPT / f"fold{fold['fold']}_seed{seed}.pt"
            out = OUT / f"c3_train_fold{fold['fold']}_seed{seed}.json"
            if out.exists() and ckpt.exists():
                old = json.loads(out.read_text(encoding="utf-8"))
                if old["checkpoint_sha256"] == sha256(ckpt):
                    print(f"verified existing {out.name}", flush=True)
                    continue
            model, state, epoch, final, curve, elapsed = train(fold, seed, clean, noisy, args, device)
            torch.save({"stage": "S8-C3", "fold": fold["fold"], "training_seed": seed,
                        "model_state": state, "config": model.config(),
                        "test_used_during_training": False,
                        "unlabeled_gaps_loss_ignored": True}, ckpt)
            doc = {"stage": "S8-C3", "fold": fold["fold"], "training_seed": seed,
                   "checkpoint": ckpt.relative_to(ROOT).as_posix(),
                   "checkpoint_sha256": sha256(ckpt), "best_epoch": epoch,
                   "val_metrics": {"loss": final[0], "accuracy": final[1], "macro_f1": final[2]},
                   "elapsed_sec": elapsed, "train_track_counts": counts,
                   "train_policy": "each epoch 50% clean tracks and 50% train-fold GAPS tracks; unmatched insertions in context but not loss; misses absent; clean val early stopping",
                   "curve": curve}
            out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"completed {out.name}", flush=True)


if __name__ == "__main__":
    main()
